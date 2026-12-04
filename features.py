# -*- coding: utf-8 -*-
"""Текстовые признаки для всех пар «запрос — документ» за один проход по корпусу.

    python features.py --data_dir DATA --work_dir work [--extra_train DIR ...] [--workers 4]

Что делает:
  1. Лемматизирует запросы (pymorphy3) и строит словарь словоформ (подход из ДЗ2).
  2. Параллельно читает vkmarco-docs.tsv кусками по байтам. По всем 1,26 млн документов
     считает статистики коллекции (N, df слов запросов, средние длины зон, число документов
     домена), а для документов-кандидатов — tf по зонам, позиции, близость, фразы, лучший
     пассаж для нейросети.
  3. Считает признаки (BM25F, BM25 по зонам, LM, покрытие, близость, URL, длины, домен,
     признаки запроса) и сохраняет:
       work/features.parquet — по строке на пару, без меток;
       work/texts.parquet    — тексты для нейросети (заголовок, URL, начало body, лучший пассаж).
"""

import argparse
import json
import os
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from multiprocessing import Pool
from timeit import default_timer as timer
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd

from common import (QueryAnalyzer, TOKEN_RE, load_pairs, normalize, tokenize,
                    translit_variants)

HEAD_LEN = 400          # «голова» body в токенах — отдельная зона BM25F (из ДЗ2)
MAX_POS_TOKENS = 30000  # позиции считаем по первым токенам body (защита от гигантских страниц)
ORD_WINDOW = 3
UNORD_WINDOW = 8
PASSAGE_LEN = 80        # длина «лучшего пассажа» для кросс-энкодера, токенов
PASSAGE_STRIDE = 20
MAX_EVENTS = 4000
HEAD_CHARS = 1500       # сколько символов начала body сохраняем для нейросети
TITLE_CHARS = 300

E_FIELDS = ['e_pair', 'e_tid', 'e_qtf', 'e_tft', 'e_tfb', 'e_tfh', 'e_tfu', 'e_tru', 'e_fp', 'e_fpt']
B_FIELDS = ['b_pair', 'b_a', 'b_b', 'b_ord', 'b_unord', 'b_tord']
P_FIELDS = ['p_pair', 'p_lt', 'p_lb', 'p_lu', 'p_win', 'p_phr_t', 'p_phr_b', 'p_tmatch']
INT_FIELDS = {'e_pair', 'e_tid', 'b_pair', 'b_a', 'b_b', 'p_pair'}

# Параметры BM25F, подобранные в ДЗ2 на других запросах (утечки разметки проекта нет)
BM25F_HW2 = dict(k1=1.6, b_t=1.0, b_b=0.75, b_h=0.25, w_t=12.0, w_h=0.5, w_u=0.5)
BM25F_STD = dict(k1=1.2, b_t=0.5, b_b=0.75, b_h=0.5, w_t=3.0, w_h=0.5, w_u=1.0)


# ============================================================ проход по корпусу (воркеры)

_G = {}


def _init_worker(state):
    _G.update(state)
    _G['form_set'] = set(state['fmap'])


def positions(tokens, fmap_get):
    d = {}
    for i, t in enumerate(tokens):
        v = fmap_get(t)
        if v is not None:
            for tid in v:
                lst = d.get(tid)
                if lst is None:
                    d[tid] = [i]
                else:
                    lst.append(i)
    return d


def count_ordered(pa, pb, window):
    c, nb = 0, len(pb)
    for p in pa:
        j = bisect_right(pb, p)
        if j < nb and pb[j] - p <= window:
            c += 1
    return c


def count_unordered(pa, pb, window):
    c = 0
    for p in pa:
        if bisect_right(pb, p + window) > bisect_left(pb, p - window):
            c += 1
    return c


def min_window(pos_lists):
    k = len(pos_lists)
    events = sorted((p, i) for i, lst in enumerate(pos_lists) for p in lst[:MAX_EVENTS])
    need, cnt, best, left = k, [0] * k, None, 0
    for right in range(len(events)):
        i = events[right][1]
        if cnt[i] == 0:
            need -= 1
        cnt[i] += 1
        while need == 0:
            span = events[right][0] - events[left][0]
            if best is None or span < best:
                best = span
            j = events[left][1]
            cnt[j] -= 1
            if cnt[j] == 0:
                need += 1
            left += 1
    return best


def phrase_count(seq, pos):
    """Сколько раз запрос целиком (леммы подряд, в том же порядке) встречается в зоне."""
    if len(seq) < 2 or any(t not in pos for t in seq):
        return 0
    sets = [set(pos[t]) for t in seq[1:]]
    return sum(1 for p in pos[seq[0]] if all((p + i + 1) in s for i, s in enumerate(sets)))


def best_passage(qterms, bpos, n_tokens):
    """Начало окна из PASSAGE_LEN токенов с наибольшим числом разных слов запроса.

    Идея: документы VK MARCO — целые страницы, а кросс-энкодер читает ~256 токенов.
    Вместо только начала страницы подаём ещё и самый «плотный» по словам запроса кусок.
    """
    events = sorted((p, t) for t in qterms for p in bpos.get(t, ())[:MAX_EVENTS])
    if not events:
        return 0
    best_start, best_val = 0, (-1, 0)
    j = 0
    window_cnt = Counter()
    for i in range(len(events)):
        start = events[i][0]
        while j < len(events) and events[j][0] < start + PASSAGE_LEN:
            window_cnt[events[j][1]] += 1
            j += 1
        val = (len(window_cnt), j - i)
        if val > best_val:
            best_val, best_start = val, start
        t = events[i][1]
        window_cnt[t] -= 1
        if window_cnt[t] == 0:
            del window_cnt[t]
    # немного контекста перед первым совпадением
    return max(0, min(best_start - PASSAGE_STRIDE // 2, n_tokens - PASSAGE_LEN))


def domain_of(url):
    try:
        host = urlsplit(url if '://' in url else 'http://' + url).hostname or ''
    except ValueError:
        host = ''
    host = host.lower()
    if host.startswith('www.'):
        host = host[4:]
    return host


def _scan_chunk(args):
    chunk_id, path, start, end, out_dir = args
    fmap_get = _G['fmap'].get
    fmap = _G['fmap']
    form_set = _G['form_set']
    doc2pairs = _G['doc2pairs']
    pair_seq = _G['pair_seq']
    translits = _G['translits']
    n_terms = _G['n_terms']

    df = np.zeros(n_terms, dtype=np.int64)
    cf = np.zeros(n_terms, dtype=np.int64)
    dom_cnt = Counter()
    n_docs = sum_t = sum_b = sum_h = sum_u = cand_tokens = 0
    seen_cand = set()   # дубликаты строк документа внутри куска (между кусками — в merge_chunks)
    rec = {k: [] for k in E_FIELDS + B_FIELDS + P_FIELDS}
    texts = {'pair': [], 'title': [], 'url': [], 'head': [], 'passage': []}

    with open(path, 'rb') as f:
        if start > 0:
            f.seek(start - 1)
            f.readline()
        pos = f.tell()
        while pos < end:
            raw = f.readline()
            if not raw:
                break
            pos += len(raw)
            line = raw.decode('utf-8', errors='replace').rstrip('\n').rstrip('\r')
            fields = line.split('\t', 3)
            if len(fields) < 4:
                fields += [''] * (4 - len(fields))
            doc_id, url, title, body = fields
            n_docs += 1
            tt = tokenize(title)
            bt = tokenize(body)
            lt, lb = len(tt), len(bt)
            sum_t += lt
            sum_b += lb
            sum_h += min(lb, HEAD_LEN)
            url_l = normalize(unquote(url, errors='ignore'))
            ut = TOKEN_RE.findall(url_l)
            sum_u += len(ut)
            dom_cnt[domain_of(url)] += 1

            plist = doc2pairs.get(doc_id)
            if not plist:
                # не кандидат: только df слов запросов (set.intersection работает в C)
                hit = form_set.intersection(tt)
                hit.update(form_set.intersection(bt))
                if hit:
                    tids = set()
                    for w in hit:
                        tids.update(fmap[w])
                    for tid in tids:
                        df[tid] += 1
                continue

            if doc_id in seen_cand:
                continue
            seen_cand.add(doc_id)
            cand_tokens += lt + lb
            tpos = positions(tt, fmap_get)
            bpos = positions(bt[:MAX_POS_TOKENS], fmap_get)
            for tid in tpos.keys() | bpos.keys():
                df[tid] += 1
                cf[tid] += len(tpos.get(tid, ())) + len(bpos.get(tid, ()))
            upos = positions(ut, fmap_get)
            t_matched = sum(1 for t in tt if t in form_set)
            head_text = body[:HEAD_CHARS]
            title_text = title[:TITLE_CHARS]

            for p in plist:
                seq = pair_seq[p]
                qtf = Counter(seq)
                for tid, q in qtf.items():
                    pb = bpos.get(tid, ())
                    pt = tpos.get(tid, ())
                    rec['e_pair'].append(p)
                    rec['e_tid'].append(tid)
                    rec['e_qtf'].append(q)
                    rec['e_tft'].append(len(pt))
                    rec['e_tfb'].append(len(pb))
                    rec['e_tfh'].append(bisect_left(pb, HEAD_LEN) if pb else 0)
                    rec['e_tfu'].append(len(upos.get(tid, ())))
                    rec['e_tru'].append(1 if any(v in url_l for v in translits[tid]) else 0)
                    rec['e_fp'].append(pb[0] if pb else -1)
                    rec['e_fpt'].append(pt[0] if pt else -1)
                for a, b in zip(seq, seq[1:]):
                    if a == b:
                        continue
                    pa, pb_ = bpos.get(a, ()), bpos.get(b, ())
                    ta, tb = tpos.get(a, ()), tpos.get(b, ())
                    rec['b_pair'].append(p)
                    rec['b_a'].append(a)
                    rec['b_b'].append(b)
                    rec['b_ord'].append(count_ordered(pa, pb_, ORD_WINDOW) if pa and pb_ else 0)
                    rec['b_unord'].append(count_unordered(pa, pb_, UNORD_WINDOW) if pa and pb_ else 0)
                    rec['b_tord'].append(count_ordered(ta, tb, ORD_WINDOW) if ta and tb else 0)
                present = [bpos[t] for t in qtf if t in bpos]
                win = 0.0
                if len(present) >= 2:
                    span = min_window(present)
                    win = (len(present) - 1) / max(span, 1) * len(present) / len(qtf)
                rec['p_pair'].append(p)
                rec['p_lt'].append(lt)
                rec['p_lb'].append(lb)
                rec['p_lu'].append(len(ut))
                rec['p_win'].append(win)
                rec['p_phr_t'].append(phrase_count(seq, tpos))
                rec['p_phr_b'].append(phrase_count(seq, bpos))
                rec['p_tmatch'].append(t_matched)

                s = best_passage(list(qtf), bpos, min(lb, MAX_POS_TOKENS))
                texts['pair'].append(p)
                texts['title'].append(title_text)
                texts['url'].append(url)
                texts['head'].append(head_text)
                texts['passage'].append(' '.join(bt[s:s + PASSAGE_LEN]) if s > 0 else '')

    out = os.path.join(out_dir, f'chunk{chunk_id:03d}.npz')
    np.savez(out, **{k: np.asarray(v, dtype=np.int64 if k in INT_FIELDS else np.float64)
                     for k, v in rec.items()})
    pd.DataFrame(texts).to_parquet(out.replace('.npz', '_texts.parquet'), index=False)
    return dict(chunk_id=chunk_id, path=out, n_docs=n_docs, sum_t=sum_t, sum_b=sum_b,
                sum_h=sum_h, sum_u=sum_u, cand_tokens=cand_tokens, df=df, cf=cf, dom_cnt=dict(dom_cnt))


def scan_corpus(docs_path, pair_doc, pair_seq, fmap, translits, n_terms, tmp_dir, workers, log):
    doc2pairs = defaultdict(list)
    for p, d in enumerate(pair_doc):
        doc2pairs[d].append(p)
    size = os.path.getsize(docs_path)
    n_chunks = max(workers * 8, 1)
    bounds = [size * i // n_chunks for i in range(n_chunks + 1)]
    tasks = [(i, docs_path, bounds[i], bounds[i + 1], tmp_dir) for i in range(n_chunks)]
    state = dict(fmap=fmap, doc2pairs=dict(doc2pairs), pair_seq=pair_seq,
                 translits=translits, n_terms=n_terms)
    results = []
    if workers <= 1:
        _init_worker(state)
        for t in tasks:
            results.append(_scan_chunk(t))
    else:
        with Pool(workers, initializer=_init_worker, initargs=(state,)) as pool:
            for r in pool.imap_unordered(_scan_chunk, tasks):
                results.append(r)
                if len(results) % max(1, n_chunks // 10) == 0:
                    log(f'  corpus: {len(results)}/{n_chunks} chunks')
    results.sort(key=lambda r: r['chunk_id'])
    return results


def merge_chunks(results, n_pairs, n_terms):
    stats = dict(N=0, sum_t=0, sum_b=0, sum_h=0, sum_u=0, cand_tokens=0)
    df = np.zeros(n_terms, dtype=np.int64)
    cf = np.zeros(n_terms, dtype=np.int64)
    dom_cnt = Counter()
    owner = np.full(n_pairs, -1, dtype=np.int64)  # дубликаты документа: берём первое вхождение
    arrays = defaultdict(list)
    texts = []
    for r in results:
        stats['N'] += r['n_docs']
        for k in ('sum_t', 'sum_b', 'sum_h', 'sum_u', 'cand_tokens'):
            stats[k] += r[k]
        df += r['df']
        cf += r['cf']
        dom_cnt.update(r['dom_cnt'])
        z = np.load(r['path'])
        pp = z['p_pair']
        new = owner[pp] < 0
        owner[pp[new]] = r['chunk_id']
        keep_pairs = np.zeros(n_pairs, dtype=bool)
        keep_pairs[pp[new]] = True
        for prefix, pf in (('e_', 'e_pair'), ('b_', 'b_pair'), ('p_', 'p_pair')):
            m = keep_pairs[z[pf]]
            for k in z.files:
                if k.startswith(prefix):
                    arrays[k].append(z[k][m])
        t = pd.read_parquet(r['path'].replace('.npz', '_texts.parquet'))
        texts.append(t[keep_pairs[t['pair'].values]])
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    texts = pd.concat(texts, ignore_index=True)
    return stats, df, cf, dom_cnt, arrays, texts


# ============================================================ признаки (векторно, numpy)


class Scorer:
    def __init__(self, a, stats, df, cf, n_pairs):
        self.a, self.n = a, n_pairs
        N = stats['N']
        self.avg = {z: max(stats[f'sum_{z}'] / max(N, 1), 1e-9) for z in 'tbhu'}
        self.idf_all = np.log(1.0 + (N - df + 0.5) / (df + 0.5))
        idf = self.idf_all[a['e_tid']]
        self.w_e = idf * a['e_qtf']
        self.qnorm = self._sum(self.w_e)
        self.qnorm[self.qnorm == 0] = 1.0
        self.nterms = self._sum(a['e_qtf'])
        self.nterms[self.nterms == 0] = 1.0
        lt = np.zeros(n_pairs)
        lb = np.zeros(n_pairs)
        lu = np.zeros(n_pairs)
        lt[a['p_pair']], lb[a['p_pair']], lu[a['p_pair']] = a['p_lt'], a['p_lb'], a['p_lu']
        self.lt, self.lb, self.lu = lt, lb, lu
        e = a['e_pair']
        self.lt_e, self.lb_e = lt[e], lb[e]
        self.lh_e = np.minimum(self.lb_e, HEAD_LEN)
        self.lu_e = lu[e]
        # P(w|C) для LM: cf и число токенов считаются по документам-кандидатам (~40% корпуса),
        # это выборка коллекции; df и idf — по всему корпусу
        cand = max(stats['cand_tokens'], 1)
        self.pc_e = np.maximum(cf / cand, 0.5 / cand)[a['e_tid']]
        self.w_bi = self.idf_all[a['b_a']] + self.idf_all[a['b_b']]
        self.bi_norm = np.bincount(a['b_pair'], weights=self.w_bi, minlength=n_pairs)
        self.bi_norm[self.bi_norm == 0] = 1.0

    def _sum(self, v):
        return np.bincount(self.a['e_pair'], weights=v, minlength=self.n)

    def _per_pair(self, v):
        return self._sum(v) / self.qnorm

    def bm25f(self, k1, b_t, b_b, b_h, w_t, w_h, w_u):
        a = self.a

        def norm(b, length, avg):
            return np.maximum(1 - b + b * length / avg, 1e-6)

        tf = (w_t * a['e_tft'] / norm(b_t, self.lt_e, self.avg['t'])
              + a['e_tfb'] / norm(b_b, self.lb_e, self.avg['b'])
              + w_h * a['e_tfh'] / norm(b_h, self.lh_e, self.avg['h'])
              + w_u * a['e_tfu'])
        return self._sum(self.w_e * tf / (k1 + tf))

    def bm25_zone(self, tf, length, avg, k1=1.2, b=0.75):
        tfn = tf / np.maximum(1 - b + b * length / avg, 1e-6)
        return self._sum(self.w_e * tfn * (k1 + 1) / (k1 + tfn))

    def lm_dirichlet(self, mu):
        a = self.a
        tf = a['e_tft'] + a['e_tfb']
        val = np.log((tf + mu * self.pc_e) / (self.lt_e + self.lb_e + mu))
        return self._sum(val * a['e_qtf']) / self.nterms

    def bi(self, c):
        return np.bincount(self.a['b_pair'], weights=self.w_bi * c / (c + 1.0), minlength=self.n) / self.bi_norm


def group_max(keys, values, n):
    out = np.zeros(n)
    np.maximum.at(out, keys, values)
    return out


def build_feature_frame(pairs, queries, qseq, a, stats, df, cf, dom_cnt):
    n = len(pairs['doc'])
    sc = Scorer(a, stats, df, cf, n)
    feats = scorer_features(sc)
    found = np.zeros(n, dtype=bool)
    found[a['p_pair']] = True
    feats['found'] = found.astype(float)

    qkeys = np.asarray(pairs['qkey'])
    texts_q = pd.Series([queries[q] for q in qkeys])
    toks = texts_q.map(tokenize)
    feats['q_ntokens'] = toks.map(len).values.astype(float)
    feats['q_chars'] = texts_q.str.len().values.astype(float)
    feats['q_has_digit'] = texts_q.str.contains(r'\d').values.astype(float)
    feats['q_has_latin'] = texts_q.str.contains(r'[a-zA-Z]').values.astype(float)
    feats['q_n_cand'] = pd.Series(qkeys).map(pd.Series(qkeys).value_counts()).values.astype(float)

    urls = pd.Series(pairs['url'])
    dom = urls.map(domain_of)
    path = urls.map(lambda u: urlsplit(u if '://' in u else 'http://' + u).path if u else '')
    feats['url_chars'] = urls.str.len().values.astype(float)
    feats['url_depth'] = path.map(lambda s: len([x for x in s.split('/') if x])).values.astype(float)
    feats['url_is_root'] = (path.isin(['', '/'])).values.astype(float)
    feats['url_has_query'] = urls.str.contains(r'\?').values.astype(float)
    feats['url_digits'] = urls.str.count(r'\d').values.astype(float)
    feats['url_https'] = urls.str.startswith('https').values.astype(float)
    tld = dom.map(lambda h: h.rsplit('.', 1)[-1] if '.' in h else '')
    tld_codes = {'ru': 1, 'com': 2, 'org': 3, 'net': 4, 'su': 5, 'xn--p1ai': 6, 'info': 7, 'ua': 8, 'by': 9, 'kz': 10}
    feats['url_tld'] = tld.map(lambda t: tld_codes.get(t, 0)).values.astype(float)
    feats['dom_corpus_docs'] = np.log1p(dom.map(lambda d: dom_cnt.get(d, 0)).values.astype(float))
    feats['dom_cand_pairs'] = np.log1p(dom.map(dom.value_counts()).values.astype(float))
    key_qd = pd.Series(qkeys) + '|' + dom
    feats['dom_in_query'] = key_qd.map(key_qd.value_counts()).values.astype(float)

    frame = pd.DataFrame(feats)
    frame.insert(0, 'qkey', qkeys)
    frame.insert(1, 'doc', pairs['doc'])
    frame.insert(2, 'label', pairs['label'])
    frame.insert(3, 'object_id', pairs['object_id'])
    frame.insert(4, 'source', pairs['source'])
    frame.insert(5, 'domain', dom.values)
    # диагностика (в модель НЕ идёт): номер DocumentId — проверяем, не кодирует ли он порядок выдачи
    frame['diag_docnum'] = pd.Series(pairs['doc']).str.extract(r'(\d+)')[0].astype(float).values
    return frame


def scorer_features(sc):
    a = sc.a
    f = {}
    f['bm25f_hw2'] = sc.bm25f(**BM25F_HW2)
    f['bm25f_std'] = sc.bm25f(**BM25F_STD)
    f['bm25_title'] = sc.bm25_zone(a['e_tft'], sc.lt_e, sc.avg['t'], b=0.5)
    f['bm25_body'] = sc.bm25_zone(a['e_tfb'], sc.lb_e, sc.avg['b'])
    f['bm25_head'] = sc.bm25_zone(a['e_tfh'], sc.lh_e, sc.avg['h'], b=0.25)
    f['bm25_url'] = sc.bm25_zone(a['e_tfu'] + a['e_tru'], sc.lu_e, sc.avg['u'], b=0.3)
    f['lm_dir100'] = sc.lm_dirichlet(100.0)
    f['lm_dir2000'] = sc.lm_dirichlet(2000.0)
    in_t, in_b = a['e_tft'] > 0, a['e_tfb'] > 0
    f['cov_doc'] = sc._per_pair(sc.w_e * (in_t | in_b))
    f['cov_title'] = sc._per_pair(sc.w_e * in_t)
    f['cov_body'] = sc._per_pair(sc.w_e * in_b)
    f['cov_head'] = sc._per_pair(sc.w_e * (a['e_tfh'] > 0))
    f['cov_url'] = sc._per_pair(sc.w_e * ((a['e_tfu'] + a['e_tru']) > 0))
    f['cov_title_cnt'] = sc._sum(a['e_qtf'] * in_t) / sc.nterms
    f['all_in_title'] = (f['cov_title_cnt'] >= 1 - 1e-9).astype(float)
    f['all_in_doc'] = (sc._sum(a['e_qtf'] * (in_t | in_b)) / sc.nterms >= 1 - 1e-9).astype(float)
    f['first_pos'] = sc._per_pair(
        sc.w_e * np.where(a['e_fp'] >= 0, 1.0 / np.log2(2.0 + np.maximum(a['e_fp'], 0)), 0.0))
    f['first_pos_title'] = sc._per_pair(
        sc.w_e * np.where(a['e_fpt'] >= 0, 1.0 / np.log2(2.0 + np.maximum(a['e_fpt'], 0)), 0.0))
    f['tf_body_sum'] = sc._sum(a['e_tfb'])
    f['tf_body_rel'] = f['tf_body_sum'] / np.maximum(sc.lb, 1)
    f['bi_ord'] = sc.bi(a['b_ord'])
    f['bi_unord'] = sc.bi(a['b_unord'])
    f['bi_title'] = sc.bi(a['b_tord'])
    pv = lambda k: np.bincount(a['p_pair'], weights=a[k], minlength=sc.n)
    f['min_window'] = pv('p_win')
    f['phrase_title'] = pv('p_phr_t')
    f['phrase_body'] = pv('p_phr_b')
    f['title_query_share'] = pv('p_tmatch') / np.maximum(sc.lt, 1)
    f['len_title'] = sc.lt
    f['len_body'] = sc.lb
    f['len_url_tokens'] = sc.lu
    idf_e = sc.idf_all[a['e_tid']]
    f['q_idf_sum'] = sc._sum(sc.w_e)
    f['q_idf_max'] = group_max(a['e_pair'], idf_e, sc.n)
    f['q_nterms'] = sc._sum(a['e_qtf'])
    return f


# ============================================================ точка входа


def build(data_dir, work_dir, extra_train=(), with_train=True, workers=4, log=print, tag=''):
    t0 = timer()
    os.makedirs(work_dir, exist_ok=True)
    pairs, queries = load_pairs(data_dir, extra_train, with_train=with_train)
    n_pairs = len(pairs['doc'])
    qa = QueryAnalyzer()
    qseq = {q: qa.analyze_query(t) for q, t in queries.items()}
    fmap = qa.form_map()
    translits = [translit_variants(l) for l in qa.lemmas]
    pair_seq = [qseq[q] for q in pairs['qkey']]
    log(f'pairs: {n_pairs} ({sum(1 for s in pairs["source"] if s != "t")} train), '
        f'queries: {len(queries)}, lemmas: {len(qa.lemmas)}, forms: {len(fmap)}')

    tmp_dir = os.path.join(work_dir, f'tmp_chunks{tag}')
    os.makedirs(tmp_dir, exist_ok=True)
    results = scan_corpus(os.path.join(data_dir, 'vkmarco-docs.tsv'), pairs['doc'], pair_seq, fmap,
                          translits, len(qa.lemmas), tmp_dir, workers, log)
    stats, df, cf, dom_cnt, arrays, texts = merge_chunks(results, n_pairs, len(qa.lemmas))
    log(f'corpus: {stats["N"]} docs, avg title {stats["sum_t"] / max(stats["N"], 1):.1f}, '
        f'avg body {stats["sum_b"] / max(stats["N"], 1):.1f} tokens; {timer() - t0:.0f}s')

    url_by_pair = np.array([''] * n_pairs, dtype=object)
    url_by_pair[texts['pair'].values] = texts['url'].values
    pairs['url'] = list(url_by_pair)
    frame = build_feature_frame(pairs, queries, qseq, arrays, stats, df, cf, dom_cnt)
    missing = int((frame['found'] == 0).sum())
    if missing:
        print(f'WARNING: {missing} pairs refer to documents missing in the corpus', file=sys.stderr)

    texts = texts.rename(columns={'pair': 'pair_idx'})
    texts['qkey'] = frame['qkey'].values[texts['pair_idx'].values]
    texts['doc'] = frame['doc'].values[texts['pair_idx'].values]
    texts['query'] = texts['qkey'].map(queries)
    frame.to_parquet(os.path.join(work_dir, f'features{tag}.parquet'), index=False)
    texts.to_parquet(os.path.join(work_dir, f'texts{tag}.parquet'), index=False)
    with open(os.path.join(work_dir, f'corpus_stats{tag}.json'), 'w') as fjson:
        json.dump({k: int(v) for k, v in stats.items()}, fjson)
    for r in results:
        os.remove(r['path'])
        os.remove(r['path'].replace('.npz', '_texts.parquet'))
    os.rmdir(tmp_dir)
    log(f'features: {frame.shape}, saved to {work_dir}; {timer() - t0:.0f}s')
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--work_dir', default='work')
    ap.add_argument('--extra_train', nargs='*', default=[],
                    help='папки с дополнительными размеченными запросами (ДЗ2/ДЗ4) в том же формате')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2)))
    args = ap.parse_args()
    t0 = timer()
    build(args.data_dir, args.work_dir, args.extra_train, workers=args.workers,
          log=lambda m: print(f'[{timer() - t0:7.1f}s] {m}', flush=True))


if __name__ == '__main__':
    main()
