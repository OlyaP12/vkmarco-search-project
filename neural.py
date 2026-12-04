# -*- coding: utf-8 -*-
"""Нейросетевые признаки. Нужна GPU (на CPU работает, но очень медленно).

Подкоманды:
  bienc     — косинус эмбеддингов multilingual-e5 без дообучения (для всех пар, утечки нет);
  ce-train  — дообучение кросс-энкодера на части обучающих запросов (фолд k из K)
              и скоринг отложенных запросов этого фолда + всех тестовых пар;
  ce-predict — скоринг тестовых пар готовыми весами всех фолдов (используется в solution.py);
  merge     — собрать OOF-скоры фолдов в work/neural.parquet.

Схема без утечки: обучающие запросы делятся на K=2 фолда по запросам. Кросс-энкодер фолда k
учится на запросах остальных фолдов и предсказывает запросы фолда k. Так у каждой обучающей
пары есть скор модели, которая её не видела, и его можно честно подавать в LTR как признак.
Тестовые пары получают среднее скоров K моделей.

Вход кросс-энкодера: [запрос] </s> [заголовок | домен и путь URL | лучший пассаж | начало body].
«Лучший пассаж» — окно из 80 токенов body с наибольшим числом слов запроса (features.py).
"""

import argparse
import json
import math
import os
import random
import time
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import SEED, query_folds

E5_DEFAULT = 'intfloat/multilingual-e5-base'
CE_DEFAULT = 'intfloat/multilingual-e5-base'


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def log(msg):
    print(time.strftime('[%H:%M:%S] ') + msg, flush=True)


def url_words(url):
    try:
        s = urlsplit(url if '://' in url else 'http://' + url)
    except ValueError:
        return url
    host = (s.hostname or '').removeprefix('www.')
    path = unquote(s.path, errors='ignore').replace('/', ' ').replace('-', ' ').replace('_', ' ')
    return (host + ' ' + path).strip()


def ce_doc_text(row_title, row_url, row_passage, row_head):
    parts = [row_title.strip() or '-', url_words(row_url)]
    if row_passage:
        parts.append(row_passage)
    parts.append(row_head)
    return ' | '.join(parts)


def load_texts(work_dir, tag=''):
    t = pd.read_parquet(os.path.join(work_dir, f'texts{tag}.parquet'))
    t['title'] = t['title'].fillna('')
    t['head'] = t['head'].fillna('')
    t['passage'] = t['passage'].fillna('')
    return t


def labels_for(work_dir, texts, tag=''):
    f = pd.read_parquet(os.path.join(work_dir, f'features{tag}.parquet'), columns=['label', 'source'])
    return f['label'].values[texts['pair_idx'].values], f['source'].values[texts['pair_idx'].values]


# ============================================================ bi-encoder (e5, без обучения)


@torch.no_grad()
def encode(model, tok, texts, max_len, bs, dev):
    order = np.argsort([len(x) for x in texts])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], max_length=max_len, truncation=True, padding=True,
                  return_tensors='pt').to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
            h = model(**enc).last_hidden_state
        m = enc['attention_mask'].unsqueeze(-1).float()
        e = (h.float() * m).sum(1) / m.sum(1).clamp(min=1)
        out[idx] = torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
        if (i // bs) % 200 == 0:
            log(f'  encoded {i}/{len(texts)}')
    return out


def cmd_bienc(args):
    from transformers import AutoModel, AutoTokenizer
    dev = device()
    texts = load_texts(args.work_dir, args.tag)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(dev).eval()
    docs = texts.drop_duplicates('doc')
    doc_txt = ['passage: ' + (t + '. ' + h)[:3000] for t, h in zip(docs['title'], docs['head'])]
    q_uniq = texts.drop_duplicates('qkey')
    q_txt = ['query: ' + q for q in q_uniq['query']]
    log(f'bi-encoder {args.model}: {len(doc_txt)} docs, {len(q_txt)} queries on {dev}')
    qe = encode(model, tok, q_txt, 64, args.batch_size, dev)
    de = encode(model, tok, doc_txt, args.max_len, args.batch_size, dev)
    qi = pd.Series(np.arange(len(q_uniq)), index=q_uniq['qkey'].values)[texts['qkey']].values
    di = pd.Series(np.arange(len(docs)), index=docs['doc'].values)[texts['doc']].values
    cos = (qe[qi] * de[di]).sum(1)
    out = pd.DataFrame({'pair_idx': texts['pair_idx'].values, 'e5_cos': cos})
    out.to_parquet(os.path.join(args.work_dir, f'neural_e5{args.tag}.parquet'), index=False)
    if not args.tag:  # настройки нужны solution.py, чтобы посчитать признак так же
        os.makedirs(args.model_dir, exist_ok=True)
        with open(os.path.join(args.model_dir, 'e5_config.json'), 'w') as f:
            json.dump({'model': args.model, 'max_len': args.max_len}, f)
    log(f'saved e5_cos for {len(out)} pairs')


# ============================================================ кросс-энкодер


class PairCollator:
    def __init__(self, tok, max_len):
        self.tok, self.max_len = tok, max_len

    def __call__(self, queries, docs):
        return self.tok(list(queries), list(docs), max_length=self.max_len, truncation='only_second',
                        padding=True, return_tensors='pt')


@torch.no_grad()
def ce_score(model, collate, queries, docs, bs, dev):
    model.eval()
    order = np.argsort([len(d) for d in docs])
    out = np.zeros(len(docs), dtype=np.float32)
    for i in range(0, len(docs), bs):
        idx = order[i:i + bs]
        enc = collate([queries[j] for j in idx], [docs[j] for j in idx]).to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
            out[idx] = model(**enc).logits.float().squeeze(-1).cpu().numpy()
        if (i // bs) % 500 == 0:
            log(f'  scored {i}/{len(docs)}')
    return out


def make_groups(qkeys, labels, group_size, groups_per_query, rng):
    """Списки по group_size документов одного запроса; в каждом есть документ с максимальной оценкой."""
    by_q = {}
    for i, (q, l) in enumerate(zip(qkeys, labels)):
        by_q.setdefault(q, []).append(i)
    groups = []
    for q, idx in by_q.items():
        idx = np.array(idx)
        lab = labels[idx]
        if lab.max() == lab.min():
            continue  # одинаковые оценки — для listwise-лосса градиента нет
        top = idx[lab == lab.max()]
        for _ in range(groups_per_query):
            first = rng.choice(top)
            rest = idx[idx != first]
            k = min(group_size - 1, len(rest))
            groups.append(np.concatenate([[first], rng.choice(rest, k, replace=False)]))
    rng.shuffle(groups)
    return groups


def listwise_loss(scores, labels, mask):
    """Softmax cross-entropy между распределением скоров и gain-ами 2^rel - 1 внутри списка."""
    gains = (2.0 ** labels - 1.0) * mask
    target = gains / gains.sum(1, keepdim=True).clamp(min=1e-9)
    logp = torch.log_softmax(scores.masked_fill(mask == 0, -1e4), dim=1)
    return -(target * logp).sum(1).mean()


def cmd_ce_train(args):
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)
    set_seed(args.seed + args.fold)
    dev = device()
    texts = load_texts(args.work_dir, args.tag)
    labels, source = labels_for(args.work_dir, texts, args.tag)
    is_train = source != 't'
    folds = np.full(len(texts), -1)
    folds[is_train] = query_folds(texts['qkey'].values[is_train], args.n_folds, seed=SEED)
    tr = np.flatnonzero(is_train & (folds != args.fold))
    if args.max_train_queries:
        qs = pd.unique(texts['qkey'].values[tr])[:args.max_train_queries]
        tr = tr[np.isin(texts['qkey'].values[tr], qs)]
    doc_txt = [ce_doc_text(*r) for r in zip(texts['title'], texts['url'], texts['passage'], texts['head'])]
    queries = texts['query'].tolist()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(dev)
    collate = PairCollator(tok, args.max_len)
    rng = np.random.RandomState(args.seed + args.fold)
    groups = []
    for _ in range(args.epochs):
        groups += make_groups(texts['qkey'].values[tr], labels[tr], args.group_size, args.groups_per_query, rng)
    # локальные индексы -> глобальные
    groups = [tr[g] for g in groups]
    steps = math.ceil(len(groups) / args.queries_per_batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda')
    log(f'CE fold {args.fold}/{args.n_folds}: {len(np.unique(texts["qkey"].values[tr]))} train queries, '
        f'{len(groups)} groups x {args.group_size}, {steps} steps on {dev}')
    model.train()
    t0 = time.time()
    run = 0.0
    for s in range(steps):
        batch = groups[s * args.queries_per_batch:(s + 1) * args.queries_per_batch]
        G = max(len(g) for g in batch)
        flat = [j for g in batch for j in g]
        enc = collate([queries[j] for j in flat], [doc_txt[j] for j in flat]).to(dev)
        lab = torch.zeros(len(batch), G, device=dev)
        mask = torch.zeros(len(batch), G, device=dev)
        pos = []
        for b, g in enumerate(batch):
            lab[b, :len(g)] = torch.tensor(labels[g], dtype=torch.float32)
            mask[b, :len(g)] = 1
            pos += [(b, c) for c in range(len(g))]
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda'):
            logits = model(**enc).logits.float().squeeze(-1)
        sc = torch.full((len(batch), G), 0.0, device=dev)
        bi = torch.tensor([p[0] for p in pos], device=dev)
        ci = torch.tensor([p[1] for p in pos], device=dev)
        sc = sc.index_put((bi, ci), logits)
        loss = listwise_loss(sc, lab, mask)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
        if s % 100 == 0 or s == steps - 1:
            log(f'  step {s}/{steps} loss {run:.4f} ({time.time() - t0:.0f}s)')

    out_dir = os.path.join(args.model_dir, f'ce_fold{args.fold}')
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    with open(os.path.join(out_dir, 'ranker_config.json'), 'w') as f:
        json.dump({'max_len': args.max_len, 'base_model': args.model, 'fold': args.fold,
                   'n_folds': args.n_folds}, f)
    log(f'saved CE to {out_dir}; train time {time.time() - t0:.0f}s')

    held = np.flatnonzero(is_train & (folds == args.fold)) if not args.skip_oof else np.array([], int)
    test = np.flatnonzero(~is_train)
    idx = np.concatenate([held, test])
    scores = ce_score(model, collate, [queries[j] for j in idx], [doc_txt[j] for j in idx],
                      args.infer_batch_size, dev)
    out = pd.DataFrame({'pair_idx': texts['pair_idx'].values[idx], 'ce': scores,
                        'is_test': ~is_train[idx], 'fold': args.fold})
    out.to_parquet(os.path.join(args.work_dir, f'neural_ce_fold{args.fold}{args.tag}.parquet'), index=False)
    log(f'scored {len(held)} held-out train pairs and {len(test)} test pairs')


def cmd_ce_predict(args):
    """Скоры тестовых пар всеми моделями фолдов (для solution.py)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = device()
    texts = load_texts(args.work_dir, args.tag)
    doc_txt = [ce_doc_text(*r) for r in zip(texts['title'], texts['url'], texts['passage'], texts['head'])]
    queries = texts['query'].tolist()
    folds = sorted(d for d in os.listdir(args.model_dir) if d.startswith('ce_fold'))
    total = np.zeros(len(texts))
    for d in folds:
        path = os.path.join(args.model_dir, d)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(dev)
        with open(os.path.join(path, 'ranker_config.json')) as f:
            max_len = json.load(f)['max_len']
        log(f'scoring {len(texts)} pairs with {d} (max_len {max_len})')
        total += ce_score(model, PairCollator(tok, max_len), queries, doc_txt, args.infer_batch_size, dev)
        del model
        torch.cuda.empty_cache()
    out = pd.DataFrame({'pair_idx': texts['pair_idx'].values, 'ce': total / max(len(folds), 1)})
    out.to_parquet(os.path.join(args.work_dir, f'neural_ce_test{args.tag}.parquet'), index=False)


def cmd_merge(args):
    """work/neural.parquet: pair_idx, ce (OOF для трейна, среднее фолдов для теста), e5_cos."""
    parts = [pd.read_parquet(os.path.join(args.work_dir, f))
             for f in sorted(os.listdir(args.work_dir)) if f.startswith('neural_ce_fold')]
    res = None
    if parts:
        ce = pd.concat(parts)
        res = ce.groupby('pair_idx', as_index=False)['ce'].mean()
    e5 = os.path.join(args.work_dir, 'neural_e5.parquet')
    if os.path.exists(e5):
        e = pd.read_parquet(e5)
        res = e if res is None else res.merge(e, on='pair_idx', how='outer')
    res.to_parquet(os.path.join(args.work_dir, 'neural.parquet'), index=False)
    log(f'neural.parquet: {res.shape}, columns {list(res.columns)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('bienc', 'ce-train', 'ce-predict', 'merge'):
        p = sub.add_parser(name)
        p.add_argument('--work_dir', default='work')
        p.add_argument('--tag', default='', help='суффикс файлов work (solution.py пишет _test)')
        p.add_argument('--model_dir', default='model')
        p.add_argument('--max_len', type=int, default=256)
        p.add_argument('--batch_size', type=int, default=128)
        p.add_argument('--infer_batch_size', type=int, default=128)
        p.add_argument('--seed', type=int, default=SEED)
        if name == 'bienc':
            p.add_argument('--model', default=E5_DEFAULT)
        if name == 'ce-train':
            p.add_argument('--model', default=CE_DEFAULT)
            p.add_argument('--fold', type=int, required=True)
            p.add_argument('--n_folds', type=int, default=2)
            p.add_argument('--epochs', type=int, default=1)
            p.add_argument('--groups_per_query', type=int, default=2)
            p.add_argument('--group_size', type=int, default=8)
            p.add_argument('--queries_per_batch', type=int, default=4)
            p.add_argument('--lr', type=float, default=2e-5)
            p.add_argument('--max_train_queries', type=int, default=0, help='для быстрых проверок')
            p.add_argument('--skip_oof', action='store_true')
    args = ap.parse_args()
    {'bienc': cmd_bienc, 'ce-train': cmd_ce_train, 'ce-predict': cmd_ce_predict, 'merge': cmd_merge}[args.cmd](args)


if __name__ == '__main__':
    main()
