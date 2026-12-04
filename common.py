# -*- coding: utf-8 -*-
"""Общие функции: чтение данных, токенизация и лемматизация запросов, nDCG@10, фолды."""

import csv
import math
import os
import re
from collections import defaultdict

import numpy as np

SEED = 42

# ---------------------------------------------------------------- чтение данных


def read_queries(path):
    """QueryId -> QueryText."""
    queries = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            parts = line.split('\t', 1)
            queries[int(parts[0])] = parts[1] if len(parts) > 1 else ''
    return queries


def read_qrels(path):
    """Список (QueryId, DocumentId, Label) в порядке файла. Формат: QueryId 0 DocumentId Label."""
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            rows.append((int(parts[0]), parts[2], int(parts[3])))
    return rows


def read_objects(path):
    with open(path, encoding='utf-8') as f:
        return [(int(r['ObjectId']), int(r['QueryId']), r['DocumentId']) for r in csv.DictReader(f)]


def load_pairs(data_dir, extra_train=(), with_train=True):
    """Все пары «запрос — документ» одной таблицей.

    Возвращает (pairs, queries):
      pairs   — dict списков: qkey, doc, label (-1 у теста), object_id (-1 у трейна), source
      queries — qkey -> текст запроса
    qkey — строка 'src:QueryId', чтобы id запросов из разных наборов (проект, ДЗ2, ДЗ4) не путались.
    """
    pairs = defaultdict(list)
    queries = {}
    sources = []
    if with_train:
        sources.append(('p', data_dir))
        for i, d in enumerate(extra_train):
            sources.append((f'x{i}', d))
    for src, d in sources:
        qs = read_queries(os.path.join(d, 'vkmarco-doctrain-queries.tsv'))
        seen = set()
        for q, doc, label in read_qrels(os.path.join(d, 'vkmarco-doctrain-qrels.tsv')):
            if q not in qs or (q, doc) in seen:
                continue
            seen.add((q, doc))
            key = f'{src}:{q}'
            queries[key] = qs[q]
            pairs['qkey'].append(key)
            pairs['doc'].append(doc)
            pairs['label'].append(label)
            pairs['object_id'].append(-1)
            pairs['source'].append(src)
    test_q = read_queries(os.path.join(data_dir, 'vkmarco-doceval-queries.tsv'))
    for oid, q, doc in read_objects(os.path.join(data_dir, 'objects.csv')):
        key = f't:{q}'
        queries[key] = test_q.get(q, '')
        pairs['qkey'].append(key)
        pairs['doc'].append(doc)
        pairs['label'].append(-1)
        pairs['object_id'].append(oid)
        pairs['source'].append('t')
    return dict(pairs), queries


# ---------------------------------------------------------------- текст

TOKEN_RE = re.compile(r'[0-9a-zа-я]+')
LATIN_RE = re.compile(r'^[a-z]+$')
CYR_RE = re.compile(r'[а-я]')

STOP_WORDS = set("""
а без более бы был была были было быть в вам вас весь во вот все всего всех вы
где да даже для до его ее если есть еще же за здесь и из или им их к как
когда кто ли либо мне может мы на над надо наш не него нее нет ни них но ну
о об однако он она они оно от очень по под при про с со так также такой там
те тем то того тоже той только том ты у уже хотя чего чей чем что чтобы чье
чья эта эти это этот я нибудь
the a an of in on for to and or is are be with by at from
""".split())


def normalize(text):
    return text.lower().replace('ё', 'е')


def tokenize(text):
    return TOKEN_RE.findall(normalize(text))


TRANSLIT = {'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ж': 'zh', 'з': 'z',
            'и': 'i', 'й': 'y', 'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'о': 'o', 'п': 'p',
            'р': 'r', 'с': 's', 'т': 't', 'у': 'u', 'ф': 'f', 'х': 'h', 'ц': 'c', 'ч': 'ch',
            'ш': 'sh', 'щ': 'sch', 'ъ': '', 'ы': 'y', 'ь': '', 'э': 'e', 'ю': 'yu', 'я': 'ya'}
TRANSLIT_ALT = dict(TRANSLIT, **{'х': 'kh', 'ц': 'ts', 'й': 'i', 'щ': 'shch', 'ю': 'ju',
                                 'я': 'ja', 'ы': 'i', 'ж': 'j'})


def translit_variants(word):
    """Префиксы транслитерации леммы для поиска подстрокой в URL (moskva, kinopoisk...)."""
    if not CYR_RE.search(word):
        return [word] if len(word) >= 3 and not word.isdigit() else []
    out = set()
    for table in (TRANSLIT, TRANSLIT_ALT):
        t = ''.join(table.get(c, c) for c in word)
        if len(t) >= 4:
            out.add(t[:max(4, len(t) - 2)])
    return sorted(out)


class QueryAnalyzer:
    """Лемматизация слов запросов (из ДЗ2).

    Документы целиком не лемматизируются: для каждой леммы запроса pymorphy3 генерирует
    все словоформы (lexeme), и токены документа ищутся в словаре «словоформа -> id леммы».
    Для слов запроса это эквивалентно лемматизации документа.
    """

    def __init__(self):
        import pymorphy3
        self.morph = pymorphy3.MorphAnalyzer()
        self.lemma2id = {}
        self.lemmas = []
        self.forms = defaultdict(set)
        self._cache = {}

    def _analyze(self, word):
        if word in self._cache:
            return self._cache[word]
        if not CYR_RE.search(word):
            lemma, forms = word, {word}
            if LATIN_RE.match(word) and len(word) > 3:
                forms |= {word + 's', word[:-1] if word.endswith('s') else word}
        else:
            parses = self.morph.parse(word)
            lemma = normalize(parses[0].normal_form)
            forms = {word, lemma}
            for p in parses:
                if normalize(p.normal_form) == lemma:
                    forms.update(normalize(f.word) for f in p.lexeme)
        self._cache[word] = (lemma, forms)
        return lemma, forms

    def _term_id(self, lemma, forms):
        tid = self.lemma2id.get(lemma)
        if tid is None:
            tid = len(self.lemmas)
            self.lemma2id[lemma] = tid
            self.lemmas.append(lemma)
        for f in forms:
            self.forms[f].add(tid)
        return tid

    def analyze_query(self, text):
        """Последовательность id значимых слов запроса (в исходном порядке, с повторами)."""
        seq, stop_seq = [], []
        for w in tokenize(text):
            lemma, forms = self._analyze(w)
            tid = self._term_id(lemma, forms)
            (stop_seq if (w in STOP_WORDS or lemma in STOP_WORDS) else seq).append(tid)
        return seq if seq else stop_seq

    def form_map(self):
        return {f: tuple(sorted(t)) for f, t in self.forms.items()}


# ---------------------------------------------------------------- метрика


class Evaluator:
    """nDCG@10 по запросам, как на Kaggle: gain = 2^rel - 1, при равных скорах — исходный порядок строк."""

    def __init__(self, qkeys, labels, k=10):
        qkeys = np.asarray(qkeys)
        labels = np.asarray(labels, dtype=float)
        self.uq, inv = np.unique(qkeys, return_inverse=True)
        order = np.argsort(inv, kind='stable')
        counts = np.bincount(inv)
        Q, maxn = len(self.uq), counts.max()
        self.idx = np.zeros((Q, maxn), dtype=np.int64)
        self.mask = np.zeros((Q, maxn), dtype=bool)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        col = np.arange(len(order)) - np.repeat(starts, counts)
        row = inv[order]
        self.idx[row, col] = order
        self.mask[row, col] = True
        self.gain = np.where(self.mask, 2.0 ** labels[self.idx] - 1.0, 0.0)
        self.k = min(k, maxn)
        self.disc = 1.0 / np.log2(np.arange(2, self.k + 2))
        ideal = -np.sort(-self.gain, axis=1)[:, :self.k]
        self.idcg = (ideal * self.disc).sum(1)
        self.valid = self.idcg > 0
        self.row_of_pair = np.empty(len(qkeys), dtype=np.int64)
        self.row_of_pair[order] = row

    def per_query(self, scores):
        scores = np.asarray(scores, dtype=float)
        S = np.where(self.mask, scores[self.idx], -np.inf)
        order = np.argsort(-S, axis=1, kind='stable')[:, :self.k]
        g = np.take_along_axis(self.gain, order, axis=1)
        dcg = (g * self.disc).sum(1)
        return np.where(self.valid, dcg / np.where(self.valid, self.idcg, 1.0), 0.0)

    def mean(self, scores, qmask=None):
        w = self.valid.astype(float) if qmask is None else self.valid * qmask
        return float((self.per_query(scores) * w).sum() / max(w.sum(), 1))


def paired_diff(a, b):
    """Среднее разности по запросам и полуширина 95% интервала."""
    d = np.asarray(b) - np.asarray(a)
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return float(d.mean()), float(1.96 * se)


def query_folds(qkeys, n_folds, seed=SEED):
    """Номер фолда для каждой пары: запросы целиком, детерминированно."""
    uq = np.unique(np.asarray(qkeys))
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(uq))
    fold_of_q = np.empty(len(uq), dtype=np.int64)
    fold_of_q[perm] = np.arange(len(uq)) % n_folds
    m = dict(zip(uq, fold_of_q))
    return np.array([m[q] for q in qkeys], dtype=np.int64)


def group_sizes(qkeys):
    """Размеры групп подряд идущих одинаковых qkey (данные должны быть отсортированы по запросу)."""
    qkeys = np.asarray(qkeys)
    change = np.flatnonzero(qkeys[1:] != qkeys[:-1]) + 1
    bounds = np.concatenate([[0], change, [len(qkeys)]])
    return np.diff(bounds)
