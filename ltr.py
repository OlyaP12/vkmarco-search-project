# -*- coding: utf-8 -*-
"""Матрица признаков для обучения ранжированию и модели (общие для train.py и solution.py)."""

import os
import tempfile

import numpy as np
import pandas as pd

from common import SEED, group_sizes, query_folds

ID_COLS = {'qkey', 'doc', 'label', 'object_id', 'source', 'domain', 'diag_docnum', 'found', 'pair_idx'}
NEURAL_COLS = ['e5_cos', 'ce']
DOMAIN_COLS = ['dom_prior', 'dom_prior_rel', 'dom_train_n']
DOMAIN_SMOOTH = 20.0


def text_columns(frame):
    return [c for c in frame.columns if c not in ID_COLS and c not in NEURAL_COLS
            and c not in DOMAIN_COLS and not c.endswith(('_qz', '_qmm'))]


def is_query_level(c):
    return c.startswith('q_')


def add_query_norm(frame, cols):
    """z-score и min-max каждого признака документа внутри запроса (главный рычаг ДЗ3)."""
    g = frame.groupby('qkey', sort=False)[cols]
    mean, std = g.transform('mean'), g.transform('std').fillna(0)
    mn, mx = g.transform('min'), g.transform('max')
    z = (frame[cols] - mean) / (std + 1e-9)
    mm = (frame[cols] - mn) / (mx - mn + 1e-9)
    z.columns = [c + '_qz' for c in cols]
    mm.columns = [c + '_qmm' for c in cols]
    return pd.concat([z, mm], axis=1)


# ---------------------------------------------------------------- domain prior (target encoding)


def domain_table(domain, label, qkey):
    """Статистика оценок по доменам: сумма меток, сумма (метка − средняя метка запроса), число пар."""
    d = pd.DataFrame({'domain': domain, 'label': label, 'qkey': qkey})
    d['rel'] = d['label'] - d.groupby('qkey')['label'].transform('mean')
    t = d.groupby('domain').agg(s=('label', 'sum'), r=('rel', 'sum'), n=('label', 'size'))
    return t, float(d['label'].mean())


def apply_domain(domain, table, gmean):
    t = table.reindex(domain)
    n = t['n'].fillna(0).values
    s = t['s'].fillna(0).values
    r = t['r'].fillna(0).values
    return pd.DataFrame({
        'dom_prior': (s + DOMAIN_SMOOTH * gmean) / (n + DOMAIN_SMOOTH),
        'dom_prior_rel': r / (n + DOMAIN_SMOOTH),
        'dom_train_n': np.log1p(n),
    })


def domain_features(frame, fit_mask, apply_mask, n_inner=5):
    """Признаки домена без утечки.

    Пары из fit_mask (обучение) получают out-of-fold значения по n_inner фолдам запросов,
    пары из apply_mask — по всей статистике fit_mask.
    """
    out = pd.DataFrame(np.nan, index=np.arange(len(frame)), columns=DOMAIN_COLS)
    fit_idx = np.flatnonzero(fit_mask)
    dom, lab, qk = frame['domain'].values, frame['label'].values.astype(float), frame['qkey'].values
    inner = query_folds(qk[fit_idx], n_inner, seed=SEED + 1)
    for k in range(n_inner):
        tr, va = fit_idx[inner != k], fit_idx[inner == k]
        t, g = domain_table(dom[tr], lab[tr], qk[tr])
        out.iloc[va] = apply_domain(dom[va], t, g).values
    t, g = domain_table(dom[fit_idx], lab[fit_idx], qk[fit_idx])
    app = np.flatnonzero(apply_mask)
    out.iloc[app] = apply_domain(dom[app], t, g).values
    return out, (t, g)


# ---------------------------------------------------------------- модели

LGB_BASE = dict(objective='lambdarank', learning_rate=0.03, num_leaves=31, min_data_in_leaf=50,
                feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
                lambdarank_truncation_level=20, verbose=-1, deterministic=True, force_row_wise=True)
LGB_ROUNDS = 1200
LGB_FAST = dict(learning_rate=0.06)
LGB_FAST_ROUNDS = 500
CB_PARAMS = dict(loss_function='YetiRank', iterations=1500, learning_rate=0.05, depth=6,
                 l2_leaf_reg=3, verbose=0)
CB_FAST = dict(iterations=600, learning_rate=0.08)
CB_WEIGHT = 0.3


def fit_lgb(X, y, qkey, threads, fast=False, seed=SEED, **over):
    import lightgbm as lgb
    params = {**LGB_BASE, **(LGB_FAST if fast else {}), **over, 'seed': seed, 'num_threads': threads}
    rounds = LGB_FAST_ROUNDS if fast else LGB_ROUNDS
    return lgb.train(params, lgb.Dataset(X, y, group=group_sizes(qkey), free_raw_data=True), rounds)


def fit_cat(X, y, qkey, threads, fast=False, seed=SEED):
    from catboost import CatBoostRanker, Pool
    params = {**CB_PARAMS, **(CB_FAST if fast else {})}
    m = CatBoostRanker(**params, random_seed=seed, thread_count=threads, train_dir=tempfile.mkdtemp())
    m.fit(Pool(X, y, group_id=pd.factorize(qkey)[0]))
    return m


def cat_to_bytes(m):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = os.path.join(tmp, 'cb.cbm')
        m.save_model(path)
        with open(path, 'rb') as f:
            return f.read()


def cat_from_bytes(b):
    from catboost import CatBoostRanker
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = os.path.join(tmp, 'cb.cbm')
        with open(path, 'wb') as f:
            f.write(b)
        m = CatBoostRanker()
        m.load_model(path)
    return m


def query_zscore(scores, qkey):
    s = pd.Series(np.asarray(scores, dtype=float))
    g = s.groupby(np.asarray(qkey))
    return ((s - g.transform('mean')) / (g.transform('std').fillna(0) + 1e-9)).values


def ensemble(lgb_scores, cat_score, qkey, cb_weight=CB_WEIGHT):
    """z-нормировка скоров каждой модели внутри запроса, затем взвешенное среднее."""
    s = np.zeros(len(qkey))
    for x in lgb_scores:
        s += (1 - cb_weight) / len(lgb_scores) * query_zscore(x, qkey)
    if cat_score is not None:
        s += cb_weight * query_zscore(cat_score, qkey)
    return s


def hw2_formula(frame, ref_mask):
    """Итоговая линейная формула ДЗ2: z(BM25F) + 0.3 z(bi_title) + 0.2 z(url) + 0.1 z(bi_ord) + 0.1 z(first_pos)."""
    def z(c):
        x = frame[c].values
        mu, sd = x[ref_mask].mean(), x[ref_mask].std()
        return (x - mu) / (sd if sd > 1e-12 else 1.0)
    return z('bm25f_hw2') + 0.3 * z('bi_title') + 0.2 * z('cov_url') + 0.1 * z('bi_ord') + 0.1 * z('first_pos')
