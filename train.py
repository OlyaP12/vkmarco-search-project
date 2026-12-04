# -*- coding: utf-8 -*-
"""Обучение и анализ: CV-таблица вариантов (абляция), графики, финальные модели.

    python train.py --data_dir DATA --work_dir work --model_dir model [--folds 5] [--fast]

Шаги (каждый кэшируется в work/):
  1. features.py   — признаки всех пар (если нет work/features.parquet);
  2. neural.parquet — нейросетевые скоры (готовятся отдельно: neural.py, нужна GPU);
                      если файла нет, варианты с нейросетью пропускаются;
  3. CV по запросам: для каждого варианта OOF-скоры обучающих пар -> nDCG@10 по запросам,
     попарные разности с доверительным интервалом -> reports/results.csv, графики;
  4. финальные модели на всех обучающих запросах -> model/ltr.pkl (+ сабмишн для проверки).
"""

import argparse
import json
import os
import pickle
import sys
from timeit import default_timer as timer

import numpy as np
import pandas as pd

import ltr
from common import SEED, Evaluator, paired_diff, query_folds

THREADS = os.cpu_count() or 4


def log_factory():
    t0 = timer()
    return lambda m: print(f'[{timer() - t0:7.1f}s] {m}', flush=True)


def load_frame(work_dir, use_neural=True):
    frame = pd.read_parquet(os.path.join(work_dir, 'features.parquet'))
    frame['pair_idx'] = np.arange(len(frame))
    npath = os.path.join(work_dir, 'neural.parquet')
    if use_neural and os.path.exists(npath):
        neu = pd.read_parquet(npath)
        for c in ltr.NEURAL_COLS:
            if c in neu.columns:
                frame[c] = np.nan
                frame.loc[neu['pair_idx'].values, c] = neu[c].values
    return frame.sort_values('qkey', kind='stable').reset_index(drop=True)


class RowsEvaluator(Evaluator):
    """Evaluator по обучающим строкам; принимает скоры для всех строк frame."""

    def __init__(self, rows, qkeys, labels):
        super().__init__(qkeys, labels)
        self.rows = rows

    def per_query(self, scores):
        return super().per_query(np.asarray(scores)[self.rows])


class Design:
    """Собирает матрицу признаков нужного варианта из готовых блоков."""

    def __init__(self, frame):
        self.frame = frame
        self.text = ltr.text_columns(frame)
        self.neural = [c for c in ltr.NEURAL_COLS if c in frame.columns and frame[c].notna().any()]
        doc_cols = [c for c in self.text if not ltr.is_query_level(c)] + self.neural
        self.norm = ltr.add_query_norm(frame, doc_cols)

    def columns(self, norm, dom, neural):
        cols = list(self.text) + list(neural)
        if norm:
            base = [c for c in self.text if not ltr.is_query_level(c)] + list(neural)
            cols += [c + s for c in base for s in ('_qz', '_qmm')]
        if dom:
            cols += ltr.DOMAIN_COLS
        return cols

    def matrix(self, rows, cols, dom_df=None):
        parts = []
        f_cols = [c for c in cols if c in self.frame.columns]
        n_cols = [c for c in cols if c in self.norm.columns]
        d_cols = [c for c in cols if c in ltr.DOMAIN_COLS]
        X = [self.frame[f_cols].values[rows]]
        if n_cols:
            X.append(self.norm[n_cols].values[rows])
        if d_cols:
            X.append(dom_df[d_cols].values[rows])
        out = np.hstack(X).astype(np.float32)
        order = f_cols + n_cols + d_cols
        return out, order


def lgb_variants(design, fast):
    nn_e5 = [c for c in design.neural if c == 'e5_cos']
    nn_all = list(design.neural)
    v = [
        ('LGB: текстовые признаки', dict(norm=False, dom=False, neural=[])),
        ('LGB: + нормировка внутри запроса', dict(norm=True, dom=False, neural=[])),
        ('LGB: + domain prior (OOF)', dict(norm=True, dom=True, neural=[])),
    ]
    if nn_e5:
        v.append(('LGB: + e5 косинус', dict(norm=True, dom=True, neural=nn_e5)))
    if 'ce' in nn_all:
        v.append(('LGB: + кросс-энкодер (всё)', dict(norm=True, dom=True, neural=nn_all)))
    return v


def run_cv(frame, design, n_folds, fast, log, with_cat=True):
    tr_mask = (frame['source'] != 't').values
    tr = np.flatnonzero(tr_mask)
    qk = frame['qkey'].values
    y = frame['label'].values
    folds = np.full(len(frame), -1)
    folds[tr] = query_folds(qk[tr], n_folds)
    oof = {}
    variants = lgb_variants(design, fast)
    full_cfg = variants[-1][1]
    for k in range(n_folds):
        fit = np.flatnonzero(tr_mask & (folds != k))
        val = np.flatnonzero(folds == k)
        fit_m = np.zeros(len(frame), bool)
        fit_m[fit] = True
        val_m = np.zeros(len(frame), bool)
        val_m[val] = True
        dom_df, _ = ltr.domain_features(frame, fit_m, val_m)
        for name, cfg in variants:
            cols = design.columns(**cfg)
            Xf, _ = design.matrix(fit, cols, dom_df)
            Xv, _ = design.matrix(val, cols, dom_df)
            m = ltr.fit_lgb(Xf, y[fit], qk[fit], THREADS, fast=fast)
            oof.setdefault(name, np.zeros(len(frame)))[val] = m.predict(Xv)
        cols = design.columns(**full_cfg)
        Xf, _ = design.matrix(fit, cols, dom_df)
        Xv, _ = design.matrix(val, cols, dom_df)
        m = ltr.fit_lgb(Xf, y[fit], qk[fit], THREADS, fast=fast, objective='rank_xendcg')
        oof.setdefault('LGB xendcg (всё)', np.zeros(len(frame)))[val] = m.predict(Xv)
        if with_cat:
            c = ltr.fit_cat(Xf, y[fit], qk[fit], THREADS, fast=fast)
            oof.setdefault('CatBoost YetiRank (всё)', np.zeros(len(frame)))[val] = c.predict(Xv)
        log(f'  fold {k + 1}/{n_folds} done')
    last_lgb = variants[-1][0]
    ens = ltr.ensemble([oof[last_lgb], oof['LGB xendcg (всё)']],
                       oof.get('CatBoost YetiRank (всё)'), qk)
    oof['Ансамбль (итог)'] = ens
    return oof, folds


def make_table(ev, single, oof, order, ref_name):
    """Таблица вариантов: nDCG@10, разность с бейзлайном и с предыдущим шагом (95% ДИ)."""
    per_q = {}
    for name in order:
        sc = single.get(name, oof.get(name))
        per_q[name] = ev.per_query(sc)[ev.valid]
    rows = []
    prev = None
    for name in order:
        d_ref, ci_ref = paired_diff(per_q[ref_name], per_q[name])
        row = dict(variant=name, ndcg10=per_q[name].mean(), d_vs_baseline=d_ref, ci95_baseline=ci_ref)
        if prev is not None and name.startswith(('LGB', 'Ансамбль', 'CatBoost')):
            d, ci = paired_diff(per_q[prev], per_q[name])
            row.update(d_vs_prev=d, ci95_prev=ci, prev=prev)
        rows.append(row)
        if name.startswith('LGB:'):
            prev = name
    return pd.DataFrame(rows), per_q


def diagnostics(frame, ev, tr_rows):
    """Проверка: не кодирует ли номер DocumentId порядок выдачи / оценку (в модель не идёт)."""
    f = frame.iloc[tr_rows]
    r = f.groupby('qkey')['diag_docnum'].rank(method='first')
    res = {}
    sc = np.zeros(len(frame))
    sc[tr_rows] = -r.values
    res['ndcg_docnum_asc'] = ev.mean(sc)
    sc[tr_rows] = r.values
    res['ndcg_docnum_desc'] = ev.mean(sc)
    corr = f.assign(r=r.values).groupby('qkey').apply(
        lambda g: g['r'].corr(g['label'], method='spearman') if g['label'].nunique() > 1 else np.nan,
        include_groups=False)
    res['mean_spearman_rank_label'] = float(np.nanmean(corr.values))
    return res


def plots(table, per_q, frame, ev, ref_name, final_name, ce_name, importance, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # 1. варианты
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.2))
    colors = ['#c44e52' if n == final_name else ('#8c8c8c' if not n.startswith(('LGB', 'Cat', 'Анс')) else '#4c72b0')
              for n in t['variant']]
    ax.barh(t['variant'], t['ndcg10'], xerr=t['ci95_baseline'], color=colors, capsize=3)
    lo = t['ndcg10'].min() - 0.02
    ax.set_xlim(lo, t['ndcg10'].max() + 0.015)
    for i, v in enumerate(t['ndcg10']):
        ax.text(lo + 0.002, i, f'{v:.4f}', va='center', fontsize=8, color='white', fontweight='bold')
    ax.set_xlabel('nDCG@10 (OOF, обучающие запросы); усы — 95% ДИ разности с бейзлайном')
    ax.set_title('Варианты на кросс-валидации по запросам')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'variants.png'), dpi=150)
    plt.close(fig)

    # 2. важность признаков
    if importance is not None:
        top = importance.head(25).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(top.index, top.values / top.values.sum(), color='#4c72b0')
        ax.set_xlabel('доля gain среди топ-25')
        ax.set_title('Важность признаков (итоговая LightGBM)')
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'feature_importance.png'), dpi=150)
        plt.close(fig)

    # 3. по длине запроса
    qn = frame.groupby('qkey', sort=True)['q_nterms'].first().reindex(ev.uq).values[ev.valid]
    bucket = np.clip(qn, 1, 5).astype(int)
    names = [n for n in (ref_name, ce_name, final_name) if n in per_q]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [per_q[n][bucket == b].mean() if (bucket == b).any() else np.nan for b in range(1, 6)]
        ax.bar(np.arange(1, 6) + (i - (len(names) - 1) / 2) * w, vals, w, label=n)
    cnt = [(bucket == b).sum() for b in range(1, 6)]
    ax.set_xticks(range(1, 6), [f'{b}{"+" if b == 5 else ""}\n(n={c})' for b, c in zip(range(1, 6), cnt)])
    ax.set_xlabel('значимых слов в запросе')
    ax.set_ylabel('nDCG@10')
    lo = min(np.nanmin([per_q[n][bucket == b].mean() for n in names for b in range(1, 6) if (bucket == b).any()]) - 0.05, 0.9)
    ax.set_ylim(max(lo, 0), None)
    ax.legend(fontsize=8)
    ax.set_title('Качество по длине запроса')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'by_query_length.png'), dpi=150)
    plt.close(fig)

    # 4. распределение выигрыша по запросам
    d = per_q[final_name] - per_q[ref_name]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(d, bins=60, color='#4c72b0')
    ax.axvline(0, color='k', lw=0.8)
    ax.set_title(f'Итог − бейзлайн по запросам: лучше {np.mean(d > 0):.0%}, хуже {np.mean(d < 0):.0%}, '
                 f'без изменений {np.mean(d == 0):.0%}')
    ax.set_xlabel('разность nDCG@10')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'per_query_gain.png'), dpi=150)
    plt.close(fig)


def fit_final(frame, design, fast, log):
    tr_mask = (frame['source'] != 't').values
    te_mask = ~tr_mask
    qk, y = frame['qkey'].values, frame['label'].values
    dom_df, (dom_table, dom_gmean) = ltr.domain_features(frame, tr_mask, te_mask)
    cfg = lgb_variants(design, fast)[-1][1]
    cols = design.columns(**cfg)
    tr = np.flatnonzero(tr_mask)
    X, order = design.matrix(tr, cols, dom_df)
    log(f'final models: {X.shape[0]} pairs x {X.shape[1]} features')
    m1 = ltr.fit_lgb(X, y[tr], qk[tr], THREADS, fast=fast)
    m2 = ltr.fit_lgb(X, y[tr], qk[tr], THREADS, fast=fast, objective='rank_xendcg', seed=SEED + 1)
    cb = ltr.fit_cat(X, y[tr], qk[tr], THREADS, fast=fast)
    imp = pd.Series(m1.feature_importance('gain'), index=order).sort_values(ascending=False)
    bundle = dict(columns=order, cfg=cfg, lgb=[m1.model_to_string(), m2.model_to_string()],
                  cat=ltr.cat_to_bytes(cb), dom_table=dom_table, dom_gmean=dom_gmean,
                  neural=cfg['neural'], n_train_pairs=int(tr_mask.sum()))
    te = np.flatnonzero(te_mask)
    sub = None
    if len(te):
        Xt, _ = design.matrix(te, cols, dom_df)
        s = ltr.ensemble([m1.predict(Xt), m2.predict(Xt)], cb.predict(Xt), qk[te])
        sub = pd.DataFrame({'ObjectId': frame['object_id'].values[te], 'Score': s}).sort_values('ObjectId')
    return bundle, imp, sub


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--work_dir', default='work')
    ap.add_argument('--model_dir', default='model')
    ap.add_argument('--report_dir', default='reports')
    ap.add_argument('--extra_train', nargs='*', default=[])
    ap.add_argument('--workers', type=int, default=THREADS)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--fast', action='store_true', help='CV с lr 0.06 и 500 деревьями (≈2.5 раза быстрее)')
    ap.add_argument('--fast_final', action='store_true', help='финальные модели тоже в быстром режиме')
    ap.add_argument('--no_neural', action='store_true')
    ap.add_argument('--no_cv', action='store_true')
    ap.add_argument('--no_cat', action='store_true', help='без CatBoost в CV')
    args = ap.parse_args()
    log = log_factory()
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.report_dir, exist_ok=True)

    if not os.path.exists(os.path.join(args.work_dir, 'features.parquet')):
        import features
        features.build(args.data_dir, args.work_dir, args.extra_train, workers=args.workers, log=log)
    frame = load_frame(args.work_dir, use_neural=not args.no_neural)
    design = Design(frame)
    log(f'{len(frame)} pairs, {len(design.text)} text features, neural: {design.neural or "нет"}')

    tr_rows = np.flatnonzero((frame['source'] != 't').values)
    labels = frame['label'].values.astype(float)
    ev = RowsEvaluator(tr_rows, frame['qkey'].values[tr_rows], labels[tr_rows])
    ref_name = 'BM25F (параметры ДЗ2) — бейзлайн'
    final_name = 'Ансамбль (итог)'
    single = {
        'Случайный порядок': np.random.RandomState(SEED).rand(len(frame)),
        'BM25 body (k1=1.2, b=0.75)': frame['bm25_body'].values,
        ref_name: frame['bm25f_hw2'].values,
        'Линейная формула ДЗ2': ltr.hw2_formula(frame, frame['source'].values != 't'),
    }
    if 'e5_cos' in design.neural:
        single['e5 косинус (без дообучения)'] = frame['e5_cos'].fillna(-1).values
    if 'ce' in design.neural:
        single['Кросс-энкодер (OOF)'] = frame['ce'].fillna(-1e9).values

    diag = diagnostics(frame, ev, tr_rows)
    log(f'diagnostics: {diag}')
    with open(os.path.join(args.report_dir, 'diagnostics.json'), 'w') as f:
        json.dump(diag, f, indent=1, ensure_ascii=False)

    table = None
    per_q = None
    if not args.no_cv:
        t = timer()
        oof, _ = run_cv(frame, design, args.folds, args.fast, log, with_cat=not args.no_cat)
        log(f'CV done in {timer() - t:.0f}s')
        order = list(single) + [n for n, _ in lgb_variants(design, args.fast)] + \
            ['LGB xendcg (всё)'] + (['CatBoost YetiRank (всё)'] if not args.no_cat else []) + [final_name]
        table, per_q = make_table(ev, single, oof, order, ref_name)
        table.to_csv(os.path.join(args.report_dir, 'results.csv'), index=False)
        pd.DataFrame({'qkey': ev.uq[ev.valid], **per_q}).to_parquet(
            os.path.join(args.report_dir, 'per_query.parquet'), index=False)
        with pd.option_context('display.width', 200, 'display.max_colwidth', 45):
            print(table[['variant', 'ndcg10', 'd_vs_baseline', 'ci95_baseline', 'd_vs_prev', 'ci95_prev']]
                  .to_string(index=False, float_format=lambda x: f'{x:.4f}'))

    bundle, imp, sub = fit_final(frame, design, args.fast_final, log)
    bundle['extra_train'] = [os.path.basename(os.path.normpath(d)) for d in args.extra_train]
    with open(os.path.join(args.model_dir, 'ltr.pkl'), 'wb') as f:
        pickle.dump(bundle, f)
    imp.to_csv(os.path.join(args.report_dir, 'feature_importance.csv'))
    if sub is not None:
        sub.to_csv(os.path.join(args.report_dir, 'submission_from_train.csv'), index=False)
    if table is not None:
        ce_name = 'Кросс-энкодер (OOF)' if 'Кросс-энкодер (OOF)' in per_q else 'Линейная формула ДЗ2'
        plots(table, per_q, frame, ev, ref_name, final_name, ce_name, imp, args.report_dir)
    log(f'saved model to {args.model_dir}/ltr.pkl, reports to {args.report_dir}/')


if __name__ == '__main__':
    main()
