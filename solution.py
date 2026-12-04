#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Финальный проект: поисковый конвейер на VK MARCO. Воспроизводит сабмишн по готовым весам.

    python solution.py --model_dir=model --submission_file=submission.csv PATH-TO-DATA

model/ — веса (см. README): ltr.pkl (LightGBM×2 + CatBoost, таблица доменов),
         ce_fold0/, ce_fold1/ — дообученные кросс-энкодеры.
Шаги:
  1. один проход по vkmarco-docs.tsv: текстовые признаки (тот же код и те же пары, что при обучении);
  2. нейросетевые скоры тестовых пар: e5 косинус и кросс-энкодер (среднее двух фолдов), GPU;
  3. признаки + LightGBM/CatBoost -> ансамбль -> submission.csv.
"""

import argparse
import json
import os
import pickle
import sys
from argparse import Namespace
from timeit import default_timer as timer

import lightgbm as lgb
import numpy as np
import pandas as pd

import features
import ltr
from train import Design, load_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model_dir', default='model')
    ap.add_argument('--submission_file', required=True)
    ap.add_argument('--work_dir', default='work_solution', help='куда класть промежуточные файлы')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--extra_train', nargs='*', default=[],
                    help='те же дополнительные папки, что при обучении (если использовались)')
    ap.add_argument('--e5_model', default=None, help='по умолчанию — из model/e5_config.json')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('data_dir')
    args = ap.parse_args()
    t0 = timer()

    def log(m):
        print(f'[{timer() - t0:7.1f}s] {m}', flush=True)

    with open(os.path.join(args.model_dir, 'ltr.pkl'), 'rb') as f:
        bundle = pickle.load(f)
    if len(bundle.get('extra_train', [])) != len(args.extra_train):
        print(f'WARNING: модель обучалась с extra_train={bundle.get("extra_train")}, '
              f'а передано {args.extra_train}', file=sys.stderr)

    # 1. признаки: те же пары (train + test), что и при обучении, чтобы статистики совпали бит в бит
    if not os.path.exists(os.path.join(args.work_dir, 'features.parquet')):
        features.build(args.data_dir, args.work_dir, args.extra_train, workers=args.workers, log=log)
    else:
        log(f'features: используем кэш {args.work_dir}/features.parquet')

    # 2. нейросетевые скоры только для тестовых пар
    neural = bundle['neural']
    if neural:
        import neural as nn_mod
        texts = pd.read_parquet(os.path.join(args.work_dir, 'texts.parquet'))
        src = pd.read_parquet(os.path.join(args.work_dir, 'features.parquet'), columns=['source'])['source'].values
        texts[src[texts['pair_idx'].values] == 't'].to_parquet(
            os.path.join(args.work_dir, 'texts_test.parquet'), index=False)
        common = dict(work_dir=args.work_dir, tag='_test', model_dir=args.model_dir, max_len=256,
                      batch_size=args.batch_size, infer_batch_size=args.batch_size, seed=42)
        parts = []
        if 'e5_cos' in neural:
            out = os.path.join(args.work_dir, 'neural_e5_test.parquet')
            if not os.path.exists(out):
                with open(os.path.join(args.model_dir, 'e5_config.json')) as f:
                    e5cfg = json.load(f)
                common_e5 = dict(common, max_len=e5cfg['max_len'])
                nn_mod.cmd_bienc(Namespace(**common_e5, model=args.e5_model or e5cfg['model']))
            parts.append(pd.read_parquet(out))
        if 'ce' in neural:
            out = os.path.join(args.work_dir, 'neural_ce_test_test.parquet')
            if not os.path.exists(out):
                nn_mod.cmd_ce_predict(Namespace(**common))
            parts.append(pd.read_parquet(out))
        res = parts[0]
        for p in parts[1:]:
            res = res.merge(p, on='pair_idx', how='outer')
        res.to_parquet(os.path.join(args.work_dir, 'neural.parquet'), index=False)
        log(f'neural scores for {len(res)} test pairs')

    # 3. LTR
    frame = load_frame(args.work_dir, use_neural=bool(neural))
    te = np.flatnonzero((frame['source'] == 't').values)
    design = Design(frame)
    dom = ltr.apply_domain(frame['domain'].values, bundle['dom_table'], bundle['dom_gmean'])
    X, order = design.matrix(te, bundle['columns'], dom)
    assert order == bundle['columns'], 'набор признаков не совпадает с обучением'
    qk = frame['qkey'].values[te]
    lgb_scores = [lgb.Booster(model_str=s).predict(X) for s in bundle['lgb']]
    cat = ltr.cat_from_bytes(bundle['cat']).predict(X)
    score = ltr.ensemble(lgb_scores, cat, qk)
    sub = pd.DataFrame({'ObjectId': frame['object_id'].values[te], 'Score': score}).sort_values('ObjectId')
    sub.to_csv(args.submission_file, index=False, float_format='%.6f')
    log(f'submission: {len(sub)} rows -> {args.submission_file}')
    print(f'finished, elapsed = {timer() - t0:.3f}')


if __name__ == '__main__':
    main()
