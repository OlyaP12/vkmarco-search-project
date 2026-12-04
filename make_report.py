# -*- coding: utf-8 -*-
"""Собирает REPORT.md из результатов train.py: таблица вариантов, вклад шагов, диагностика, графики.

    python make_report.py --report_dir reports --out REPORT.md [--public_lb 0.6xx]
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

BASELINE = 'BM25F (параметры ДЗ2) — бейзлайн'
FINAL = 'Ансамбль (итог)'


def verdict(d, ci):
    if np.isnan(d):
        return ''
    if d - ci > 0:
        return 'значимо лучше'
    if d + ci < 0:
        return 'значимо хуже'
    return 'в пределах шума'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report_dir', default='reports')
    ap.add_argument('--out', default='REPORT.md')
    ap.add_argument('--public_lb', type=float, default=None)
    ap.add_argument('--folds', type=int, default=5)
    args = ap.parse_args()
    t = pd.read_csv(os.path.join(args.report_dir, 'results.csv'))
    pq = pd.read_parquet(os.path.join(args.report_dir, 'per_query.parquet'))
    diag = json.load(open(os.path.join(args.report_dir, 'diagnostics.json')))
    imp = pd.read_csv(os.path.join(args.report_dir, 'feature_importance.csv'), index_col=0).iloc[:, 0]
    rd = os.path.relpath(args.report_dir, os.path.dirname(os.path.abspath(args.out)) or '.')

    L = []
    L.append('# Отчёт: поисковый конвейер на VK MARCO\n')
    L.append(f'Валидация: {args.folds}-fold кросс-валидация по обучающим запросам (запрос целиком в одном фолде), '
             f'{len(pq)} запросов с хотя бы одной ненулевой оценкой. Для каждого варианта считаются OOF-скоры '
             'всех обучающих пар, nDCG@10 по запросам (gain = 2^rel − 1, как на Kaggle) и попарная разность '
             'с бейзлайном на тех же запросах с 95% доверительным интервалом (±1.96·se).\n')
    L.append('## Таблица вариантов\n')
    L.append('| вариант | nDCG@10 | Δ к бейзлайну (95% ДИ) | Δ к предыдущему шагу (95% ДИ) | вывод о шаге |')
    L.append('|---|---|---|---|---|')
    for _, r in t.iterrows():
        prev = '' if pd.isna(r.get('d_vs_prev')) else f'{r.d_vs_prev:+.4f} ± {r.ci95_prev:.4f}'
        if r.variant == BASELINE:
            v = 'бейзлайн'
        elif prev:
            v = verdict(r.d_vs_prev, r.ci95_prev)
        else:
            v = verdict(r.d_vs_baseline, r.ci95_baseline) + ' (к бейзлайну)'
        name = f'**{r.variant}**' if r.variant == FINAL else r.variant
        L.append(f'| {name} | {r.ndcg10:.4f} | {r.d_vs_baseline:+.4f} ± {r.ci95_baseline:.4f} | {prev} | {v} |')
    if args.public_lb:
        L.append(f'\nПубличный лидерборд Kaggle: **{args.public_lb:.5f}** (бейзлайн организаторов 0.592).')
    L.append('\n«Δ к предыдущему шагу» для LGB-строк — к предыдущей LGB-строке (каждая добавляет один блок '
             'признаков), для xendcg/CatBoost/ансамбля — к последней LGB-строке.\n')
    L.append(f'![варианты]({rd}/variants.png)\n')

    f, b = pq[FINAL].values, pq[BASELINE].values
    L.append('## Где выигрываем\n')
    L.append(f'Итог лучше бейзлайна на {np.mean(f > b):.0%} запросов, хуже на {np.mean(f < b):.0%}, '
             f'совпадает на {np.mean(f == b):.0%}.\n')
    L.append(f'![выигрыш по запросам]({rd}/per_query_gain.png)\n')
    L.append(f'![по длине запроса]({rd}/by_query_length.png)\n')

    L.append('## Важность признаков (gain, итоговая LightGBM, топ-15)\n')
    share = imp / imp.sum()
    L.append('| признак | доля gain |')
    L.append('|---|---|')
    for k, v in share.head(15).items():
        L.append(f'| `{k}` | {v:.3f} |')
    L.append(f'\n![важность]({rd}/feature_importance.png)\n')

    L.append('## Диагностика утечки через DocumentId\n')
    L.append('Номера документов у многих запросов идут подряд, поэтому проверено, не кодирует ли номер '
             'порядок выдачи или оценку. Признак в модель **не входит**.\n')
    L.append(f'- nDCG@10 при сортировке по номеру: по возрастанию {diag["ndcg_docnum_asc"]:.4f}, '
             f'по убыванию {diag["ndcg_docnum_desc"]:.4f} (случайный порядок — см. таблицу);')
    L.append(f'- средняя по запросам корреляция Спирмена «ранг номера — оценка»: '
             f'{diag["mean_spearman_rank_label"]:+.4f}.\n')
    with open(args.out, 'w', encoding='utf-8') as fo:
        fo.write('\n'.join(L) + '\n')
    print(f'written {args.out}')


if __name__ == '__main__':
    main()
