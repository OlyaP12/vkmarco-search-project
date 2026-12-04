#!/usr/bin/env bash
# Проверка всего конвейера за ~2 минуты на синтетических данных (CPU, без нейросети).
set -e
cd "$(dirname "$0")/.."
python tests/make_synth.py /tmp/synth 300 60 5000
python train.py --data_dir /tmp/synth --work_dir /tmp/work --model_dir /tmp/model --report_dir /tmp/reports --folds 3 --fast --fast_final --no_neural
python solution.py --model_dir /tmp/model --submission_file /tmp/sub.csv --work_dir /tmp/work_sol /tmp/synth
python -c "import pandas as pd, numpy as np; a=pd.read_csv('/tmp/sub.csv'); b=pd.read_csv('/tmp/reports/submission_from_train.csv'); assert np.abs(a.Score.values-b.Score.values).max() < 1e-4; print('OK', len(a))"
