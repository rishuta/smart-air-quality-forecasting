import sys
import json
import numpy as np
import pandas as pd
from predict import forecast, ROOT

d = pd.read_csv(sys.argv[1], index_col='Timestamp', parse_dates=True)
f = pd.read_csv(ROOT/'forecasts.csv', index_col=0, parse_dates=True)
assert f.index.equals(d.loc['2026':].index)
scores = json.loads((ROOT/'metrics.json').read_text())
for name in ['student','control','persistence'] + ['teacher_'+c for c in d.columns[1:]]:
    col = name.removeprefix('teacher_') if name.startswith('teacher_') else d.columns[0]
    err = f[name]-d.loc[f.index,col]
    assert err.count() == scores[name]['n']
    np.testing.assert_allclose([err.abs().mean(), (err**2).mean()**.5, err.mean()],
                               [scores[name][k] for k in ('MAE','RMSE','bias')])
for stamp in f.index[[0, 2900, -1]]:
    history = d[d.index < stamp]
    for name in ['student','control','teacher']:
        pred = forecast(history if name == 'teacher' else history.iloc[:, :1], name)
        keys = ['teacher_'+c for c in pred.index] if name == 'teacher' else [name]
        np.testing.assert_allclose(pred, f.loc[stamp, keys], atol=.001)
print('Scores and historical replay passed')
