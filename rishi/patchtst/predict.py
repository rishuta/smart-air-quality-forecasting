import sys
import pandas as pd
import torch
from model import ROOT, PatchTST


@torch.no_grad()
def forecast(d, name):
    ck = torch.load(ROOT / (name+'.pt'), weights_only=True)
    teacher = name == 'teacher'
    cols = ck['columns'] if teacher else ck['columns'][:1]
    if len(d) < 48 or not d.index.equals(pd.date_range(d.index.min(), d.index.max(), freq='h')):
        raise ValueError('Provide at least 48 consecutive hourly rows in time order')
    model = PatchTST(teacher)
    model.load_state_dict(ck['state'])
    model.eval()
    mean = pd.Series(ck['mean'], index=ck['columns'])[cols]
    std = pd.Series(ck['std'], index=ck['columns'])[cols]
    z = ((d[cols].ffill()-mean)/std).fillna(0)
    x = torch.tensor(z.tail(48).values.T, dtype=torch.float32)[None]
    keys = cols[1:] if teacher else cols
    return model(x)[0, :len(keys)].numpy()*std[keys]+mean[keys]


if __name__ == '__main__':
    d = pd.read_csv(sys.argv[1], index_col='Timestamp', parse_dates=True)
    print(d.index[-1]+pd.Timedelta(hours=1))
    print(forecast(d, 'student'))
    if '--all' in sys.argv:
        print(forecast(d, 'teacher'))
