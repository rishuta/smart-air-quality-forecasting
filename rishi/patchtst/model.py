"""One-hour pollutant forecasts with cross-target distillation."""
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss as huber

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(4)


class PatchTST(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        width = 24 if teacher else 16
        self.teacher = teacher
        self.embed = nn.Linear(8, width)
        self.position = nn.Parameter(torch.randn(6, width) * .02)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(width, 4, width * 2, batch_first=True,
                                       activation='gelu', dropout=.1)
            for _ in range(2 if teacher else 1)])
        self.head = nn.Linear(6 * width, 1 if teacher else 11)

    def forward(self, x):
        # Shared temporal encoder per channel. Student sees only PM2.5.
        z = x if self.teacher else x[:, :1]
        h = self.blocks(self.embed(z.reshape(-1, 6, 8)) + self.position)
        delta = self.head(h.flatten(1)).reshape(len(x), -1)
        if self.teacher:
            return z[:, 1:, -1] + delta[:, 1:]
        return torch.cat([z[:, :, -1] + delta[:, :1], delta[:, 1:]], 1)


def read(path):
    d = pd.read_csv(path, index_col='Timestamp', parse_dates=True).sort_index()
    if d.index.has_duplicates or not d.index.equals(pd.date_range(d.index.min(), d.index.max(), freq='h')):
        raise ValueError('Expected unique consecutive hours')
    if len(d) < 48 or d.shape[1] != 11 or not d.columns[0].startswith('PM2.5 '):
        raise ValueError('Expected at least 48 rows in the original station schema')
    return d


def train(path):
    manifest = json.loads((ROOT.parents[1] / 'data/manifest.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['sha256']
    d = read(path)
    fit = d.loc[:'2025-10-31']
    stats = dict(mean=fit.mean().tolist(), std=fit.std().tolist(), columns=list(d))
    z = (d - fit.mean()) / fit.std()
    x = torch.tensor(z.ffill().fillna(0).values, dtype=torch.float32).unfold(0, 48, 1)[:-1]
    y = torch.tensor(z.values[48:], dtype=torch.float32)
    dates = d.index[48:]
    tr, va, te = [torch.tensor(np.flatnonzero(m)) for m in
                  (dates < '2025-11-01', (dates >= '2025-11-01') & (dates < '2026-01-01'), dates >= '2026-01-01')]
    report = {}
    out = d.iloc[te.numpy()+48].copy()
    out.columns = ['actual_' + c for c in d]
    scale, mean = np.array(stats['std']), np.array(stats['mean'])

    def score(name, pred, j):
        actual = d.iloc[te.numpy()+48, j].values
        mask = np.isfinite(actual)
        err = pred[mask] - actual[mask]
        report[name] = dict(n=len(err), MAE=abs(err).mean(), RMSE=np.sqrt((err**2).mean()),
                            bias=err.mean(), R2=1-(err**2).mean()/actual[mask].var())
        out[name] = pred

    score('persistence', x[te, 0, -1].numpy()*scale[0]+mean[0], 0)
    for name in ['teacher', 'control', 'student']:
        teacher = name == 'teacher'
        torch.manual_seed(42)
        model = PatchTST(teacher)
        opt = torch.optim.AdamW(model.parameters(), lr=.002)
        best = float('inf')
        start = time.perf_counter()
        target = y[:, 1:] if teacher else y[:, :1]
        ids = tr[target[tr].isfinite().any(1)]
        for epoch in range(15):
            model.train()
            for i in ids[torch.randperm(len(ids))].split(256):
                p = model(x[i])
                mask = target[i].isfinite()
                loss = huber(p[:, :target.size(1)][mask], target[i][mask])
                if name == 'student':
                    loss = loss + .15 * huber(p[:, 1:], soft[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                v = model(x[va])[:, :target.size(1)]
                rmse = (v-target[va]).square().nanmean().sqrt().item()
            if rmse < best:
                best, state, chosen = rmse, copy.deepcopy(model.state_dict()), epoch
            elif epoch - chosen >= 3:
                break
        model.load_state_dict(state)
        report[name+'_fit'] = dict(seconds=time.perf_counter()-start, epoch=chosen+1,
                                    parameters=sum(p.numel() for p in model.parameters()), validation_standardized_rmse=best)
        torch.save(dict(state=state, **stats), ROOT / (name+'.pt'))
        with torch.no_grad():
            if teacher:
                soft = torch.cat([model(x[i]) for i in tr.split(256)])
            start = time.perf_counter()
            pred = torch.cat([model(x[i]) for i in te.split(256)]).numpy()
            report[name+'_fit']['test_batch_seconds'] = time.perf_counter()-start
        for j in range(1,11) if teacher else [0]:
            score('teacher_'+d.columns[j] if teacher else name,
                  pred[:, j-1 if teacher else 0]*scale[j]+mean[j], j)
        print(name, report[name+'_fit'], report.get(name))
    out.to_csv(ROOT/'forecasts.csv')
    (ROOT/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    train(Path(sys.argv[1]))
