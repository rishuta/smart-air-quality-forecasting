"""Run after weather.py with the station CSV as the first argument."""
import sys,json,copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

torch.set_num_threads(1)
root=Path(__file__).parent
raw=pd.read_csv(sys.argv[1],index_col=0,parse_dates=True)
assert raw.index.equals(pd.date_range('2025-01-01',periods=14592,freq='h'))
weather=pd.read_csv('/tmp/aq235.csv',index_col=0,parse_dates=True)
w=weather[['temperature','relativehumidity']].reindex(raw.index)
w=w.where(w.ge([-10,0]) & w.le([55,100]))
print(w.count())
d=raw.iloc[:,:2].join(w)
fit=d.loc[:'2025-10']
z=((d-fit.mean())/fit.std()).clip(-6,6)
z=pd.concat([z.ffill(limit=6).fillna(0),z.isna().astype(float)],axis=1)
X=torch.tensor(z.values,dtype=torch.float32).unfold(0,48,1)[:-24]
t=d.index[48:-23]
out={}
class Net(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.patch=name=='PatchTST'
        if self.patch:
            self.embed=nn.Linear(8,16)
            self.pos=nn.Parameter(torch.randn(6,16)*.02)
            self.net=nn.TransformerEncoderLayer(16,4,32,batch_first=True)
        else:
            self.net=getattr(nn,name)(8,24,batch_first=True)
        self.head=nn.Sequential(nn.Linear((128 if self.patch else 24)+8,24),nn.ReLU(),nn.Linear(24,1))
    def forward(self,x,f):
        if self.patch:
            h=self.net(self.embed(x.reshape(-1,6,8))+self.pos).mean(1).reshape(len(x),128)
        else:
            h=self.net(x.transpose(1,2))[0][:,-1]
        return self.head(torch.cat([h,f],1)).flatten()

for j,p in enumerate(['PM2.5','PM10']):
    a=d.iloc[:,j]
    target=a.rolling(24,min_periods=18).mean().shift(-23).loc[t]
    prev=a.rolling(24,min_periods=18).mean().shift().loc[t]
    valid=target.notna() & prev.notna()
    def ids(mask):return np.flatnonzero(valid & mask)
    tr=ids((t+pd.Timedelta(hours=23)<'2025-11-01') & (t.hour%3==0))
    va=ids((t>='2025-11-01')&(t<'2026-01-01')&(t.hour==0))
    te=ids((t>='2026-01-01')&(t.hour==0))
    scale=fit.std().iloc[j]
    y=torch.tensor(((target-prev)/scale).values,dtype=torch.float32)
    u=X[:,j]
    f=torch.stack([u[:,-1],u[:,-25],u[:,-3:].mean(1),u[:,-6:].mean(1),u[:,-12:].mean(1),u[:,-24:].mean(1),u[:,:24].mean(1),u[:,-24:].std(1)],1)
    features=torch.cat([f,X.reshape(len(t),8,8,6).mean(3).flatten(1)],1).numpy()
    records=pd.DataFrame({'actual':target.iloc[te],'Persistence':prev.iloc[te]})
    for name in ['Random Forest','XGBoost','LSTM','GRU','PatchTST']:
        print(name)
        best=np.inf
        def consider(v,q):
            global best,chosen
            error=np.mean((v-y[va].numpy())**2)
            if error<best:best,chosen=error,q
        if name in ['Random Forest','XGBoost']:
            for depth in (3,6):
                m=RandomForestRegressor(n_estimators=100,max_depth=depth,min_samples_leaf=6,n_jobs=1,random_state=42) if name=='Random Forest' else XGBRegressor(max_depth=depth,n_estimators=100,learning_rate=.035,n_jobs=1,random_state=42)
                m.fit(features[tr],y[tr].numpy())
                consider(m.predict(features[va]),m)
            delta=chosen.predict(features[te])
        else:
            torch.manual_seed(42)
            m=Net(name)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            for epoch in range(15):
                m.train()
                for i in torch.tensor(tr)[torch.randperm(len(tr))].split(128):
                    loss=(m(X[i],f[i])-y[i]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                m.eval()
                with torch.no_grad():consider(m(X[va],f[va]).numpy(),copy.deepcopy(m))
            with torch.no_grad():delta=chosen(X[te],f[te]).numpy()
        records[name]=np.maximum(0,prev.iloc[te]+scale*delta)
    print(p,len(records),((records.sub(records.actual,axis=0)**2).mean()**.5))
    records.index=records.index.strftime('%Y-%m-%d')
    out[p]=records.reset_index(names='date').to_dict('records')
(root/'daily.js').write_text('const daily='+json.dumps(out,allow_nan=False)+';')
