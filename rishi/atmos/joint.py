"""Run from Atmos-validation. The teacher shares its encoder across ten channels."""
from transfer import cities, old, Transfer
import pandas as pd, numpy as np, torch, copy, json
from pathlib import Path
from torch import nn
from torch.nn.functional import smooth_l1_loss as huber
import matplotlib.pyplot as plt

cols='pm25 pm10 no no2 nox nh3 so2 co o3 benzene toluene'.split()
idx=pd.date_range('2025-01-01','2026-08-31 23:00',freq='h')
root=Path('joint')
root.mkdir(exist_ok=True)
class Model(nn.Module):
    def __init__(self,student):
        super().__init__()
        w=16 if student else 24
        self.emb=nn.Linear(8,w)
        self.pos=nn.Parameter(torch.randn(6,w)*.02)
        self.enc=nn.Sequential(*[nn.TransformerEncoderLayer(w,4,2*w,.2,batch_first=True,activation='gelu') for _ in range(1 if student else 2)])
        self.proj=nn.Sequential(nn.Linear(w*6+12,40),nn.GELU(),nn.Dropout(.2))
        self.out=nn.Linear(40,48)
        self.aux=nn.Linear(40,480) if student else None
    def forward(self,x,h,k):
        z=self.enc(self.emb(x.reshape(-1,6,8))+self.pos)
        f=torch.cat([h.sin()[:,None],h.cos()[:,None],torch.eye(10)[k]],1)
        hidden=self.proj(torch.cat([z.flatten(1),f],1))
        return self.out(hidden),self.aux(hidden) if self.aux else None

def normalize(x):
    c=x.nanmean(-1,keepdim=True)
    s=(x-c).square().nanmean(-1,keepdim=True).sqrt().clamp(min=.01)
    return ((x-c)/s).nan_to_num(),c,s

def read(city):
    d=pd.read_csv(str(cities[city])+'.csv',index_col=0,parse_dates=True).reindex(idx)
    if city=='Delhi':
        a=pd.read_csv(next(Path('../data').glob('*.csv')),index_col=0,parse_dates=True)
        a.columns=cols
        for k in cols:
            if k not in ['pm25','pm10','o3']:d[k]=a[k]
    else:
        d=d[['pm25','o3']+(['pm10'] if 'pm10' in d else [])]
    return d.reindex(columns=cols).where(lambda a:a>=0)

def samples(city,split):
    d=read(city)
    t=idx[48:-23]
    mask={'fit':(t+pd.Timedelta(hours=47)<'2025-11-01')&(t.hour%3==0),
          'val':(t>='2025-11-01')&(t+pd.Timedelta(hours=47)<'2026-01-01')&(t.hour==0),
          'test':(t>='2026-01-03')&(t.hour==0)}[split]
    z=torch.tensor(np.pad(d.values,((0,24),(0,0)),constant_values=np.nan),dtype=torch.float32).unfold(0,96,1)[mask]
    return z[:,:,:48],z[:,:,48:],torch.tensor(t[mask].hour.values,dtype=torch.float32)*np.pi/12

def prepare(b,student,teacher=None):
    x,y,h=b
    start,end=(0,1) if student else (1,11)
    ok=(x.isfinite().sum(-1)>=36)&x[:,:,-1].isfinite()
    ids,j=torch.where((ok & (y[:,:,:24].isfinite().sum(-1)>=18))[:,start:end])
    k=j+start
    a,c,s=normalize(x[ids,k])
    target=(y[ids,k]-c)/s
    soft=torch.empty(len(ids),0)
    if teacher:
        soft=torch.full((len(ids),10,48),float('nan'))
        rows,ch=torch.where(ok[ids,1:])
        with torch.no_grad():
            for l in torch.arange(len(rows)).split(512):
                r,q=rows[l],ch[l]
                soft[r,q]=teacher(normalize(x[ids[r],q+1])[0],h[ids[r]],q)[0]
        soft=soft.flatten(1)
    return a,h[ids],j,target,soft

def objective(m,b,weight=0):
    x,h,k,y,soft=b
    p,q=m(x,h,k)
    valid=y.isfinite()
    loss=huber(p[valid],y[valid])
    if weight and soft.isfinite().any():
        v=soft.isfinite()
        loss=loss+weight*huber(q[v],soft[v])
    return loss

def train(name,tr,va,weight=0):
    torch.manual_seed(42)
    m=Model(name!='teacher')
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.02)
    best=1e10
    def score(b):
        return np.average([objective(m,[v[i] for v in b]).item() for i in torch.arange(len(b[0])).split(512)],weights=[len(i) for i in torch.arange(len(b[0])).split(512)])
    for epoch in range(25):
        m.train()
        for i in torch.randperm(len(tr[0])).split(256):
            opt.zero_grad()
            loss=objective(m,[v[i] for v in tr],weight)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
        m.eval()
        with torch.no_grad():a,b=score(tr),score(va)
        curves.append([name,epoch+1,a,b])
        if b<best:best,state,chosen=b,copy.deepcopy(m.state_dict()),epoch+1
        if epoch+1-chosen>=6:break
    print(name,chosen,best,flush=True)
    torch.save(state,root/(name+'.pt'))
    m.load_state_dict(state)
    return m.eval()

if __name__=='__main__':
    curves=[]
    tr,va=[tuple(torch.cat(q) for q in zip(*(samples(city,split) for city in list(cities)[:3]))) for split in ['fit','val']]
    teacher=train('teacher',prepare(tr,False),prepare(va,False))
    a,b=prepare(tr,True,teacher),prepare(va,True)
    student=train('student',a,b,.15)
    control=train('control',a,b)
    pd.DataFrame(curves,columns=['model','epoch','train','validation']).to_csv(root/'curves.csv',index=False)
    import evaluate_joint
    evaluate_joint.run()
