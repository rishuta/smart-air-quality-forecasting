import torch, numpy as np, pandas as pd, json, copy, pathlib
from torch import nn
import matplotlib.pyplot as plt
torch.set_num_threads(3)
torch.manual_seed(42)
cities={'Delhi':235,'Chennai':3409319,'Mumbai':3409328,'Bengaluru':5548,'Pune':3409331,'Hyderabad':5647}
keys=['pm25','pm10','o3']
def windows(city,k):
    d=pd.read_csv(str(cities[city])+'.csv',index_col=0,parse_dates=True)
    if k not in d:return
    a=d[k].reindex(pd.date_range('2025-01-01','2026-08-31 23:00',freq='h'))
    a=a.where(a>=0)
    dates=a.index[48:-23]
    z=torch.tensor(a.values,dtype=torch.float32).unfold(0,72,1)
    x,y=z[:,:48],z[:,48:]
    good=((x.isfinite().sum(1)>=36)&x[:,-1].isfinite()&(y.isfinite().sum(1)>=18)).numpy()
    for split,mask in [('fit',(dates+pd.Timedelta(hours=23)<'2025-11-01')&(dates.hour%3==0)),('validation',(dates>='2025-11-01')&(dates<'2026-01-01')),('test',dates>='2026-01-03')]:
        if split!='test' and city not in list(cities)[:3]:continue
        ix=good&mask
        if split!='fit':ix &= dates.hour==0
        if not ix.any():continue
        X=x[ix];Y=y[ix]
        center=X.nanmean(1,keepdim=True)
        scale=(X-center).square().nanmean(1,keepdim=True).sqrt().clamp(min=1)
        f=torch.tensor(np.stack([np.sin(dates.hour[ix]*np.pi/12),np.cos(dates.hour[ix]*np.pi/12),*[np.full(ix.sum(),int(k==v)) for v in keys]],1),dtype=torch.float32)
        yield split,(X,Y,center,scale,f)
class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(8,16)
        self.pos=nn.Parameter(torch.randn(6,16)*.02)
        self.enc=nn.TransformerEncoderLayer(16,4,32,dropout=.2,batch_first=True)
        self.head=nn.Sequential(nn.Linear(101,32),nn.GELU(),nn.Dropout(.2),nn.Linear(32,24))
    def forward(self,x,f):
        h=self.enc(self.embed(x.reshape(-1,6,8))+self.pos)
        return self.head(torch.cat([h.flatten(1),f],1))
def batch(data):
    return tuple(torch.cat(t) for t in zip(*data))
def loss(m,b):
    x,y,c,s,f=b
    pred=m(((x-c)/s).nan_to_num(),f)
    return nn.functional.smooth_l1_loss(pred[y.isfinite()],((y-c)/s)[y.isfinite()])
def old(k,x):
    w=json.loads(pathlib.Path('website/public/weights.js' if k=='pm25' else 'website/public/direct.js').read_text().split('=',1)[1].strip().rstrip(';'))
    if k!='pm25':w=w[k]
    m=nn.Module()
    m.embed=nn.Linear(8,16)
    m.position=nn.Parameter(torch.zeros(6,16))
    m.blocks=nn.Sequential(nn.TransformerEncoderLayer(16,4,32,batch_first=True,activation='gelu'))
    m.head=nn.Linear(96,len(w['head.bias']))
    m.load_state_dict({n:torch.tensor(w[n]) for n in m.state_dict()})
    m.eval()
    z=(x-w['mean'])/w['std']
    if k=='pm25':
        z[:,0]=z[:,0].nan_to_num()
        for i in range(1,48):z[:,i]=torch.where(z[:,i].isfinite(),z[:,i],z[:,i-1])
    else:z=z.nan_to_num().clamp(-6,6)
    p=m.head(m.blocks(m.embed(z.reshape(-1,6,8))+m.position).flatten(1))[:,:24]
    if k=='pm25':
        p[:,0]+=z[:,-1]
        return (p*w['std']+w['mean']).relu()
    return (p*w['scales'][0]+w['means'][0]).relu()
if __name__=='__main__':
    data={(city,k,split):b for city in cities for k in keys for split,b in windows(city,k)}
    print({k:len(b[0]) for k,b in data.items()})
    def group(split):return batch([b for key,b in data.items() if key[-1]==split])
    tr,va=group('fit'),group('validation')
    m=Transfer()
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.02)
    curve=[];best=float('inf')
    for epoch in range(30):
        m.train()
        for ix in torch.randperm(len(tr[0])).split(256):
            l=loss(m,[v[ix] for v in tr])
            opt.zero_grad();l.backward();opt.step()
        m.eval()
        with torch.no_grad():
            a,b=float(loss(m,tr)),float(loss(m,va))
            curve.append([epoch+1,a,b])
            if b<best:
                best,chosen,state=b,epoch+1,copy.deepcopy(m.state_dict())
    m.load_state_dict(state)
    torch.save(state,'transfer.pt')
    print('selected',chosen,curve[chosen-1],curve[-1])
    pd.DataFrame(curve,columns=['Epoch','Training','Validation']).to_csv('learning.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(*np.array(curve)[:,[0,1]].T,label='Training')
    ax.plot(*np.array(curve)[:,[0,2]].T,label='Validation')
    ax.axvline(chosen,ls='--',color='grey',label=f'Selected epoch {chosen}')
    ax.set(xlabel='Epoch',ylabel='Normalized smooth L1 loss',title='Multi-city PatchTST • 24-hour forecast')
    ax.legend();fig.tight_layout();fig.savefig('learning.png',dpi=150)
    rows=[]
    with torch.no_grad():
        for (city,k,split),b in data.items():
            x,y,c,s,f=b
            p=(m(((x-c)/s).nan_to_num(),f)*s+c).relu()
            def rmse(v):return round(float((v-y).square().nanmean().sqrt()),3)
            rows.append([city,k,split,len(x),int(y.isfinite().sum()),round(float(loss(m,b)),4),rmse(p),rmse(x[:,-1:]),rmse(old(k,x)) if split=='test' else None])
    table=pd.DataFrame(rows,columns=['City','Pollutant','Split','Windows','Hours','Loss','New','Persistence','Original'])
    table.to_csv('comparison.csv',index=False)
    print(table[table.Split=='test'].to_string(index=False))
