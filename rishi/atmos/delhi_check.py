from evaluate_joint import *
from sklearn.linear_model import Ridge
import joblib
d=pd.concat([pd.read_csv(f,index_col=0,parse_dates=True) for f in ['235.csv','fresh.csv']]).sort_index()
d=d[~d.index.duplicated()].reindex(pd.date_range('2025-01-01','2026-11-30 23:00',freq='h'))
out=[]
for j,key in enumerate(['pm25','pm10']):
 a=d[key].where(d[key]>=0).values
 z=torch.tensor(a,dtype=torch.float32).unfold(0,72,24)
 use=(z[:,:48].isfinite().sum(1)>=36)&z[:,47].isfinite()&(z[:,48:].isfinite().sum(1)>=18)
 dates=d.index[48::24][use.numpy()]
 x,y=z[use,:48],z[use,48:].numpy()
 u,c,s=normalize(x)
 with torch.no_grad():p=(load('teacher' if j else 'student')(u,torch.zeros(len(x)),torch.zeros(len(x),dtype=torch.long))[0][:,:24]*s+c).relu().numpy()
 hist=(u*s+c).numpy()
 f=np.stack([p,hist[:,24:],hist[:,:24]]+[np.broadcast_to(hist[:,-n:].mean(1,keepdims=True),p.shape) for n in [1,3,6,12,24,48]],axis=2)
 tr=dates<'2026'
 va=(dates>='2026-01-03')&(dates<'2026-09')
 fresh=dates>='2026-09'
 def rm(e):return np.sqrt(np.nanmean(e**2))
 def fit(mask):
  models=[]
  for h in range(24):
   i=mask&np.isfinite(y[:,h])
   models.append(Ridge(alpha=100*float(np.nanvar(y[mask]))).fit(f[i,h],y[i,h]-p[i,h]))
  return models
 def correct(models):
  return np.stack([m.predict(f[:,h]) for h,m in enumerate(models)],1)
 delta=correct(fit(tr))
 weight=min([0,.25,.5,.75,1],key=lambda w:rm((p+w*delta-y)[va]))
 print(key,weight)
 models=fit(tr|va)
 joblib.dump((weight,models),'joint/'+key+'_calibration.joblib')
 q=np.maximum(0,p+weight*delta)
 q[fresh]=np.maximum(0,p+weight*correct(models))[fresh]
 for name,i in [('Jan-Aug',va),('Sep-Nov',fresh)]:
  e=(p-y)[i]
  print(name,i.sum(),rm(e),rm((q-y)[i]),rm((hist[:,47:]-y)[i]),'MAE',np.nanmean(abs(e)),np.nanmean(abs((q-y)[i])))
  for h in range(0,24,6):print(h,round(rm(e[:,h:h+6]),2))
  ranked=np.sort(np.nansum(e**2,axis=1))
  print('top 10%',ranked[-round(len(ranked)*.1):].sum()/ranked.sum())
  out.append(pd.DataFrame(dict(date=np.repeat(dates[i],24),hour=np.tile(np.arange(24),i.sum()),pollutant=key,actual=y[i].flatten(),joint=p[i].flatten(),adjusted=q[i].flatten())))
pd.concat(out).to_csv('joint/delhi_replay.csv',index=False)
