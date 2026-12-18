from evaluate_joint import *
from sklearn.metrics import classification_report
import subprocess
d=pd.read_csv('235.csv',index_col=0,parse_dates=True).loc[:'2026-08-31',['pm25','pm10','temperature','relativehumidity','wind_speed']]
d=d.where(d>=0).dropna()
print(len(d),d.corr().round(3).pm25)
d.corr().to_csv('weather_relationships.csv')
x,y,h=samples('Delhi','test')
dates=pd.date_range('2026-01-03','2026-08-31')
pred=[];obs=[]
teacher,student=load('teacher'),load('student')
ok=np.ones(len(x),bool)
with torch.no_grad():
 for j in [0,1,3,6,7,8,5]:
  a=x[:,j];b=y[:,j,:24]
  ok&=((a.isfinite().sum(1)>=36)&a[:,-1].isfinite()&b.isfinite().all(1)).numpy()
  z,c,s=normalize(a)
  p=((teacher if j else student)(z,h,torch.full((len(x),),max(0,j-1)))[0][:,:24]*s+c).relu()
  pred.append(p.numpy());obs.append(b.numpy())
js=Path('website/public/aqi.js').read_text().split('function showIndex')[0]+"""
const data=JSON.parse(require('fs').readFileSync(0,'utf8'))
console.log(JSON.stringify(data.map(arr=>indexResult(Object.fromEntries(Object.keys(limits).map((k,j)=>[k,arr[j]]))).i)))
"""
def score(arr):
 return json.loads(subprocess.check_output(['node','-e',js],input=json.dumps(np.stack(arr,axis=1)[ok].tolist()).encode()))
r=pd.DataFrame({'observed':score(obs),'forecast':score(pred)},index=dates[ok])
r['season']=np.select([r.index.month<=2,r.index.month<=5],['Jan-Feb','Mar-May'],default='Jun-Aug')
r.to_csv('aqi_daily_validation.csv')
results={}
for key,g in [('All',r),*r.groupby('season')]:
 report=classification_report(g.observed,g.forecast,output_dict=True,zero_division=0)
 results[key]=report
 print(key,len(g),report['macro avg']['f1-score'],g.observed.value_counts().to_dict())
Path('aqi_class_metrics.json').write_text(json.dumps(results,indent=2))
stations=[]
for city in ['Delhi','Bengaluru','Pune','Hyderabad']:
 x,y,h=samples(city,'test');a=x[:,0];b=y[:,0,:24]
 keep=(a.isfinite().sum(1)>=36)&a[:,-1].isfinite()&b.isfinite().all(1)
 z,c,s=normalize(a[keep])
 with torch.no_grad():p=(student(z,h[keep],torch.zeros(len(z),dtype=torch.long))[0][:,:24]*s+c).relu()
 def band(t):return np.searchsorted([30,60,90,120,250],t.mean(1).numpy())
 m=classification_report(band(b[keep]),band(p),output_dict=True,zero_division=0)
 stations.append(dict(city=city,days=len(p),mae=float((p-b[keep]).abs().mean()),rmse=float((p-b[keep]).square().mean().sqrt()),daily_pm25_band=m))
Path('station_pm25_metrics.json').write_text(json.dumps(stations,indent=2))
