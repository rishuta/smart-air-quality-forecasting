"""Run with a station CSV and an output path from Atmos-validation."""
from evaluate_joint import load
from joint import cols,normalize,torch,pd,np
import sys
@torch.no_grad()
def predict(d):
    d=d.sort_index().tail(48)
    if len(d)!=48 or not d.index.equals(pd.date_range(d.index[0],periods=48,freq='h')):
        raise ValueError('Need 48 consecutive local hourly timestamps')
    start=d.index[-1]+pd.Timedelta(hours=1)
    output=pd.DataFrame(index=pd.date_range(start,periods=48,freq='h'))
    teacher,student=load('teacher'),load('student')
    for j,k in enumerate(cols):
        if k not in d:continue
        x=torch.tensor(d[k].values,dtype=torch.float32)[None,:]
        x[(x<0)|~x.isfinite()]=float('nan')
        if x.isfinite().sum()<36 or not x[0,-1].isfinite():continue
        z,c,s=normalize(x)
        model=teacher if j else student
        v=model(z,torch.tensor([start.hour*np.pi/12],dtype=torch.float32),torch.tensor([max(0,j-1)]))[0]
        output[k]=(v*s+c).relu()[0].numpy()
    if output.empty:raise ValueError('No channel meets coverage requirements')
    return output
if __name__=='__main__':
    d=pd.read_csv(sys.argv[1],index_col=0,parse_dates=True)
    predict(d).to_csv(sys.argv[2])
