"""Midnight Delhi forecast using 48 hours ending at 23:00 IST."""
from forecast_joint import predict
import pandas as pd
import joblib,sys,numpy as np

def delhi(d):
    d=d.sort_index().tail(48)
    if d.index[-1].hour!=23:raise ValueError('Expected latest observation at 23:00 IST')
    result=predict(d).iloc[:24].astype(float)
    for k in ['pm25','pm10']:
        if k not in result:continue
        w,models=joblib.load('joint/'+k+'_calibration.joblib')
        a=d[k].where(lambda v:(v>=0)&np.isfinite(v))
        x=a.fillna(a.mean()).values
        for h,m in enumerate(models):
            p=result[k].iloc[h]
            f=[p,x[24+h],x[h]]+[x[-n:].mean() for n in [1,3,6,12,24,48]]
            result.iloc[h,result.columns.get_loc(k)]=max(0,p+w*m.predict([f])[0])
    return result

if __name__=='__main__':
    delhi(pd.read_csv(sys.argv[1],index_col=0,parse_dates=True)).to_csv(sys.argv[2])
