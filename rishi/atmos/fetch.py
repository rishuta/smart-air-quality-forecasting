from concurrent.futures import ThreadPoolExecutor
import re, subprocess, pathlib
import pandas as pd
base='https://openaq-data-archive.s3.amazonaws.com/'
def fetch(key):
    return subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','30',base+key])
folder=pathlib.Path('/tmp/aqtransfer')
folder.mkdir(exist_ok=True)
def load(k):
    p=folder/k.split('/')[-1]
    if not p.exists():p.write_bytes(fetch(k))
    return pd.read_csv(p,usecols=['datetime','parameter','value','units'])
for station in [235,5548,3409319,3409328,3409331,5647]:
    keys=[k for year in ([2025,2026] if station in [235,3409319,3409328] else [2026]) for k in re.findall('<Key>(.*?)</Key>',fetch(f'?list-type=2&prefix=records/csv.gz/locationid={station}/year='+str(year)).decode()) if k[-15:-7]<='20260831']
    print(station,len(keys))
    if not keys:continue
    with ThreadPoolExecutor(16) as pool:d=pd.concat(pool.map(load,keys))
    if station not in (235,5548):d=d[d.parameter.isin(['pm25','pm10','o3']) & (d.units=='µg/m³') & (d.value>=0)].copy()
    d['time']=pd.to_datetime(d.datetime).dt.tz_localize(None).dt.floor('h')
    print(d.parameter.value_counts())
    d.pivot_table(index='time',columns='parameter',values='value').to_csv(str(station)+'.csv')
