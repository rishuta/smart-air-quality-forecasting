from concurrent.futures import ThreadPoolExecutor
import re, subprocess, pathlib
import pandas as pd
base='https://openaq-data-archive.s3.amazonaws.com/'
def fetch(key):
    return subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','30',base+key])
keys=[k for year in (2025,2026) for k in re.findall('<Key>(.*?)</Key>',fetch('?list-type=2&prefix=records/csv.gz/locationid=235/year='+str(year)).decode()) if k[-15:-7]<='20260831']
folder=pathlib.Path('/tmp/aq235')
folder.mkdir(exist_ok=True)
def load(k):
    p=folder/k.split('/')[-1]
    if not p.exists():p.write_bytes(fetch(k))
    return pd.read_csv(p,usecols=['datetime','parameter','value'])
print(len(keys),flush=True)
with ThreadPoolExecutor(12) as pool:
    d=pd.concat(pool.map(load,keys))
print(d.parameter.value_counts())
d['time']=pd.to_datetime(d.datetime).dt.tz_localize(None).dt.floor('h')
d.pivot_table(index='time',columns='parameter',values='value').to_csv('/tmp/aq235.csv')
