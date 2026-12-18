from model import *
d=read(Path(sys.argv[1]))
fit=d.loc[:'2025-10-31']
z=(d-fit.mean())/fit.std()
x=torch.tensor(z.ffill().fillna(0).values,dtype=torch.float32).unfold(0,48,1)[:-48]
y=torch.tensor(z.iloc[48:,0].values,dtype=torch.float32).unfold(0,48,1)
dates=d.index[48:len(x)+48]
tr=torch.tensor(np.flatnonzero((dates+pd.Timedelta(hours=47)<'2025-11-01') & y.isfinite().any(1).numpy()))
va=(dates>='2025-11-01') & (dates+pd.Timedelta(hours=47)<'2026-01-01')
teacher=PatchTST(True)
teacher.load_state_dict(torch.load(ROOT/'teacher.pt',weights_only=True)['state'])
teacher.eval()
with torch.no_grad():
    soft=torch.cat([teacher(x[i]) for i in tr.split(256)])
torch.manual_seed(42)
m=PatchTST(False)
m.head=nn.Linear(96,58)
opt=torch.optim.AdamW(m.parameters(),lr=.002)
best=1e9
for epoch in range(25):
    m.train()
    for j in torch.randperm(len(tr)).split(256):
        i=tr[j]
        p=m(x[i])
        mask=y[i].isfinite()
        loss=huber(p[:,:48][mask],y[i][mask])+.15*huber(p[:,48:],soft[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        err=(m(x[va])[:,:48]-y[va]).square().nanmean().item()
    if err<best:
        best,state=err,copy.deepcopy(m.state_dict())
m.load_state_dict(state)
# First head output already adds the last observation in PatchTST.forward.
with torch.no_grad():
    te=dates>='2026-01-01'
    pred=m(x[te])[:,:48].clamp(min=-fit.mean().iloc[0]/fit.std().iloc[0])
    a=y[te].clone()
    for i,t in enumerate(dates[te]):
        start=24-t.hour
        a[i,:start]=torch.nan
        a[i,start+24:]=torch.nan
    for b in [pred,x[te,0,-1:]]:
        print('RMSE',float((b-a).square().nanmean().sqrt())*fit.std().iloc[0])
    ref=m(x[:1])[0,:48]
Path(sys.argv[2]).write_text('const weights='+json.dumps({**{k:v.tolist() for k,v in state.items()},'mean':fit.mean().iloc[0],'std':fit.std().iloc[0]})+';\n')
print(ref[:4],x[0,0,:3])
