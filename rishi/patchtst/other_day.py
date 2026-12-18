"""Direct multi-output PatchTST using the PM2.5 history available on Atmos."""
from model import Path, read, torch, nn, json, copy, np, pd, sys, PatchTST

d=read(Path(sys.argv[1]))
fit=d.loc[:'2025-10']
z=(d-fit.mean())/fit.std()
x=torch.tensor(z.iloc[:,0].ffill().fillna(0).values,dtype=torch.float32).unfold(0,48,1)[:-48,None,:]
y=torch.tensor(z.iloc[48:,1:].values,dtype=torch.float32).unfold(0,48,1)
dates=d.index[48:-47]
tr=np.flatnonzero(dates+pd.Timedelta(hours=47)<'2025-11-01')
va=(dates>='2025-11-01')&(dates+pd.Timedelta(hours=47)<'2026-01-01')
torch.manual_seed(42)
m=PatchTST(False)
m.head=nn.Linear(96,480)
def forward(a):
    h=m.blocks(m.embed(a.reshape(-1,6,8))+m.position)
    return m.head(h.flatten(1)).reshape(-1,10,48)
opt=torch.optim.AdamW(m.parameters(),lr=.002)
best=np.inf
for epoch in range(24):
    m.train()
    for i in torch.tensor(tr)[torch.randperm(len(tr))].split(128):
        mask=y[i].isfinite()
        loss=(forward(x[i])[mask]-y[i][mask]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        err=(forward(x[va])-y[va]).square().nanmean().item()
    if err<best:
        best,state=err,copy.deepcopy(m.state_dict())
m.load_state_dict(state)
with torch.no_grad():
    te=dates>='2026-01-01'
    std=fit.std().values[1:,None]
    mean=fit.mean().values[1:,None]
    pred=np.maximum(0,forward(x[te]).numpy()*std+mean)
    actual=y[te].numpy()*std+mean
    for a,t in enumerate(dates[te]):
        start=24-t.hour
        actual[a,:,:start]=np.nan
        actual[a,:,start+24:]=np.nan
    print(np.sqrt(np.nanmean((actual-pred)**2,axis=(0,2))))
    print(pred[0,:,24])
weights={k:v.tolist() for k,v in state.items()}
weights.update(mean=fit.mean().iloc[0],std=fit.std().iloc[0],means=mean.flatten().tolist(),scales=std.flatten().tolist(),columns=list(d.columns[1:]))
Path(sys.argv[2]).write_text('const otherWeights='+json.dumps(weights,allow_nan=False)+';')
