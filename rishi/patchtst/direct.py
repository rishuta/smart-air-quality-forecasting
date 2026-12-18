from model import *
d=read(Path(sys.argv[1]))
w=pd.read_csv('/tmp/aq235.csv',index_col=0,parse_dates=True).reindex(d.index)
result={}
for j,k in enumerate(['pm10','no','no2','nox',None,'so2','co','o3']):
    if not k:continue
    a=w[k].where(w[k]>=0)
    b=d.iloc[:,j+1]
    fit=a.loc[:'2025-10']
    target=b.loc[:'2025-10']
    x=torch.tensor(((a-fit.mean())/fit.std()).values,dtype=torch.float32).unfold(0,48,1)[:-48]
    y=torch.tensor(((b-target.mean())/target.std()).values,dtype=torch.float32)[48:].unfold(0,48,1)
    dates=d.index[48:-47]
    ok=(x.isfinite().sum(1)>=36)&y.isfinite().any(1)
    x=x.nan_to_num().clamp(-6,6)
    tr=np.flatnonzero((dates+pd.Timedelta(hours=47)<'2025-11-01')&ok.numpy())
    va=(dates>='2025-11-01')&(dates+pd.Timedelta(hours=47)<'2026-01-01')&ok.numpy()
    print(k,len(tr),va.sum(),flush=True)
    if len(tr)<300:continue
    torch.manual_seed(42)
    m=PatchTST(False)
    m.head=nn.Linear(96,48)
    def forward(a):
        return m.head(m.blocks(m.embed(a.reshape(-1,6,8))+m.position).flatten(1))
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    best=np.inf
    for epoch in range(12):
        m.train()
        for i in torch.tensor(tr)[torch.randperm(len(tr))].split(256):
            mask=y[i].isfinite()
            loss=(forward(x[i])[mask]-y[i][mask]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():err=(forward(x[va])-y[va]).square().nanmean().item()
        if err<best:
            best,state=err,copy.deepcopy(m.state_dict())
    result[k]={**{n:v.tolist() for n,v in state.items()},'mean':fit.mean(),'std':fit.std(),'means':[target.mean()],'scales':[target.std()]}
Path(sys.argv[2]).write_text('const direct='+json.dumps(result,allow_nan=False)+';')
