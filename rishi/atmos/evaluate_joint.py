from joint import *
def load(name):
    m=Model(name!='teacher')
    m.load_state_dict(torch.load(root/(name+'.pt'),weights_only=True))
    return m.eval()

@torch.no_grad()
def run():
    student,teacher,control=map(load,['student','teacher','control'])
    rows=[]
    for city in cities:
        x,y,h=samples(city,'test')
        for j,k in enumerate(cols):
            mask=(x[:,j].isfinite().sum(1)>=36)&x[:,j,-1].isfinite()&(y[:,j,:24].isfinite().sum(1)>=18)
            if not mask.any():continue
            raw=x[mask,j]
            z,c,s=normalize(raw)
            target=y[mask,j,:24]
            def pred(m):
                return (m(z,h[mask],torch.full((len(z),),max(0,j-1)))[0][:,:24]*s+c).relu()
            def rmse(p):return float((p-target).square().nanmean().sqrt())
            rows.append([city,k,len(z),rmse(pred(teacher if j else student)),rmse(raw[:,-1:]),rmse(pred(control)) if not j else None])
    df=pd.DataFrame(rows,columns=['City','Pollutant','Days','Joint','Persistence','Control'])
    prev=pd.read_csv('comparison.csv').query("Split=='test'")[['City','Pollutant','New','Original']].rename(columns={'New':'Standalone'})
    df=df.merge(prev,how='left')
    df.to_csv(root/'test.csv',index=False)
    print(df.round(3).to_string(index=False))
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,(name,d) in zip(axes,pd.read_csv(root/'curves.csv').groupby('model',sort=False)):
        ax.plot(d.epoch,d.train,label='Training')
        ax.plot(d.epoch,d.validation,label='Validation')
        ax.axvline(d.epoch[d.validation.idxmin()],ls=':',color='gray')
        ax.set(title=name.title(),xlabel='Epoch',ylabel='Normalized smooth L1')
        ax.legend()
    fig.savefig(root/'curves.png',dpi=140)
if __name__=='__main__':run()
