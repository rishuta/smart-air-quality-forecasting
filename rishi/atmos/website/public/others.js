const otherPanel=(()=>{
 const get=id=>document.getElementById(id),picker=get('gasPick'),w=otherWeights
 const names=w.columns.map(c=>c.split(' (')[0])
 names.forEach((name,i)=>picker.add(new Option(name,i)))
 let values=[],offset=0,feeds={},times=[],label="",revision=0
 function series(i){
  const key=['pm10','no','no2','nox',null,'so2','co','o3',null,null][i]
  const h=times.map(t=>feeds[key]?.[t]), n=h.filter(Number.isFinite).length
  const live=n>=36&&h.slice(-6).some(Number.isFinite)
  const v=live?predictDay(h,direct[key]).slice(offset,offset+24):values.slice(i*48+offset,i*48+offset+24)
  return {v,live,n,key}
 }
 function draw(){
  if(!values.length)return
  const i=+picker.value,{v,live,n,key}=series(i)
  get('gasDate').textContent=label+(live?names[i]+' via OpenAQ · '+n+'/48 hours observed · '+(48-n)+' filled with training averages':'PM2.5-based estimate · '+(key?'insufficient recent '+names[i]+' readings':'no matching station feed'))
  const unit=w.columns[i].split('(')[1].replace(')',''),fmt=x=>x.toFixed([7,8].includes(i)?2:1)
  const clock=h=>String(h).padStart(2,'0')+':00'
  const peak=Math.max(...v),top=v.indexOf(peak)
  get('gasTitle').textContent='Tomorrow’s '+names[i]
  get('gasMean').textContent=fmt(v.reduce((a,b)=>a+b)/24)+' '+unit
  get('gasPeak').textContent=fmt(peak)+' '+unit+' at '+clock(top)
  const bars=get('gasBars')
  bars.replaceChildren()
  const choose=h=>{
   get('gasRead').textContent=clock(h)+' IST · '+names[i]+' · '+fmt(v[h])+' '+unit
   Array.from(bars.children).forEach((b,j)=>b.setAttribute('aria-pressed',String(j===h)))
  }
  v.forEach((x,h)=>{
   const b=document.createElement('button')
   b.setAttribute('aria-label',clock(h)+' '+fmt(x)+' '+unit)
   b.innerHTML='<span style="height:'+Math.max(2,125*x/(peak||1))+'px"></span>'+(h%4?'&nbsp;':clock(h).slice(0,2))
   b.onclick=b.onmouseenter=b.onfocus=()=>choose(h)
   bars.append(b)
  })
  choose(top)
  get('gasRows').innerHTML=v.map((x,h)=>'<tr><td>'+clock(h)+'</td><td>'+fmt(x)+' '+unit+'</td></tr>').join('')
 }
 picker.onchange=draw
 for(const n of [-1,1])get(n<0?'gasPrev':'gasNext').onclick=()=>{picker.selectedIndex=(picker.selectedIndex+n+10)%10;draw()}
 return async (history,start,date,count,hours)=>{
  const run=++revision
  get('gasData').hidden=true
  get('gasDate').textContent='Waiting for recent station readings…'
  showIndex(null)
  values=[]
  if(!history)return
  label=date+' · IST · '
  times=hours
  offset=start
  const result=await fetch('/pollutants?v=5',{signal:AbortSignal.timeout(18000)}).then(r=>r.ok?r.json():{}).catch(()=>({}))
  if(run!==revision)return
  feeds=result
  values=predictDay(history,w)
  const data={'PM2.5':predictDay(history).slice(start,start+24)}, sources={'PM2.5':count+'/48 station hours, rest regional'}
  for(const i of [0,2,4,5,6,7]){
   const {v,live,n}=series(i)
   data[names[i]]=v
   sources[names[i]]=live?n+'/48 station hours':'PM2.5 estimate'
  }
  showIndex(data,date,sources)
  draw()
  get('gasData').hidden=false
 }
})()
