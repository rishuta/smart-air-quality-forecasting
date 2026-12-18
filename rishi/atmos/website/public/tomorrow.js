(()=>{
 const el=id=>document.getElementById(id), pad=i=>String(i).padStart(2,'0')
 async function refresh(){
  el('statusDay').textContent='Loading recent PM2.5 estimates…'
  el('forecastDay').hidden=true
  otherPanel(null)
  try{
   const now=new Date(Date.now()+19800000)
   const hours=Array.from({length:48},(_,i)=>new Date(+now-(48-i)*3600000).toISOString().slice(0,13)+':00')
   const station=await fetch('/station',{signal:AbortSignal.timeout(14000)}).then(r=>r.ok?r.json():{}).catch(()=>({}))
   const count=hours.filter(t=>Number.isFinite(station[t])).length
   let regional={}
   if(count<48){
    const r=await fetch('https://air-quality-api.open-meteo.com/v1/air-quality?latitude=28.6469&longitude=77.316&hourly=pm2_5&past_days=3&timezone=Asia%2FKolkata',{cache:'no-store',signal:AbortSignal.timeout(15000)})
    const {hourly:h}=await r.json()
    regional=Object.fromEntries(h.time.map((t,i)=>[t,h.pm2_5[i]]))
   }
   const vals=hours.map(t=>station[t]??regional[t])
   if(!vals.every(v=>Number.isFinite(v)&&v>=0))throw Error()
   el('sources').textContent=count+' of 48 hours from CPCB via OpenAQ · '+(48-count)+' regional estimates'
   const start=24-now.getUTCHours(), pred=predictDay(vals).slice(start,start+24)
   if(!pred.every(Number.isFinite))throw Error()
   const day=new Date(+now+86400000).toISOString().slice(0,10)
   el('statusDay').textContent=day+'  ·  India time  ·  Input through '+hours[47].replace('T',' ')
   const high=Math.max(...pred)
   el('avgDay').textContent=(pred.reduce((a,b)=>a+b)/24).toFixed(1)
   el('peakDay').textContent=high.toFixed(1)+' at '+pad(pred.indexOf(high))+':00'
   el('barsDay').innerHTML=pred.map((v,i)=>'<div style="flex:1;text-align:center"><div title="'+pad(i)+':00 · '+v.toFixed(1)+' µg/m³" style="background:'+(v===high?'#a4bb51':'#246453')+';border-radius:4px 4px 0 0;height:'+120*v/Math.max(1,high)+'px"></div>'+(i%4?'&nbsp;':pad(i))+'</div>').join('')
   el('rowsDay').innerHTML=pred.map((v,i)=>'<tr><td>'+pad(i)+':00</td><td>'+v.toFixed(1)+'</td></tr>').join('')
   el('forecastDay').hidden=false
   otherPanel(vals,start,day,count,hours)
  }catch{el('statusDay').textContent='Recent hourly estimates unavailable. Try refreshing shortly.'}
 }
 el('retryDay').onclick=refresh
 refresh()
 setInterval(refresh,600000)
})()
