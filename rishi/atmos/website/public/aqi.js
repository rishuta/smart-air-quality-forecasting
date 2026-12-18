const bands=['Good','Satisfactory','Moderate','Poor','Very Poor','Severe']
const edges=[0,50,100,200,300,400,500]
const limits={'PM2.5':[30,60,90,120,250],PM10:[50,100,250,350,430],NO2:[40,80,180,280,400],SO2:[40,80,380,800,1600],CO:[1,2,10,17,34],Ozone:[50,100,168,208,748],NH3:[200,400,800,1200,1800]}
function level(name,v){
 const b=limits[name]
 let i=b.findIndex(x=>v<=x)
 if(i<0)i=5
 const low=b[i-1]||0
 const t=i===5?1-low/v:(v-low)/(b[i]-low)
 const u=t**1.2
 return {name,v,i,u,score:edges[i]+(edges[i+1]-edges[i])*u}
}
function indexResult(data){
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length
 const rows=Object.keys(limits).map(name=>{
  const a=data[name]
  if(a?.length!==24||!a.every(x=>Number.isFinite(x)&&x>=0))throw Error('Incomplete forecast')
  let v=mean(a),period='24 h mean'
  if(name==='CO'||name==='Ozone'){
   v=Math.max(...a.slice(0,17).map((_,i)=>mean(a.slice(i,i+8))))
   period='Peak 8 h'
   if(name==='Ozone'&&Math.max(...a)>208){v=Math.max(...a);period='Peak 1 h'}
  }
  return {...level(name,v),period}
 }).sort((a,b)=>b.score-a.score)
 const {i,u}=rows[0],r=rows[1].score/500
 const score=edges[i]+(edges[i+1]-edges[i])*(u+.25*r*u*(1-u))
 return {rows,i,score:Math.max(i?edges[i]+1:0,Math.round(score))}
}
function showIndex(data,date,sources){
 const box=document.getElementById('airIndex')
 if(!data){box.textContent='Waiting for hourly forecasts…';return}
 let result
 try{result=indexResult(data)}catch{box.textContent='Index unavailable until all seven forecasts are complete.';return}
 const {rows,i,score}=result
 box.innerHTML='<div class="eyebrow">Tomorrow’s air quality · '+date+' · IST</div><h2>Atmos NM-AQI · '+score+' / 500</h2><div style="font-size:22px;font-weight:bold">'+bands[i]+' · Led by '+rows[0].name+'</div><div style="display:flex;gap:3px;margin:18px 0 8px">'+['#36865f','#94ba55','#ecc34e','#e88437','#c94745','#792e49'].map((c,j)=>'<span style="flex:'+(edges[j+1]-edges[j])+';background:'+c+';height:10px;'+(i===j?'outline:2px solid #183b36;outline-offset:2px':'opacity:.38')+'"></span>').join('')+'</div><p>Atmos calculates this forecast using its own nonlinear index and CPCB breakpoints.</p><details><summary>See all seven pollutants and breakpoints</summary><div style="overflow:auto"><table><thead><tr><th>Pollutant</th><th>Window</th><th>Forecast</th><th>Level</th><th>Input</th></tr></thead><tbody>'+rows.map(a=>'<tr><td>'+a.name+'</td><td>'+a.period+'</td><td>'+a.v.toFixed(2)+(a.name==='CO'?' mg/m³':' µg/m³')+'</td><td>'+bands[a.i]+'</td><td>'+sources[a.name]+'</td></tr>').join('')+'</tbody></table></div><p>Upper limits by category in µg/m³, except CO in mg/m³. Severe begins above the last limit.</p><div style="overflow:auto"><table><tr><th>Band</th>'+Object.keys(limits).map(n=>'<th>'+n+'</th>').join('')+'</tr>'+bands.map((b,j)=>'<tr><td>'+b+' '+(j?edges[j]+1:0)+'–'+edges[j+1]+'</td>'+Object.values(limits).map(a=>'<td>'+(j===5?'&gt;'+a[4]:a[j])+'</td>').join('')+'</tr>').join('')+'</table></div><p>Lead is unavailable. NO, NOx, benzene and toluene have no breakpoints in the supplied table.</p></details>'
}
