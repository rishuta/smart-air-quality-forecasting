const methods=['PatchTST','LSTM','GRU','Random Forest','XGBoost','Persistence']
const select=document.getElementById('model')
const forecasts={}
for(const name of methods){
 forecasts[name]=Object.entries(daily).flatMap(([pollutant,rows])=>rows.map(r=>({pollutant,date:r.date,actual:r.actual,predicted:r[name],input_scale:'hourly',forecast_scale:'daily'})))
 select.add(new Option(name,name))
}
select.value='PatchTST'
function comparison(){
 const mode=methods.includes(select.value)
 const pollutant=document.getElementById('pollutant'),scale=document.getElementById('scale')
 for(const o of pollutant.options)o.disabled=mode&&!daily[o.value]
 for(const o of scale.options)o.disabled=mode&&o.value!=='hourly|daily'
 if(mode){
  if(!daily[pollutant.value])pollutant.value='PM2.5'
  scale.value='hourly|daily'
 }
 const box=document.getElementById('compare')
 box.hidden=!mode
 if(!mode)return
 const rows=daily[pollutant.value]
 const mean=f=>rows.reduce((s,r)=>s+f(r),0)/rows.length
 const avg=mean(r=>r.actual),variance=mean(r=>(r.actual-avg)**2)
 const mse=k=>mean(r=>(r[k]-r.actual)**2)
 box.innerHTML='<h3>'+pollutant.value+' · Daily averages in µg/m³</h3><p>January to August 2026 · '+rows.length+' days with at least 18 readings on both days. Each forecast uses the previous 48 hours. Positive gains mean lower RMSE than repeating yesterday’s average.</p><div style="overflow:auto"><table style="min-width:500px"><thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th><th>RMSE gain</th></tr></thead><tbody>'+methods.slice().sort((a,b)=>mse(a)-mse(b)).map(k=>'<tr style="'+(k===select.value?'background:#eaf3d6;font-weight:bold':'')+'"><td>'+k+'</td><td>'+mean(r=>Math.abs(r[k]-r.actual)).toFixed(2)+'</td><td>'+Math.sqrt(mse(k)).toFixed(2)+'</td><td>'+(1-mse(k)/variance).toFixed(3)+'</td><td>'+(k==='Persistence'?'Baseline':(100*(1-Math.sqrt(mse(k)/mse('Persistence')))).toFixed(1)+'%')+'</td></tr>').join('')+'</tbody></table></div><p class="note">Training used January–October 2025. November–December determined model settings. Inputs include station temperature and humidity from OpenAQ when available. This historical test is separate from the live hourly forecast above.</p>'
}
document.addEventListener('change',comparison,true)
