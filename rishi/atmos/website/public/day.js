function predictDay(history,w=weights){
 const sum=a=>a.reduce((s,v)=>s+v,0),dot=(a,b)=>sum(a.map((v,i)=>v*b[i])),add=(a,b)=>a.map((v,i)=>v+b[i])
 function linear(a,k){
  let key=k.startsWith('blocks.0.self_attn.in')?k+'_':k+'.'
  return add(w[key+'weight'].map(row=>dot(row,a)),w[key+'bias'])
 }
 const base='blocks.0.', att=base+'self_attn.'
 function norm(a,k){
  const m=sum(a)/16,s=Math.sqrt(sum(a.map(v=>(v-m)**2))/16+1e-5)
  return a.map((v,i)=>(v-m)/s*w[base+k+'.weight'][i]+w[base+k+'.bias'][i])
 }
 function gelu(x){
  const t=1/(1+.3275911*Math.abs(x)/Math.SQRT2)
  const erf=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-x*x/2)
  return x*(1+Math.sign(x)*erf)/2
 }
 let z=history.map(v=>w===weights||w.means?.length===10?(v-w.mean)/w.std:Number.isFinite(v)?Math.max(-6,Math.min(6,(v-w.mean)/w.std)):0)
 let h=w.position.map((p,i)=>add(p,linear(z.slice(8*i,8*i+8),'embed')))
 let qkv=h.map(a=>linear(a,att+'in_proj'))
 let enc=h.flatMap((a,i)=>{
  let heads=[]
  for(let j=0;j<16;j+=4){
   let logits=qkv.map(b=>dot(qkv[i].slice(j,j+4),b.slice(16+j,20+j))/2)
   let e=logits.map(v=>Math.exp(v-Math.max(...logits)))
   for(let k=0;k<4;k++)heads.push(dot(e,qkv.map(b=>b[32+j+k]))/sum(e))
  }
  let u=norm(add(a,linear(heads,att+'out_proj')),'norm1')
  return norm(add(u,linear(linear(u,base+'linear1').map(gelu),base+'linear2')),'norm2')
 })
 if(w.means)return linear(enc,'head').map((v,i)=>Math.max(0,v*w.scales[Math.floor(i/48)]+w.means[Math.floor(i/48)]))
 return linear(enc,'head').slice(0,48).map((v,i)=>Math.max(0,(v+(i?0:z[47]))*w.std+w.mean))
}
