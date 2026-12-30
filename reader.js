// DB text detector, deskewed crops and greedy CTC decoding for PP-OCRv5 mobile.
class LabelReader {
 constructor(det,rec,dict){this.det=det;this.rec=rec;this.dict=['',...dict,' ']}
 async infer(s,d,h,w){
 const t=new ort.Tensor('float32',d,[1,3,h,w])
 try{return Object.values(await s.run({[s.inputNames[0]]:t}))[0]}finally{t.dispose()}
 }
 sample(img,w,h,point,det=false){
 const {width:W,height:H,data:src}=img,N=w*h,d=new Float32Array(3*N)
 for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i++){
 let [a,b]=point(x+.5,y+.5)
 a=Math.max(0,Math.min(W-1.01,a-.5));b=Math.max(0,Math.min(H-1.01,b-.5))
 const u=a|0,v=b|0,dx=a-u,dy=b-v,p=(v*W+u)*4,r=p+W*4
 for(let k=0;k<3;k++){
 const c=2-k,val=((src[p+c]*(1-dx)+src[p+4+c]*dx)*(1-dy)+(src[r+c]*(1-dx)+src[r+4+c]*dx)*dy)/255
 d[k*N+i]=det?(val-[.485,.456,.406][k])/[.229,.224,.225][k]:2*val-1
 }
 }
 return d
 }
 boxes(d,w,h){
 const list=[],q=new Int32Array(w*h),seen=new Uint8Array(w*h)
 for(let j=0;j<d.length;j++){
 if(seen[j]||d[j]<.3)continue
 let a=w,b=0,top=h,end=0,n=1,sx=0,sy=0,sxx=0,sxy=0,sum=0
 q[0]=j;seen[j]=1
 for(let i=0;i<n;i++){
 let v=q[i],x=v%w,y=(v/w)|0
 sx+=x;sy+=y;sxx+=x*x;sxy+=x*y;sum+=d[v];a=Math.min(a,x);b=Math.max(b,x);top=Math.min(top,y);end=Math.max(end,y)
 for(let z of [v-1,v+1,v-w,v+w])if(!seen[z]&&d[z]>=.3){q[n++]=z;seen[z]=1}
 }
 if(n<8||sum/n<.48||b-a<3||end-top<1)continue
 const cx=(a+b)/2,cy=sy/n,slope=b-a>1.7*(end-top)?(sxy-sx*sy/n)/(sxx-sx*sx/n):0
 let lo=Infinity,hi=-Infinity
 for(let i=0;i<n;i++){
 const v=q[i],yy=((v/w)|0)-slope*(v%w-cx)
 lo=Math.min(lo,yy);hi=Math.max(hi,yy)
 }
 let rh=hi-lo+1,pad=Math.max(2,rh*.78)
 if((b-a)>rh*7){
 const mid=sy/n
 let variance=0
 for(let i=0;i<n;i++)variance+=(((q[i]/w)|0)-slope*(q[i]%w-sx/n)-mid)**2
 rh=Math.max(rh*.48,Math.min(rh,3.65*Math.sqrt(variance/n)+.6))
 const center=mid+slope*(cx-sx/n)
 lo=center-(rh-1)/2;hi=center+(rh-1)/2;pad=Math.max(2,rh*.76)
 }
 list.push({x:cx+.5,y:(lo+hi+1)/2,w:b-a+1+pad*2,h:rh+pad*2,slope,area:n})
 }
 return list.sort((a,b)=>b.area-a.area)
 }
 async read(img,limit=512,notify=()=>{},alive=()=>true){
 if(limit===640)limit=Math.max(928,Math.min(1216,Math.max(img.width,img.height)))
 const f=limit/Math.max(img.width,img.height),w=Math.max(32,Math.round(img.width*f/32)*32),h=Math.max(32,Math.round(img.height*f/32)*32)
 const sx=img.width/w,sy=img.height/h
 const pred=await this.infer(this.det,this.sample(img,w,h,(a,b)=>[a*sx,b*sy],true),h,w)
 const found=this.boxes(pred.data,w,h);pred.dispose()
 const boxes=[]
 for(const b of found.sort((a,b)=>a.x-b.x)){
 const a=boxes.find(a=>Math.abs(a.y+(b.x-a.x)*a.slope-b.y)<Math.min(a.h,b.h)*.39 && b.x-a.x-(b.w+a.w)/2<Math.min(a.h,b.h)*2.6 && b.x-a.x>1 && Math.max(a.h,b.h)<Math.min(a.h,b.h)*2 && (b.x+b.w/2-a.x+a.w/2)<Math.max(a.h,b.h)*22)
 if(!a){boxes.push(b);continue}
 const l=a.x-a.w/2,r=b.x+b.w/2,slope=(b.y-a.y)/(b.x-a.x)
 a.y+=((r+l)/2-a.x)*slope;a.x=(r+l)/2;a.w=r-l;a.h=Math.max(a.h,b.h);a.slope=slope;a.area+=b.area
 }
 const words=[]
 boxes.sort((a,b)=>b.area-a.area)
 for(let b of boxes.slice(0,80)){
 if(!alive())return null
 notify(words.length,boxes.length)
 const W=Math.max(32,Math.min(2016,Math.ceil(b.w*sx/(b.h*sy)*6)*8))
 const pixels=this.sample(img,W,48,(u,v)=>{const dx=(u/W-.5)*b.w;return [(b.x+dx)*sx,(b.y+dx*b.slope+(v/48-.5)*b.h)*sy]})
 const out=await this.infer(this.rec,pixels,48,W),d=out.data,k=this.dict.length
 let last=0,t='',sum=0,count=0
 for(let i=0;i<d.length;i+=k){
 let best=i
 for(let j=i+1;j<i+k;j++)if(d[j]>d[best])best=j
 const id=best-i
 if(id&&id!==last){t+=this.dict[id];sum+=d[best];count++}
 last=id
 }
 out.dispose()
 if(t.trim()&&sum/count>.46)words.push({x:b.x/w,y:b.y/h,h:b.h/h,t:t.trim(),c:sum/count,box:{x:b.x*sx,y:b.y*sy,w:b.w*sx,h:b.h*sy,slope:b.slope*sy/sx}})
 }
 let extra
 if(alive()&&limit>=928)try{extra=await enhancePanel(img,words,this,notify,alive)}catch{}
 return {words,truncated:boxes.length>80,extra}
 }
}
if(typeof module!=='undefined')module.exports=LabelReader
function bands(img){
 const {data:d,width:w,height:h}=img,lines=[]
 for(let y=2;y<h-2;y++){
 let l=-1,r=-1,ct=0
 for(let x=2;x<=w;x++){
 const j=(y*w+x)*4+1
 if(x<w-2&&d[j]>105&&Math.min(d[j+8],d[j-8],d[j+w*8],d[j-w*8])<88){
 if(l<0)l=x;r=x;ct++
 }else if(l>=0&&(x-r>8||x>=w-2)){
 if(r-l>40&&ct>(r-l)*.21){
 let b
 for(let k=lines.length-1;k>=0&&lines[k].t>y-20;k--){
 let q=lines[k]
 if(q.b===y-1&&Math.min(r,q.r)-Math.max(l,q.l)>(r-l)*.55&&Math.abs(q.l-l)<35){b=q;break}
 }
 if(b){b.b=y;b.l=Math.min(b.l,l);b.r=Math.max(b.r,r)}
 else lines.push({l,r,t:y,b:y})
 }
 l=-1;ct=0
 }
 }
 }
 const groups=[]
 for(let b of lines){
 if(b.b-b.t>17)continue
 const a=groups.find(g=>Math.abs(g.l-b.l)<14&&b.t-g.b<=11&&b.t>g.b)
 if(a){a.rows.push(b);a.b=b.b;a.r=Math.max(a.r,b.r)}
 else groups.push({...b,rows:[b]})
 }
 return groups.filter(g=>g.rows.length>=7&&g.r-g.l>120).sort((a,b)=>b.rows.length-a.rows.length)
}
function panel(img){
 const {width:w,height:h,data:d}=img
 for(const g of bands(img).sort((a,b)=>weight(b)-weight(a))){
 const l=Math.max(0,Math.min(...g.rows.map(q=>q.l))-3),r=Math.min(w,g.r+2)
 let dark=0,all=0
 for(let y=g.t;y<=g.b;y++)for(let x=l;x<r;x++){all++;if(d[4*(y*w+x)+1]<80)dark++}
 if(dark/all<.35)continue
 const runs=[]
 let prev
 for(let y=Math.max(1,g.t-4);y<=Math.min(h-2,g.b+4);y++){
 let count=0,end=0,gap=0
 for(let x=l;x<r;x++){
 if(d[4*(y*w+x)+1]>98){count++;end=x;gap=0}else if(++gap>12&&count>16)break
 }
 if(count<Math.max(13,(r-l)*.065))continue
 if(!prev||y>prev.b+1){prev={t:y,b:y,r:end};runs.push(prev)}
 else{prev.b=y;prev.r=Math.max(end,prev.r)}
 }
 const good=runs.filter(q=>q.b-q.t>=2&&q.b-q.t<18&&q.r-l>=45)
 if(good.length<4)continue
 return good.slice(0,13).map(q=>({x:(q.r+l+3)/2,y:(q.t+q.b+1)/2,w:q.r-l+5,h:q.b-q.t+1}))
 }
 return []
 function weight(g){return g.rows.reduce((a,q)=>a+q.r-q.l,0)/g.rows.length*Math.min(1,(g.b-g.t)/45)}
}
async function enhancePanel(img,words,reader,notify,alive){
 const {width:w,height:h}=img
 let rows=panel(img),negative=rows.length>=5
 const base=words.filter(b=>b.t.length>=6&&b.box.w/b.box.h>3).sort((a,b)=>a.y-b.y)

 const cue=/配料|原料|成分:|原材料|ingred|contains|allergen|入って|小麦粉|粉末|スープ/i
 const stop=/nutrition|calories|serving|营养|營養|distribut|manufactur|storage|产地|保质|日期|栄養|保存|内容量|sodium *\d/i
 const candidates=base.map((b,i)=>{
 let s=cue.test(b.t)?9:0
 for(const a of base.slice(i,i+4)){
 if(stop.test(a.t))break
 if(Math.abs(a.y-b.y)>.18)break
 s+=Math.min(5,(a.t.match(/[,，、;()（）]/g)||[]).length)+Math.min(a.t.length/30,1)
 }
 return {b,i,s}
 }).sort((a,b)=>b.s-a.s)
 let useLatin=negative
 if(!negative){
 const seed=candidates[0]
 if(!seed||seed.s<6)return
 const segment=[]
 for(const a of base.slice(seed.i,seed.i+13)){
 if(stop.test(a.t)||a.y-seed.b.y>.32)break
 if(Math.abs(a.x-seed.b.x)>.34)continue
 if(a.t.length>=9)segment.push(a)
 }
 const text=segment.map(a=>a.t).join('')
 useLatin=(text.match(/[a-zA-Z]/g)||[]).length>text.length*.52
 if(segment.length<1||segment.every(a=>a.c>.97))return
 rows=segment.filter(a=>a.c<.975).slice(0,8).map(a=>a.box)
 }
 if(!rows.length)return
 notify(-1,rows.length)
 let model=reader
 if(useLatin&&reader.latin)try{model=await reader.latin()}catch{}
 const enhanced=[]
 for(let i=0;i<rows.length;i++){
 if(!alive())return
 let b=rows[i],tiny=b.h<=7
 const micro=negative&&tiny
 const height=negative?(b.h+(tiny?1:2))*(tiny?1:1.30):b.h*.92
 const stretch=negative?(tiny?1:1.25):1.08
 const W=Math.min(1920,Math.max(48,Math.ceil((b.w-(micro?4:0))/height*stretch*6)*8))
 const pix=reader.sample(img,W,48,(u,v)=>{let dx=(u/W-.5)*(b.w-(micro?4:0));return [b.x+dx-(micro?1:0),b.y-(micro?.45:0)+(b.slope||0)*dx+(v/48-.5)*height]})
 const N=W*48,step=Math.max(1,Math.round(W/b.w)),buf=new Float32Array(N*3)
 for(let j=0;j<N;j++){
 let p=j+N,m=pix[p],edge=m-(pix[p-step]+pix[p+step])*.5
 let value=negative?(tiny?-.65*m-.35*pix[j+2*N]:-m-.6*edge):(.25*pix[j]+.25*pix[j+2*N]+.5*m)*1.18+.32*edge
 buf[j]=buf[j+N]=buf[j+2*N]=Math.max(-1,Math.min(1,value))
 }
 const out=await model.infer(model.rec,buf,48,W),d=out.data,k=model.dict.length
 let t='',last=0,sum=0,n=0
 for(let a=0;a<d.length;a+=k){
 let best=a
 for(let j=a+1;j<a+k;j++)if(d[j]>d[best])best=j
 if(best!==a&&best-a!==last){t+=model.dict[best-a];sum+=d[best];n++}
 last=best-a
 }
 out.dispose()
 if(t.trim().length>=4&&sum/n>.53)enhanced.push({t:t.trim(),c:sum/n})
 }
 if(!enhanced.length)return
 const bounds=[Math.min(...rows.map(b=>b.x-b.w/2)),Math.min(...rows.map(b=>b.y-b.h)),Math.max(...rows.map(b=>b.x+b.w/2)),Math.max(...rows.map(b=>b.y+b.h))]
 return {negative,bounds:bounds.map((v,i)=>Math.max(0,Math.min(1,v/(i%2?h:w)))),specialist:model!==reader,text:enhanced.map(o=>o.t).join('\n'),weak:enhanced.some(o=>o.c<.84)}
}
