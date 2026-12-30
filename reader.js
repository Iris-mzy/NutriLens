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
 if(t.trim()&&sum/count>.46)words.push({x:b.x/w,y:b.y/h,h:b.h/h,t:t.trim(),c:sum/count})
 }
 return {words,truncated:boxes.length>80}
 }
}
if(typeof module!=='undefined')module.exports=LabelReader
