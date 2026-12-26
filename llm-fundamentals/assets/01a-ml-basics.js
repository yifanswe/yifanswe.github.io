(function(){
/* ---------- 图 1：二维损失面上的梯度下降 ---------- */
var r1=document.getElementById('viz-01a-gd');
if(r1){
 // L(w1,w2) = 0.5*(a*(w1-1)^2 + c*(w2-1)^2)，曲率 a=1, c=8；最小值在 (1,1)，L=0
 var A=1,C=8;
 r1.innerHTML='<div class="viz-title">梯度下降：L(w₁,w₂) = ½·(1·(w₁−1)² + 8·(w₂−1)²)，起点 (−2, −0.6)，最小值在 (1, 1)</div>'+
 '<div class="viz-controls"><label>学习率 η <input type="range" min="0.01" max="0.3" step="0.005" value="0.1" id="v01a-lr"></label><span id="v01a-lrv"></span>'+
 '<label>步数 <input type="range" min="1" max="60" step="1" value="20" id="v01a-n"></label><span id="v01a-nv"></span></div>';
 var cv=document.createElement('canvas');cv.width=640;cv.height=360;cv.style.width='100%';r1.appendChild(cv);
 var out=document.createElement('div');out.className='viz-readout';r1.appendChild(out);
 var ctx=cv.getContext('2d');
 var X0=-3,X1=3,Y0=-1.2,Y1=2.4;
 function px(w){return (w-X0)/(X1-X0)*cv.width;} function py(w){return cv.height-(w-Y0)/(Y1-Y0)*cv.height;}
 function L(a,b){return 0.5*(A*(a-1)*(a-1)+C*(b-1)*(b-1));}
 function draw(){
  var lr=+document.getElementById('v01a-lr').value,n=+document.getElementById('v01a-n').value;
  document.getElementById('v01a-lrv').textContent=lr.toFixed(3);document.getElementById('v01a-nv').textContent=n;
  var img=ctx.createImageData(cv.width,cv.height);
  for(var j=0;j<cv.height;j++)for(var i=0;i<cv.width;i++){
   var a=X0+i/cv.width*(X1-X0),b=Y1-j/cv.height*(Y1-Y0),v=Math.log(1+L(a,b));
   var band=(Math.floor(v*4)%2)?8:0,t=Math.min(1,v/3.5),k=4*(j*cv.width+i);
   img.data[k]=235-120*t+band;img.data[k+1]=242-150*t+band;img.data[k+2]=255-60*t;img.data[k+3]=255;}
  ctx.putImageData(img,0,0);
  ctx.fillStyle='#c0392b';ctx.beginPath();ctx.arc(px(1),py(1),5,0,7);ctx.fill();
  var w1=-2,w2=-0.6,path=[[w1,w2]],div=false;
  for(var s=0;s<n;s++){var g1=A*(w1-1),g2=C*(w2-1);w1-=lr*g1;w2-=lr*g2;path.push([w1,w2]);if(Math.abs(w2)>1e3){div=true;break;}}
  ctx.strokeStyle='#222';ctx.lineWidth=1.5;ctx.beginPath();
  path.forEach(function(p,i){var x=px(p[0]),y=py(p[1]);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
  ctx.fillStyle='#222';path.forEach(function(p){ctx.beginPath();ctx.arc(px(p[0]),py(p[1]),2.5,0,7);ctx.fill();});
  ctx.fillStyle='#000';ctx.font='13px sans-serif';ctx.fillText('w₁ →',cv.width-40,cv.height-8);ctx.fillText('w₂ ↑',6,16);
  var last=path[path.length-1],lim=2/C;
  out.textContent='第 '+(path.length-1)+' 步: w=['+last[0].toFixed(3)+', '+last[1].toFixed(3)+']  L='+L(last[0],last[1]).toExponential(3)+
   '\nw₂ 方向每步乘以 (1−8η) = '+(1-C*lr).toFixed(3)+'；w₁ 方向乘以 (1−η) = '+(1-A*lr).toFixed(3)+
   '\n'+(lr>lim?'η > 2/8 = 0.25：|1−8η| > 1，w₂ 每步离最小值更远，发散':lr>1/C?'1/8 < η < 0.25：w₂ 在最小值两侧来回跳但收敛':'η ≤ 1/8：w₂ 单调收敛；w₁ 方向曲率小，η 小时走得很慢')+(div?'（已溢出画面）':'');
 }
 r1.addEventListener('input',draw);draw();
}

/* ---------- 图 2：浏览器里实时训练一个 2→H→2 MLP ---------- */
var r2=document.getElementById('viz-01a-mlp');
if(r2){
 r2.innerHTML='<div class="viz-title">实时训练 MLP：两个半月数据（200 点），2 → H（ReLU）→ 2，全量梯度下降 + 交叉熵</div>'+
 '<div class="viz-controls"><label>隐藏维度 H <input type="range" min="0" max="64" step="1" value="16" id="v01a-h"></label><span id="v01a-hv"></span>'+
 '<label>学习率 <input type="range" min="0.01" max="1" step="0.01" value="0.3" id="v01a-mlr"></label><span id="v01a-mlrv"></span>'+
 '<button id="v01a-go">开始/暂停</button> <button id="v01a-rs">重新初始化</button></div>';
 var cv2=document.createElement('canvas');cv2.width=420;cv2.height=300;cv2.style.width='100%';cv2.style.maxWidth='560px';r2.appendChild(cv2);
 var o2=document.createElement('div');o2.className='viz-readout';r2.appendChild(o2);
 var c2=cv2.getContext('2d');
 var seed=7;function rnd(){seed=(seed*1103515245+12345)%2147483648;return seed/2147483648;}
 function gauss(){return Math.sqrt(-2*Math.log(rnd()+1e-12))*Math.cos(2*Math.PI*rnd());}
 var D=[];for(var i=0;i<200;i++){var t=rnd()*Math.PI,cl=i%2;
  var x=cl?1-Math.cos(t):Math.cos(t),y=cl?0.5-Math.sin(t):Math.sin(t);D.push([x+0.12*gauss(),y+0.12*gauss(),cl]);}
 var H,W1,b1,W2,b2,step,running=false;
 function init(){H=+document.getElementById('v01a-h').value;seed=11;step=0;
  W1=[];b1=[];W2=[];b2=[0,0];
  for(var j=0;j<H;j++){W1.push([gauss()*Math.SQRT1_2,gauss()*Math.SQRT1_2]);b1.push(0);W2.push([gauss()/Math.sqrt(H),gauss()/Math.sqrt(H)]);}
  if(H===0){W2=[];} lin=[[gauss(),gauss()],[gauss(),gauss()]];}
 var lin; // H=0 时退化为线性模型：logits = x @ lin + b2
 function fwd(x,y,keep){var h=[],z=[b2[0],b2[1]];
  if(H===0){z[0]+=x*lin[0][0]+y*lin[1][0];z[1]+=x*lin[0][1]+y*lin[1][1];}
  for(var j=0;j<H;j++){var a=W1[j][0]*x+W1[j][1]*y+b1[j];a=a>0?a:0;h.push(a);z[0]+=a*W2[j][0];z[1]+=a*W2[j][1];}
  var m=Math.max(z[0],z[1]),e0=Math.exp(z[0]-m),e1=Math.exp(z[1]-m),s=e0+e1;
  return {h:h,p:[e0/s,e1/s]};}
 function trainStep(){var lr=+document.getElementById('v01a-mlr').value,n=D.length,loss=0,acc=0;
  var gW1=W1.map(function(){return[0,0];}),gb1=b1.map(function(){return 0;}),gW2=W2.map(function(){return[0,0];}),gb2=[0,0],gl=[[0,0],[0,0]];
  D.forEach(function(d){var f=fwd(d[0],d[1]);loss-=Math.log(f.p[d[2]]+1e-12);acc+=(f.p[1]>0.5)==d[2];
   var dz=[f.p[0]-(d[2]==0),f.p[1]-(d[2]==1)];   // dL/dlogits = p - onehot
   gb2[0]+=dz[0];gb2[1]+=dz[1];
   if(H===0){for(var k=0;k<2;k++){gl[0][k]+=d[0]*dz[k];gl[1][k]+=d[1]*dz[k];}}
   for(var j=0;j<H;j++){gW2[j][0]+=f.h[j]*dz[0];gW2[j][1]+=f.h[j]*dz[1];
    if(f.h[j]>0){var dh=W2[j][0]*dz[0]+W2[j][1]*dz[1];gW1[j][0]+=dh*d[0];gW1[j][1]+=dh*d[1];gb1[j]+=dh;}}});
  for(var j=0;j<H;j++){for(var k=0;k<2;k++){W1[j][k]-=lr*gW1[j][k]/n;W2[j][k]-=lr*gW2[j][k]/n;}b1[j]-=lr*gb1[j]/n;}
  for(k=0;k<2;k++){b2[k]-=lr*gb2[k]/n;if(H===0){lin[0][k]-=lr*gl[0][k]/n;lin[1][k]-=lr*gl[1][k]/n;}}
  step++;return [loss/n,acc/n];}
 var X0=-1.5,X1=2.5,Y0=-1,Y1=1.6;
 function render(st){var cell=6;
  for(var py=0;py<cv2.height;py+=cell)for(var px=0;px<cv2.width;px+=cell){
   var p=fwd(X0+(px+3)/cv2.width*(X1-X0),Y1-(py+3)/cv2.height*(Y1-Y0)).p[1];
   c2.fillStyle='rgb('+Math.round(120+120*p)+','+Math.round(150+60*(1-Math.abs(2*p-1)))+','+Math.round(240-120*p)+')';c2.fillRect(px,py,cell,cell);}
  D.forEach(function(d){c2.fillStyle=d[2]?'#a01010':'#10308a';c2.beginPath();
   c2.arc((d[0]-X0)/(X1-X0)*cv2.width,(Y1-d[1])/(Y1-Y0)*cv2.height,3,0,7);c2.fill();});
  var np=H===0?6:(2*H+H+2*H+2);
  o2.textContent='H='+H+'（参数 '+np+' 个'+(H===0?'，无隐藏层 = 线性模型':'')+'）  step '+step+
   (st?'  训练 loss='+st[0].toFixed(4)+'  训练准确率='+(100*st[1]).toFixed(1)+'%':'')+
   '\nW1: ['+H+', 2]  b1: ['+H+']  W2: [2, '+H+']  b2: [2]；背景颜色 = p(红类)';}
 var last=null;
 function loop(){if(!running)return;for(var i=0;i<5;i++)last=trainStep();render(last);requestAnimationFrame(loop);}
 document.getElementById('v01a-go').onclick=function(){running=!running;if(running)loop();};
 document.getElementById('v01a-rs').onclick=function(){init();last=null;render();};
 r2.addEventListener('input',function(e){document.getElementById('v01a-hv').textContent=document.getElementById('v01a-h').value;
  document.getElementById('v01a-mlrv').textContent=document.getElementById('v01a-mlr').value;
  if(e.target.id==='v01a-h'){init();last=null;render();}});
 document.getElementById('v01a-hv').textContent='16';document.getElementById('v01a-mlrv').textContent='0.3';
 init();render();
}
})();
