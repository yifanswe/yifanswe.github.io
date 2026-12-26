(function(){
var root=document.getElementById('quant-block'); if(!root) return;
// 64 个"像权重"的值（固定伪随机，近似高斯），第 5 个可设为离群值
var N=64,base=[],seed=7;function rnd(){seed=(seed*16807)%2147483647;return seed/2147483647;}
for(var i=0;i<N;i++){var u=rnd()||1e-9,v=rnd();base.push(Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v));}
var E2M1=[0,.5,1,1.5,2,3,4,6];
function rE2M1(x){var a=Math.abs(x),b=0,d=1e9;E2M1.forEach(function(v){if(Math.abs(a-v)<d){d=Math.abs(a-v);b=v;}});return x<0?-b:b;}
function rE4M3(x){if(x===0)return 0;var a=Math.abs(x),e=Math.max(Math.floor(Math.log2(a)),-6),q=Math.pow(2,e-3);var r=Math.round(a/q)*q;return Math.min(r,448)*(x<0?-1:1);}
function rInt(x,qmax){return Math.max(-qmax,Math.min(qmax,Math.round(x)));}
var S={
 'INT8 逐张量':{blk:N,f:function(g){var m=amax(g)/127;return g.map(function(x){return rInt(x/m,127)*m;});},bits:8},
 'INT4 逐张量':{blk:N,f:function(g){var m=amax(g)/7;return g.map(function(x){return rInt(x/m,7)*m;});},bits:4},
 'INT4 每 16 一组':{blk:16,f:function(g){var m=amax(g)/7;return g.map(function(x){return rInt(x/m,7)*m;});},bits:4+16/16},
 'MXFP4（32 一组，E8M0 scale）':{blk:32,f:function(g){var s=Math.pow(2,Math.floor(Math.log2(amax(g)))-2);return g.map(function(x){return rE2M1(Math.max(-6,Math.min(6,x/s)))*s;});},bits:4+8/32},
 'NVFP4（16 一组，E4M3 scale）':{blk:16,f:function(g){var s=rE4M3(amax(g)/6);return g.map(function(x){return rE2M1(Math.max(-6,Math.min(6,x/s)))*s;});},bits:4+8/16},
 'FP8 E4M3 逐张量':{blk:N,f:function(g){var s=amax(g)/448;return g.map(function(x){return rE4M3(x/s)*s;});},bits:8}
};
function amax(g){return Math.max.apply(null,g.map(Math.abs))||1e-12;}
var cur='INT4 逐张量';
root.innerHTML='<div class="qb-btn" style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px"></div>'+
'<label style="display:block;margin:4px 0">离群值倍数（第 5 个元素 = 普通值 × k）：<input type="range" class="qb-k" min="1" max="100" value="20" style="width:min(260px,60vw);vertical-align:middle"> <b class="qb-kv"></b></label>'+
'<div class="qb-svg"></div><div class="qb-info" style="font-family:monospace;font-size:13px;margin-top:4px"></div>';
var bb=root.querySelector('.qb-btn');
Object.keys(S).forEach(function(k){var b=document.createElement('button');b.textContent=k;b.style.cssText='padding:3px 8px;border:1px solid #888;border-radius:4px;cursor:pointer;font-size:13px';b.onclick=function(){cur=k;draw();};bb.appendChild(b);});
root.querySelector('.qb-k').oninput=draw;
function draw(){
 [].forEach.call(bb.children,function(b){b.style.background=b.textContent===cur?'#2b6cb0':'#fff';b.style.color=b.textContent===cur?'#fff':'#000';});
 var k=+root.querySelector('.qb-k').value;root.querySelector('.qb-kv').textContent=k;
 var x=base.slice();x[4]=3*k*(x[4]>=0?1:-1);
 var sc=S[cur],q=[];for(var i=0;i<N;i+=sc.blk)q=q.concat(sc.f(x.slice(i,i+sc.blk)));
 var W=640,H=230,mid=H/2,cap=Math.max(4,3*Math.min(k,8)),sy=(mid-12)/cap,bw=W/N;
 var s='<svg viewBox="0 0 '+W+' '+H+'" width="100%" style="background:#fafafa;border:1px solid #ddd">';
 for(var b=0;b<N;b+=sc.blk){s+='<rect x="'+(b*bw)+'" y="0" width="'+(sc.blk*bw)+'" height="'+H+'" fill="'+((b/sc.blk)%2?'#eef4fb':'#fafafa')+'"/>';}
 s+='<line x1="0" x2="'+W+'" y1="'+mid+'" y2="'+mid+'" stroke="#999"/>';
 function cl(v){return Math.max(-cap,Math.min(cap,v));}
 for(i=0;i<N;i++){var y0=mid-cl(x[i])*sy,y1=mid-cl(q[i])*sy;
  s+='<rect x="'+(i*bw+1)+'" width="'+(bw/2-1)+'" y="'+Math.min(mid,y0)+'" height="'+Math.abs(y0-mid)+'" fill="#9dc3e6"/>';
  s+='<rect x="'+(i*bw+bw/2)+'" width="'+(bw/2-1)+'" y="'+Math.min(mid,y1)+'" height="'+Math.max(Math.abs(y1-mid),q[i]===0&&x[i]!==0?0:0)+'" fill="#e46c0a"/>';
  if(q[i]===0&&Math.abs(x[i])>0.05)s+='<circle cx="'+(i*bw+bw*0.75)+'" cy="'+mid+'" r="2.5" fill="#c00000"/>';}
 s+='<text x="6" y="14" font-size="12">蓝=原值　橙=量化后　红点=被压成 0　底色交替=一个 scale 管的块（纵轴截断在 ±'+cap+'）</text></svg>';
 root.querySelector('.qb-svg').innerHTML=s;
 var num=0,den=0,numN=0,denN=0,zeros=0;for(i=0;i<N;i++){var d=(q[i]-x[i]);num+=d*d;den+=x[i]*x[i];if(i!==4){numN+=d*d;denN+=x[i]*x[i];if(q[i]===0)zeros++;}}
 root.querySelector('.qb-info').innerHTML='平均位数 '+sc.bits.toFixed(3)+' · 整体相对误差 '+Math.sqrt(num/den).toFixed(3)+' · 普通值相对误差 <b>'+Math.sqrt(numN/denN).toFixed(3)+'</b> · 普通值被压成 0 的个数 '+zeros+'/'+(N-1);}
draw();
})();
