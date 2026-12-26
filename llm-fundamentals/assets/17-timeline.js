(function(){
var root=document.getElementById('prof-timeline'); if(!root) return;
// 模拟一步 decode 的 profiler 时间线：CPU 线程逐个发射 kernel，GPU 流按顺序执行。
// 每个 kernel：CPU 发射耗时 c（μs），GPU 执行耗时 g（μs）。GPU 必须等 CPU 发射后才能开始。
root.innerHTML='<div style="display:grid;grid-template-columns:auto 1fr auto;gap:4px 8px;align-items:center;font-size:14px;max-width:640px">'+
'<span>kernel 数</span><input type="range" class="pt-n" min="5" max="60" value="30"><b class="pt-nv"></b>'+
'<span>每个 kernel GPU 耗时 (μs)</span><input type="range" class="pt-g" min="2" max="200" value="10"><b class="pt-gv"></b>'+
'<span>每次 CPU 发射耗时 (μs)</span><input type="range" class="pt-c" min="2" max="40" value="20"><b class="pt-cv"></b>'+
'</div><label style="font-size:14px"><input type="checkbox" class="pt-graph"> CUDA graph（整步只发射一次，固定 10 μs）</label>'+
'<label style="font-size:14px;margin-left:12px"><input type="checkbox" class="pt-sync"> 每 10 个 kernel 插一次 .item()（CPU 同步等 GPU）</label>'+
'<div class="pt-svg" style="margin-top:6px"></div><div class="pt-info" style="font-family:monospace;font-size:13px"></div>';
['n','g','c'].forEach(function(k){root.querySelector('.pt-'+k).oninput=draw;});
root.querySelector('.pt-graph').onchange=draw;root.querySelector('.pt-sync').onchange=draw;
function draw(){
 var n=+root.querySelector('.pt-n').value,g=+root.querySelector('.pt-g').value,c=+root.querySelector('.pt-c').value;
 var graph=root.querySelector('.pt-graph').checked,syn=root.querySelector('.pt-sync').checked;
 root.querySelector('.pt-nv').textContent=n;root.querySelector('.pt-gv').textContent=g;root.querySelector('.pt-cv').textContent=c;
 var cpu=[],gpu=[],tc=0,tg=0,i,syncs=[];
 if(graph){cpu.push([0,10,'launch graph']);tc=10;for(i=0;i<n;i++){var s=Math.max(tg,10);gpu.push([s,s+g]);tg=s+g;}}
 else for(i=0;i<n;i++){cpu.push([tc,tc+c]);tc+=c;var s2=Math.max(tg,tc);gpu.push([s2,s2+g]);tg=s2+g;
   if(syn&&i%10===9){if(tg>tc){syncs.push([tc,tg]);tc=tg;}}}
 var end=Math.max(tc,tg),busy=n*g,W=640,H=120,x0=60,sx=(W-x0-10)/end;
 var s='<svg viewBox="0 0 '+W+' '+H+'" width="100%" style="background:#fafafa;border:1px solid #ddd" font-size="12">';
 s+='<text x="4" y="38">CPU 线程</text><text x="4" y="83">GPU 流</text>';
 cpu.forEach(function(r){s+='<rect x="'+(x0+r[0]*sx)+'" y="25" width="'+Math.max(1,(r[1]-r[0])*sx-0.5)+'" height="20" fill="#9dc3e6" stroke="#fff" stroke-width="0.5"/>';});
 syncs.forEach(function(r){s+='<rect x="'+(x0+r[0]*sx)+'" y="25" width="'+Math.max(1,(r[1]-r[0])*sx)+'" height="20" fill="#bbb"/>';});
 gpu.forEach(function(r){s+='<rect x="'+(x0+r[0]*sx)+'" y="70" width="'+Math.max(1,(r[1]-r[0])*sx-0.5)+'" height="20" fill="#e46c0a" stroke="#fff" stroke-width="0.5"/>';});
 s+='<text x="'+x0+'" y="112">0</text><text x="'+(W-10)+'" y="112" text-anchor="end">'+end.toFixed(0)+' μs</text>';
 s+='<text x="'+(x0+4)+'" y="16">蓝=cudaLaunchKernel　灰=同步等待　橙=kernel 执行　橙色之间的空白=GPU 空闲（gap）</text></svg>';
 root.querySelector('.pt-svg').innerHTML=s;
 var bound=graph?'GPU 受限':(c>g?'CPU 发射受限（launch-bound）':'GPU 受限');
 root.querySelector('.pt-info').innerHTML='一步耗时 '+end.toFixed(0)+' μs · GPU 忙 '+busy+' μs · GPU 利用率 <b>'+(100*busy/end).toFixed(0)+'%</b> · 判断：'+bound;}
draw();
})();
