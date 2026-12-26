(function(){
var root=document.getElementById('mem-calc'); if(!root) return;
var fields=[['N','参数量（十亿）',8.03],['L','层数 L',32],['h','隐藏维度 h',4096],['a','注意力头数 a',32],['s','序列长度 s',4096],['b','微批大小 b',1]];
var html='<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:6px">';
fields.forEach(function(f){html+='<label style="font-size:13px">'+f[1]+'<br><input data-k="'+f[0]+'" type="number" value="'+f[2]+'" style="width:110px;max-width:100%"></label>';});
html+='<label style="font-size:13px">优化器<br><select data-k="opt" style="max-width:100%"><option value="8">AdamW（m,v FP32）</option><option value="4">Muon / SGD 动量（1 份 FP32）</option></select></label>';
html+='<label style="font-size:13px">激活策略<br><select data-k="rc" style="max-width:100%"><option value="none">全存（无 FlashAttention）</option><option value="flash" selected>FlashAttention（不存注意力矩阵）</option><option value="full">整层重计算</option></select></label></div>';
html+='<div style="margin-top:6px;font-size:13px">预设：<button data-p="llama">Llama-3.1-8B</button> <button data-p="tiny">本文 TinyGPT（30M）</button></div><svg style="width:100%;height:auto;margin-top:8px" viewBox="0 0 640 230"></svg><div class="memtxt" style="font-size:13px"></div>';
root.innerHTML=html;
function g(k){return parseFloat(root.querySelector('[data-k='+k+']').value);}
function calc(){var N=g('N')*1e9,L=g('L'),h=g('h'),a=g('a'),s=g('s'),b=g('b'),ob=g('opt'),rc=root.querySelector('[data-k=rc]').value;
 // 激活：Korthikanti et al. 2022 每层 s*b*h*(34+5*a*s/h) 字节（BF16、无张量并行）
 var per=rc==='none'?s*b*h*(34+5*a*s/h):(rc==='flash'?s*b*h*34:2*s*b*h);
 var items=[['BF16 权重',2*N],['BF16 梯度',2*N],['FP32 主权重',4*N],['优化器状态',ob*N],['激活',per*L]];
 var tot=items.reduce(function(x,y){return x+y[1]},0),GB=1e9,svg=root.querySelector('svg'),cols=['#3182ce','#dd6b20','#805ad5','#d53f8c','#38a169'];
 var mx=Math.max.apply(null,items.map(function(x){return x[1]}));var o='';
 items.forEach(function(it,i){var w=Math.max(2,500*it[1]/mx),y=10+i*40;o+='<text x="0" y="'+(y+18)+'" font-size="13">'+it[0]+'</text><rect x="100" y="'+y+'" width="'+(w*0.8)+'" height="26" fill="'+cols[i]+'"/><text x="'+(106+w*0.8)+'" y="'+(y+18)+'" font-size="13">'+(it[1]/GB).toFixed(1)+' GB</text>';});
 svg.innerHTML=o;
 root.querySelector('.memtxt').innerHTML='合计 <b>'+(tot/GB).toFixed(1)+' GB</b>；静态部分 '+(2+2+4+ob)+' 字节/参数。一张 80 GB H100 '+(tot/GB<=80?'放得下':'放不下，需要 ZeRO/张量并行等切分（见 08 篇）')+'。GB 为十进制 10^9 字节。激活公式只适用于标准稠密 Transformer，不含 MoE、框架缓冲和碎片。';}
root.addEventListener('input',calc);root.addEventListener('change',calc);
root.querySelectorAll('[data-p]').forEach(function(btn){btn.onclick=function(){var P=btn.dataset.p==='llama'?{N:8.03,L:32,h:4096,a:32,s:4096,b:1}:{N:0.0295,L:8,h:512,a:8,s:256,b:8};for(var k in P)root.querySelector('[data-k='+k+']').value=P[k];calc();};});
calc();})();