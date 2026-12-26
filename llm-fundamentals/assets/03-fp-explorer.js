(function(){
var root=document.getElementById('fp-explorer'); if(!root) return;
var F={FP32:{e:8,m:23,bias:127,ieee:true},BF16:{e:8,m:7,bias:127,ieee:true},FP16:{e:5,m:10,bias:15,ieee:true},
'FP8 E4M3':{e:4,m:3,bias:7,ieee:false},'FP8 E5M2':{e:5,m:2,bias:15,ieee:true}};
var cur='BF16', bits=[];
root.innerHTML='<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px" class="fpbtns"></div>'+
'<div class="fpbits" style="display:flex;flex-wrap:wrap;gap:2px;margin-bottom:8px"></div>'+
'<div class="fpval" style="font-family:monospace;margin-bottom:6px"></div>'+
'<div style="margin:6px 0">输入一个实数，看它被舍入成什么：<input class="fpin" value="3.14159" style="width:120px"> <span class="fpround" style="font-family:monospace"></span></div>'+
'<div class="fptab" style="overflow-x:auto"></div>';
function ev(f,b){var s=b[0],E=0,M=0,i;for(i=1;i<=f.e;i++)E=E*2+b[i];for(i=f.e+1;i<b.length;i++)M=M*2+b[i];
 var maxE=(1<<f.e)-1,mm=(1<<f.m);
 if(f.ieee&&E===maxE) return M===0?(s?-Infinity:Infinity):NaN;
 if(!f.ieee&&E===maxE&&M===mm-1) return NaN; // E4M3: 只有 S.1111.111 是 NaN，没有 inf
 var v=E===0?(M/mm)*Math.pow(2,1-f.bias):(1+M/mm)*Math.pow(2,E-f.bias);return s?-v:v;}
function stats(f){var mm=1<<f.m,maxE=(1<<f.e)-1;var mx=f.ieee?(2-1/mm)*Math.pow(2,maxE-1-f.bias):(2-2/mm)*Math.pow(2,maxE-f.bias);
 return {max:mx,minN:Math.pow(2,1-f.bias),minS:Math.pow(2,1-f.bias-f.m),eps:Math.pow(2,-f.m)};}
function roundTo(f,x){if(!isFinite(x))return x;var st=stats(f),a=Math.abs(x);if(a===0)return 0;
 var e=Math.max(Math.floor(Math.log2(a)),1-f.bias),q=Math.pow(2,e-f.m),r=Math.round(a/q)*q;
 if(r>st.max) return f.ieee?(x>0?Infinity:-Infinity):NaN; return x<0?-r:r;}
function fmt(v){if(!isFinite(v)||isNaN(v))return String(v);if(v===0)return '0';var a=Math.abs(v);return (a>=1e5||a<1e-3)?v.toExponential(4):String(+v.toPrecision(8));}
function setFmt(n){cur=n;var f=F[n];bits=new Array(1+f.e+f.m).fill(0);
 // 默认显示 1.0
 for(var i=2;i<=f.e;i++)bits[i]=1; draw();}
function draw(){var f=F[cur];var bb=root.querySelector('.fpbtns');bb.innerHTML='';
 Object.keys(F).forEach(function(k){var b=document.createElement('button');b.textContent=k;b.style.cssText='padding:3px 8px;border:1px solid #888;border-radius:4px;cursor:pointer;background:'+(k===cur?'#2b6cb0;color:#fff':'#fff');b.onclick=function(){setFmt(k)};bb.appendChild(b);});
 var bd=root.querySelector('.fpbits');bd.innerHTML='';
 bits.forEach(function(v,i){var c=document.createElement('span');var col=i===0?'#e53e3e':(i<=f.e?'#3182ce':'#38a169');
  c.textContent=v;c.title=i===0?'符号位':(i<=f.e?'指数位':'尾数位');
  c.style.cssText='display:inline-block;width:20px;text-align:center;font-family:monospace;cursor:pointer;color:#fff;border-radius:3px;background:'+col+';opacity:'+(v?1:0.55);
  c.onclick=function(){bits[i]^=1;draw();};bd.appendChild(c);});
 var v=ev(f,bits);root.querySelector('.fpval').innerHTML='<span style="color:#e53e3e">符号 1 位</span> · <span style="color:#3182ce">指数 '+f.e+' 位 (偏置 '+f.bias+')</span> · <span style="color:#38a169">尾数 '+f.m+' 位</span>　→　值 = <b>'+fmt(v)+'</b>（点击位翻转）';
 var x=parseFloat(root.querySelector('.fpin').value);root.querySelector('.fpround').textContent='→ '+cur+'：'+fmt(roundTo(f,x))+(isFinite(x)&&x!==0&&isFinite(roundTo(f,x))?'，相对误差 '+(Math.abs(roundTo(f,x)-x)/Math.abs(x)).toExponential(2):'');
 var h='<table style="border-collapse:collapse;font-size:13px"><tr><th>格式</th><th>指数/尾数</th><th>最大值</th><th>最小正规数</th><th>最小非正规数</th><th>eps（1 后的间距）</th></tr>';
 Object.keys(F).forEach(function(k){var s=stats(F[k]);h+='<tr style="'+(k===cur?'background:#ebf8ff':'')+'"><td>'+k+'</td><td>'+F[k].e+' / '+F[k].m+'</td><td>'+fmt(s.max)+'</td><td>'+fmt(s.minN)+'</td><td>'+fmt(s.minS)+'</td><td>'+fmt(s.eps)+'</td></tr>';});
 root.querySelector('.fptab').innerHTML=h+'</table>';}
root.querySelector('.fpin').oninput=draw;setFmt('BF16');
})();