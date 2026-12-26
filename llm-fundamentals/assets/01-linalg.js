(function(){
var NS='http://www.w3.org/2000/svg';
var r1=document.getElementById('viz-01-dot');
if(r1){r1.innerHTML='<div class="viz-title">点积与夹角：拖动滑块改变向量 b 的角度和长度（a 固定为 [2, 0]）</div><div class="viz-controls"><label>角度 <input type="range" min="0" max="360" value="45" id="v01ang"></label><label>长度 <input type="range" min="0.2" max="3" step="0.1" value="1.5" id="v01len"></label></div>';
 var svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox','-160 -160 320 320');svg.style.width='100%';svg.style.maxWidth='320px';r1.appendChild(svg);
 var out=document.createElement('div');out.className='viz-readout';r1.appendChild(out);
 function ln(x,y,c){var l=document.createElementNS(NS,'line');l.setAttribute('x1',0);l.setAttribute('y1',0);l.setAttribute('x2',x);l.setAttribute('y2',y);l.setAttribute('stroke',c);l.setAttribute('stroke-width',3);return l;}
 function d(){var th=+document.getElementById('v01ang').value*Math.PI/180,L=+document.getElementById('v01len').value;
  var b=[L*Math.cos(th),L*Math.sin(th)],a=[2,0];svg.innerHTML='';
  var ax=document.createElementNS(NS,'circle');ax.setAttribute('r',2);svg.appendChild(ax);
  svg.appendChild(ln(a[0]*50,0,'#4a7bd0'));svg.appendChild(ln(b[0]*50,-b[1]*50,'#c0392b'));
  var p=document.createElementNS(NS,'line');p.setAttribute('x1',b[0]*50);p.setAttribute('y1',-b[1]*50);p.setAttribute('x2',b[0]*50);p.setAttribute('y2',0);p.setAttribute('stroke','#999');p.setAttribute('stroke-dasharray','3 3');svg.appendChild(p);
  var dot=a[0]*b[0]+a[1]*b[1],cos=dot/(2*L);
  out.textContent='a=[2.00, 0.00]  b=['+b[0].toFixed(2)+', '+b[1].toFixed(2)+']\na·b = '+dot.toFixed(3)+'   |a||b| = '+(2*L).toFixed(3)+'\ncos = '+cos.toFixed(3)+(dot>0.01?'  同向为正':dot<-0.01?'  反向为负':'  正交≈0')+'\n虚线：b 在 a 方向上的投影长度 = '+(b[0]).toFixed(2);}
 r1.addEventListener('input',d);d();}
var r2=document.getElementById('viz-01-softmax');
if(r2){var z=[2.0,1.0,0.5,-1.0];
 r2.innerHTML='<div class="viz-title">softmax 温度：logits = [2.0, 1.0, 0.5, -1.0]</div><div class="viz-controls"><label>温度 T <input type="range" min="0.05" max="5" step="0.05" value="1" id="v01t"></label><span id="v01tv"></span></div>';
 var c=document.createElement('canvas');c.width=600;c.height=220;c.style.width='100%';r2.appendChild(c);
 var o=document.createElement('div');o.className='viz-readout';r2.appendChild(o);
 function s(){var T=+document.getElementById('v01t').value;document.getElementById('v01tv').textContent='T = '+T.toFixed(2);
  var m=Math.max.apply(null,z),e=z.map(function(v){return Math.exp((v-m)/T);}),sum=e.reduce(function(a,b){return a+b;},0),p=e.map(function(v){return v/sum;});
  var g=c.getContext('2d');g.clearRect(0,0,600,220);g.font='14px sans-serif';
  p.forEach(function(v,i){var x=40+i*140;g.fillStyle='#4a7bd0';g.fillRect(x,190-170*v,90,170*v);g.fillStyle='#222';g.fillText(v.toFixed(3),x+20,182-170*v);g.fillText('z='+z[i],x+25,210);});
  var H=-p.reduce(function(a,v){return a+(v>0?v*Math.log(v):0);},0);
  o.textContent='概率 = ['+p.map(function(v){return v.toFixed(4);}).join(', ')+']\n熵 = '+H.toFixed(3)+' nat（上限 ln4 = 1.386）。T→0 接近 argmax，T 大接近均匀。';}
 r2.addEventListener('input',s);s();}
})();