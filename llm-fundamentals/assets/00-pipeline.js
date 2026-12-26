(function(){
var root=document.getElementById('viz-00-pipeline'); if(!root) return;
var S=[
 {n:'文本',s:'字符串',d:'"The capital of France is"',a:'07-serving-systems.md',t:'推理服务（vLLM/SGLang）从 HTTP 请求拿到字符串。'},
 {n:'分词器',s:'str → [T] int',d:'BPE 子词切分；Qwen4 词表 248,320',a:'02-gpt-from-scratch.md',t:'CPU 上完成，通常不是瓶颈。'},
 {n:'词嵌入',s:'[B,T] → [B,T,2048]',d:'查表：[248320,2048]；Qwen4 另有 1000 万条 n-gram 嵌入表（第 2 层加入，可放主机内存）',a:'02-gpt-from-scratch.md',t:'按索引取行，没有乘法。'},
 {n:'注意力 ×40',s:'[B,T,2048] → [B,T,2048]',d:'30 层 Gated DeltaNet：每序列固定 60 MiB 状态（fp32）\n10 层稀疏注意力 QSA：16 个 Q 头、2 个 KV 头、head_dim 256，bf16 每 token 每层 2 KiB KV',a:'13-linear-attention-hybrid.md',t:'长上下文的显存和带宽主要花在这里。'},
 {n:'MoE ×40',s:'[B,T,2048] → 选 8+1 个专家 → [B,T,2048]',d:'256 个路由专家 + 1 个共享专家，每个专家中间维度 512',a:'09-mixture-of-experts.md',t:'参数的大头，但每 token 只用约 3B 激活参数。'},
 {n:'输出头',s:'[B,2048] → [B,248320]',d:'最后一个位置乘 [2048,248320] 得到 logits',a:'04-inference-kv-cache.md',t:'每个词一个分数。'},
 {n:'采样',s:'[B,248320] → [B] int',d:'softmax(logits/温度) 后按概率抽一个 token；MTP 头还可一次草拟多个 token',a:'04-inference-kv-cache.md',t:'抽出的 token 追加到输入，回到“词嵌入”做下一步 decode。'}];
var box=document.createElement('div');box.className='viz-title';box.textContent='点击任一阶段：Qwen4-35B-A3B 的张量形状（B=批大小，T=本步 token 数）';root.appendChild(box);
var ctl=document.createElement('div');ctl.className='viz-controls';
ctl.innerHTML='<label><input type="radio" name="v00m" value="p" checked> prefill（T=提示长度）</label><label><input type="radio" name="v00m" value="d"> decode（T=1）</label>';root.appendChild(ctl);
var NS='http://www.w3.org/2000/svg',svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox','0 0 700 150');svg.style.width='100%';root.appendChild(svg);
var out=document.createElement('div');out.className='viz-readout';root.appendChild(out);
var cur=0,mode='p',rects=[];
S.forEach(function(st,i){var x=6+i*99,g=document.createElementNS(NS,'g');g.style.cursor='pointer';
 var r=document.createElementNS(NS,'rect');r.setAttribute('x',x);r.setAttribute('y',40);r.setAttribute('width',88);r.setAttribute('height',50);r.setAttribute('rx',6);r.setAttribute('stroke','#4a7bd0');
 var t=document.createElementNS(NS,'text');t.setAttribute('x',x+44);t.setAttribute('y',70);t.setAttribute('text-anchor','middle');t.setAttribute('font-size','13');t.textContent=st.n;
 g.appendChild(r);g.appendChild(t);g.onclick=function(){cur=i;draw();};svg.appendChild(g);rects.push(r);
 if(i<S.length-1){var l=document.createElementNS(NS,'line');l.setAttribute('x1',x+88);l.setAttribute('x2',x+99);l.setAttribute('y1',65);l.setAttribute('y2',65);l.setAttribute('stroke','#555');svg.appendChild(l);}});
var back=document.createElementNS(NS,'path');back.setAttribute('d','M650 92 L650 125 L250 125 L250 92');back.setAttribute('fill','none');back.setAttribute('stroke','#c8811a');back.setAttribute('stroke-dasharray','4 3');svg.appendChild(back);
var bt=document.createElementNS(NS,'text');bt.setAttribute('x',450);bt.setAttribute('y',142);bt.setAttribute('text-anchor','middle');bt.setAttribute('font-size','12');bt.setAttribute('fill','#c8811a');bt.textContent='decode 循环：新 token 回到嵌入层';svg.appendChild(bt);
ctl.addEventListener('change',function(e){mode=e.target.value;draw();});
function draw(){rects.forEach(function(r,i){r.setAttribute('fill',i==cur?'#cfe0fb':'#fff');});
 var st=S[cur],sh=st.s;if(mode==='d')sh=sh.replace(/,T,/g,',1,').replace(/\[B,T\]/g,'[B,1]');
 var extra=(cur==3)?(mode==='p'?'\nprefill：T 个 token 两两计算分数，QSA 每个 query 只算索引器选出的约 2048 个 token，算力受限。':'\ndecode：1 个 query 读取全部历史 KV，QSA 只读选中的 KV 块，GDN 只读固定状态，带宽受限。'):'';
 out.innerHTML='';out.appendChild(document.createTextNode(st.n+'  '+sh+'\n'+st.d+'\n'+st.t+extra+'\n'));
 var a=document.createElement('a');var slug=st.a.replace('.md','');a.href=(location.pathname.indexOf('/zh/')===0?'/zh':'')+'/llm-fundamentals/'+slug.replace(/^[0-9]+a?-/,'')+'/';a.textContent='→ 详见 '+slug;out.appendChild(a);}
draw();})();