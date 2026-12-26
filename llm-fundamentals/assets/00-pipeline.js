(function(){
var root=document.getElementById('viz-00-pipeline'); if(!root) return;
var S=[
 {n:'文本',s:'字符串',d:'"The capital of France is"',a:'07-serving-systems.md',t:'推理服务（vLLM/SGLang）从 HTTP 请求拿到字符串。'},
 {n:'分词器',s:'str → [B,T] int',d:'BPE 子词切分；Qwen3-8B 词表（vocab_size）151,936',a:'02-gpt-from-scratch.md',t:'CPU 上完成，通常不是瓶颈。'},
 {n:'词嵌入',s:'[B,T] → [B,T,4096]',d:'查表：W_emb [151936,4096]，约 6.2 亿参数',a:'02-gpt-from-scratch.md',t:'按索引取行，没有乘法。'},
 {n:'注意力 ×36',s:'[B,T,4096] → [B,T,4096]',d:'Q：32 个头 × head_dim 128 → [B,32,T,128]\nK、V：8 个 KV 头（GQA）→ [B,8,T,128]，写入 KV 缓存\nbf16 每 token 每层 KV = 2×8×128×2 = 4 KiB，36 层共 144 KiB',a:'04-inference-kv-cache.md',t:'长上下文的显存和带宽主要花在 KV 上。'},
 {n:'MLP ×36',s:'[B,T,4096] → [B,T,12288] → [B,T,4096]',d:'SwiGLU：gate/up [4096,12288]，down [12288,4096]；每层约 1.5 亿参数',a:'02-gpt-from-scratch.md',t:'参数的大头（约 2/3）。'},
 {n:'输出头',s:'[B,4096] → [B,151936]',d:'最后一个位置乘 W_lm [4096,151936] 得到 logits（8B 不与嵌入共享权重）',a:'04-inference-kv-cache.md',t:'每个词一个分数。'},
 {n:'采样',s:'[B,151936] → [B] int',d:'softmax(logits/τ) 后按概率抽一个 token',a:'04-inference-kv-cache.md',t:'抽出的 token 追加到输入，回到“词嵌入”做下一步 decode。'}];
var box=document.createElement('div');box.className='viz-title';box.textContent='默认选中“注意力 ×36”，切换 prefill/decode 看形状变化；点击任一阶段：Qwen3-8B 的张量形状（B=批大小，T=本步 token 数）';root.appendChild(box);
var ctl=document.createElement('div');ctl.className='viz-controls';
ctl.innerHTML='<label><input type="radio" name="v00m" value="p" checked> prefill（T=提示长度）</label><label><input type="radio" name="v00m" value="d"> decode（T=1）</label>';root.appendChild(ctl);
var NS='http://www.w3.org/2000/svg',svg=document.createElementNS(NS,'svg');svg.setAttribute('viewBox','0 0 410 195');svg.style.width='100%';svg.style.maxWidth='560px';root.appendChild(svg);
var out=document.createElement('div');out.className='viz-readout';root.appendChild(out);
var cur=3,mode='p',rects=[];
function mk(tag,at){var e=document.createElementNS(NS,tag);for(var k in at)e.setAttribute(k,at[k]);return e;}
S.forEach(function(st,i){var row=i<4?0:1,col=i<4?i:i-4,x=6+col*99,y=row?110:30,g=document.createElementNS(NS,'g');g.style.cursor='pointer';
 var r=mk('rect',{x:x,y:y,width:88,height:50,rx:6,stroke:'#4a7bd0'});
 var t=mk('text',{x:x+44,y:y+30,'text-anchor':'middle','font-size':'13'});t.textContent=st.n;
 g.appendChild(r);g.appendChild(t);g.onclick=function(){cur=i;draw();};svg.appendChild(g);rects.push(r);
 if(i<S.length-1&&i!==3)svg.appendChild(mk('line',{x1:x+88,x2:x+99,y1:y+25,y2:y+25,stroke:'#555'}));});
svg.appendChild(mk('path',{d:'M347 80 L347 97 L50 97 L50 110',fill:'none',stroke:'#555'}));
svg.appendChild(mk('path',{d:'M292 135 L400 135 L400 88 L248 88 L248 80',fill:'none',stroke:'#c8811a','stroke-dasharray':'4 3'}));
var bt=mk('text',{x:205,y:185,'text-anchor':'middle','font-size':'12',fill:'#c8811a'});bt.textContent='虚线：decode 循环，新 token 回到词嵌入';svg.appendChild(bt);
ctl.addEventListener('change',function(e){mode=e.target.value;draw();});
function draw(){rects.forEach(function(r,i){r.setAttribute('fill',i==cur?'#cfe0fb':'#fff');});
 var st=S[cur],sh=st.s,dd=st.d;if(mode==='d'){sh=sh.replace(/,T,/g,',1,').replace(/\[B,T\]/g,'[B,1]');dd=dd.replace(/,T,/g,',1,');}
 var extra=(cur==3)?(mode==='p'?'\nprefill：分数矩阵 [B,32,T,T]，T 个 token 两两计算，算力受限。':'\ndecode：q 只有 1 行，分数 [B,32,1,T_past+1]，要读全部历史 KV，带宽受限。'):'';
 out.innerHTML='';out.appendChild(document.createTextNode(st.n+'  '+sh+'\n'+dd+'\n'+st.t+extra+'\n'));
 var a=document.createElement('a');var slug=st.a.replace('.md','');a.href=(location.pathname.indexOf('/zh/')===0?'/zh':'')+'/llm-fundamentals/'+slug.replace(/^[0-9]+a?-/,'')+'/';a.textContent='→ 详见 '+slug;out.appendChild(a);}
draw();})();