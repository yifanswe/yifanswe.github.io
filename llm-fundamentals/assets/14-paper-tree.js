(function(){
var root=document.getElementById('viz-14-tree');if(!root)return;
var N={
 start:{q:'这篇论文需要重新训练（或继续预训练）模型吗？',o:[['需要：改了模型结构','arch'],['要更新权重，但结构不变（SFT、RL、蒸馏）','post'],['不需要：权重不动','free']]},
 post:{leaf:1,t:'后训练层',c:'对照：同一基座模型用主流后训练方法（SFT + GRPO 类 RL）的结果。\n要看：训练算力与 rollout 成本、在未参与训练的任务上是否退化。',l:'15-post-training-rl.md'},
 arch:{q:'改的是哪一部分？',o:[['注意力的计算方式（线性注意力、混合层、可训练稀疏）','archA'],['KV 的表示（GQA、MLA、压缩 token）','archKV']]},
 archA:{leaf:1,t:'模型结构层（需要训练）',c:'对照：同等训练 token 的全注意力模型，以及 2026 年的混合架构（Qwen3.8 GDN+QSA、Kimi Linear KDA+MLA、DeepSeek-V4 CSA/HCA）。\n要看：训练成本、长上下文真实任务（不只是大海捞针）、decode 时是否真的少读 KV。\n离生产：只有模型厂商能采用；你作为 infra 要准备对应 kernel 与缓存布局。',l:'13-linear-attention-hybrid.md'},
 archKV:{leaf:1,t:'KV 表示层（需要训练）',c:'对照：GQA/MLA、FP8 KV。\n要看：KV 字节/token、精度损失、与分页缓存/前缀缓存是否兼容。',l:'11-kv-compression.md'},
 free:{q:'它在哪里省？',o:[['减少要读/存的 KV（淘汰、选页、量化、下放到 CPU/SSD）','freeKV'],['同样的数学，更快的 kernel','kernel'],['调度、批处理、缓存复用','serve']]},
 freeKV:{q:'被丢掉/挪走的 KV 还能找回来吗？',o:[['不能：永久淘汰（H2O、SnapKV、StreamingLLM）','evict'],['能：放在别处，按需取回（Quest、ShadowKV、HorizonKV 的 NVMe 层）','offload']]},
 evict:{leaf:1,t:'训练无关的 KV 淘汰',c:'对照：全量 KV + FP8 KV + 前缀缓存的 vLLM/SGLang；同预算的 SnapKV/PyramidKV。\n陷阱：随机事实密集时必然丢信息；只报大海捞针。',l:'12-sparse-attention.md'},
 offload:{leaf:1,t:'训练无关的检索/下放',c:'对照：Quest、ShadowKV、RetrievalAttention、InfiniGen 这一类，而不只是淘汰法。\n要看：取回延迟（PCIe/NVMe 带宽）、批量增大后 I/O 是否成为瓶颈、端到端 TTFT/TPOT。',l:'12-sparse-attention.md'},
 kernel:{leaf:1,t:'kernel 层',c:'对照：FlashAttention-2/3、FlashInfer 在同一硬件同一精度。\n要看：是否达到硬件 roofline；是否锁定某种 GPU（Hopper、Metal）。',l:'06-flashattention.md'},
 serve:{leaf:1,t:'服务系统层',c:'对照：vLLM/SGLang 最新版本（连续批处理、PagedAttention、前缀缓存、分离式 prefill/decode）。\n要看：吞吐-延迟曲线、在真实请求分布下的 P99，而不是 batch=1。',l:'07-serving-systems.md'}};
var path=['start'];
function draw(){root.innerHTML='<div class="viz-title">论文定位决策树（点击选项；“返回”回到上一步）</div>';
 var crumbs=document.createElement('div');crumbs.className='viz-readout';crumbs.textContent='路径：'+path.map(function(k){return N[k].t||N[k].q;}).join(' → ');root.appendChild(crumbs);
 var n=N[path[path.length-1]],box=document.createElement('div');box.style.margin='10px 0';
 if(n.leaf){var h=document.createElement('p');h.innerHTML='<strong>'+n.t+'</strong>';box.appendChild(h);var p=document.createElement('div');p.className='viz-readout';p.textContent=n.c;box.appendChild(p);
  var a=document.createElement('a');a.href=(location.pathname.indexOf('/zh/')===0?'/zh':'')+'/llm-fundamentals/'+n.l.replace('.md','').replace(/^[0-9]+a?-/,'')+'/';a.textContent='→ 相关文章 '+n.l.replace('.md','');box.appendChild(a);}
 else{var q=document.createElement('p');q.innerHTML='<strong>'+n.q+'</strong>';box.appendChild(q);
  n.o.forEach(function(o){var b=document.createElement('button');b.textContent=o[0];b.style.display='block';b.style.margin='6px 0';b.style.textAlign='left';b.onclick=function(){path.push(o[1]);draw();};box.appendChild(b);});}
 root.appendChild(box);
 if(path.length>1){var bk=document.createElement('button');bk.textContent='返回';bk.onclick=function(){path.pop();draw();};root.appendChild(bk);
  var rs=document.createElement('button');rs.textContent='重新开始';rs.style.marginLeft='8px';rs.onclick=function(){path=['start'];draw();};root.appendChild(rs);}}
draw();})();