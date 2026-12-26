---
title: 性能分析、调试、显存排查与评测
desc: 训练/推理 infra 的日常排障手册：用 torch.profiler 读时间线、判断启动受限与通信重叠、算 MFU；显存账本与 OOM 排查；NaN/loss 尖峰与分布式 hang 定位；infra 改动的回归验证、模型评测与服务压测方法。
date: 2026/12/26
---

## 这一篇解决什么问题

前面各篇讲的是"系统应该怎么工作"。上线后你每天面对的是另一类问题：这一步为什么比估算慢一倍？为什么 OOM，显存去哪了？loss 为什么第 3 万步突然变 NaN？512 卡作业为什么卡住不动？换了一个 kernel，怎么证明模型输出没变？新模型到底比旧的好多少？

本篇给出每类问题的工具、读法和判断标准，全部配可在 Mac 上跑的演示（[`17_profiling.py`](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/17_profiling.py)），需要 NVIDIA GPU 的部分（nsys/ncu、NCCL）给出命令和读法。

**读完能做什么：** 拿到一份 profiler 时间线，说出这一步是 GPU 计算受限、CPU 发射受限还是通信受限；拿到 OOM 报错，按显存账本定位是权重、激活、KV 还是碎片；在 loss 变 NaN 后 10 分钟内定位到第一个出问题的层；给 infra 改动写一个"输出没变"的回归门禁；为一次模型/引擎升级设计评测和压测方案。

**预计用时：** 全篇约 5 小时（阅读 2.5 + 动手 2.5）；两周核心路线只读其中一部分，见 [00 篇路线图](00-overview.md)。

前置：[05 篇](05-gpu-performance-model.md)的 roofline 和启动开销，[03 篇](03-training.md)第 4 节的训练显存账本，[04 篇](04-inference-kv-cache.md)的 TTFT/TPOT。

## 1. 先估算，再测量

排查性能之前先有一个预期值，否则测出来的数无法判断好坏。估算方法都在前面：

- 一步的 FLOPs：训练约 $6N$ × token 数，推理前向约 $2N$ × token 数（$N$ 为参数量，MoE 即混合专家模型，每个 token 只经过少数几个专家 FFN，所以用每 token 实际参与计算的激活参数，见 [09 篇](09-mixture-of-experts.md)；FLOPs 估算见 [03 篇](03-training.md)）；
- 一步的字节：decode 约等于权重字节 + KV 字节（[05 篇](05-gpu-performance-model.md)）；
- 下界 = max(FLOPs / 峰值算力, 字节 / 带宽)。

**模型 FLOPs 利用率（Model FLOPs Utilization，MFU）** = 实测达到的 FLOP/s ÷ 硬件峰值。它只用"模型理论上必须做的"FLOPs，不算激活重计算之类的额外工作，所以能横向比较不同实现。训练 MFU 的定义和它怎么被并行方式拉低见 [08 篇第 12 节](08-distributed-training.md)；decode 的 MFU 很低是正常的，因为它带宽受限，这时应该看带宽利用率（实测字节/秒 ÷ 峰值带宽）。

`17_profiling.py` 对一个 27.3M 参数、6 层、宽度 512 的小 GPT 做 B=8、T=256 的 FP32 前向（M1，MPS）：

```
参数量 27.30 M，FP32 权重 104.2 MiB
forward 实测 71.3 ms/步，约 97.9 GFLOP，达到 1.37 TFLOP/s
```

M1 GPU 的 FP32 标称 2.6 TFLOPS（Apple 官方数字），所以 MFU ≈ 1.37 / 2.6 ≈ 53%；对照实测 FP16 matmul 峰值 2.34 TFLOPS（[05 篇第 6 节](05-gpu-performance-model.md)）约 59%。上面是机器空闲时连跑 3 次（72.9、71.3、70.9 ms）的中位数。同一脚本在机器有重负载时曾测到 273 ms/步、MFU 只有约 14%：步时先受机器状态影响，记录 MFU 时要同时记录负载，并多跑几次取中位数。剩下的差距在哪，接下来用 profiler 找。

## 2. torch.profiler：采样、读表、看时间线

最小用法：

```python
from torch.profiler import profile, ProfilerActivity, record_function
with torch.no_grad():
    for _ in range(3): model(idx)            # 预热：第一次调用含分配和 kernel 选择，不要计入
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        for i in range(5):
            with record_function(f"step{i}"):  # 自定义区间，会在时间线上显示为一段
                model(idx); torch.mps.synchronize()
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))
prof.export_chrome_trace("out/17_trace.json")  # 拖进 https://ui.perfetto.dev
```

在 CUDA 上把 `activities` 换成 `[ProfilerActivity.CPU, ProfilerActivity.CUDA]`，表里会多出 `Self CUDA` 列，时间线上多出 GPU 流（stream）的轨道。长时间训练任务用 `torch.profiler.schedule(skip_first=..., wait=..., warmup=..., active=..., repeat=...)` 只采其中几步，避免 trace 文件过大（PyTorch Profiler 官方教程）。

M1 上的真实输出（空闲时第 2 次运行，截取）：

```
                                  Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls  
                                 step0        20.36%      74.522ms        20.99%      76.803ms      76.803ms             1  
                                 step1        18.86%      69.006ms        19.60%      71.718ms      71.718ms             1  
                                 ...
                          aten::linear         3.05%      11.158ms         3.10%      11.336ms      90.686us           125  
aten::_scaled_dot_product_attention...         1.56%       5.705ms         1.58%       5.781ms     192.701us            30  
                            aten::gelu         0.68%       2.471ms         0.68%       2.471ms      82.376us            30  
                    aten::index_select         0.29%       1.052ms         0.30%       1.085ms     217.062us             5  
               aten::native_layer_norm         0.22%     797.481us         0.32%       1.173ms      18.048us            65  
Self CPU time total: 365.971ms
```

怎么读：

- **Self 和 Total。** Self 是这个算子自己花的时间；Total 含它调用的子算子。按 Self 排序找热点，按 Total 看调用树。
- **这张表在 MPS 上会"骗人"。** 5 步里所有 `aten::` 算子的 CPU 时间加起来约 24 ms（365.971 − 5 个 step 的 Self 之和 341.8），而每个 step 约 72 ms。原因：GPU 执行是异步的，CPU 只负责把 kernel 排进队列（每个 `aten::linear` 约 90 μs），真正的等待发生在 `torch.mps.synchronize()` 里，计入了 `step` 自己的 Self CPU。PyTorch 2.8 的 profiler 没有 MPS 设备活动（`ProfilerActivity` 只有 CPU/CUDA/XPU/MTIA/HPU/PrivateUse1），所以 Mac 上看不到 GPU 侧 kernel 时间；需要时用 `torch.mps.profiler.profile()` 产生 OS Signpost，再用 Xcode Instruments 看。
- **结论：** 3 次运行里 CPU 发射（`aten::` 部分）只占总 CPU 时间的 3–8%（中位数约 7%），其余都在等 GPU，这个工作负载是 GPU 受限的。MFU 约 53% 而不是更高，原因要到 GPU 侧（kernel 效率）找，不在 Python 开销。

**同一个陷阱在 CUDA 上也存在：** 只要代码里有 `.item()`、`.cpu()`、`print(tensor)`、按张量值做 Python 分支，CPU 就会在那里等 GPU 跑完，时间被记到这个看起来无害的调用上。

### 读时间线

用 <https://ui.perfetto.dev> 打开 `out/17_trace.json`（或 Chrome 的 `chrome://tracing`）。CUDA trace 的典型布局是：上面是 CPU 线程（Python 调用 → `aten::` 算子 → `cudaLaunchKernel`），下面是每个 GPU stream 上实际执行的 kernel。点击一个 `cudaLaunchKernel`，Perfetto 会画出一个箭头（flow event）指向它发射的 kernel。

要找的四种形状：

1. **GPU 轨道上 kernel 之间有空白（gap），而 CPU 轨道连续是发射调用**：CPU 发射受限（launch-bound）。常见于 decode、小模型、小批大小。解决：CUDA graph（整步录制后一次重放）、`torch.compile` 融合、增大批大小。
2. **GPU 空白对应 CPU 上的一段非 CUDA 调用**：数据加载、Python 逻辑、同步（`cudaStreamSynchronize`、`cudaMemcpy` D2H）。解决：去掉同步点，数据预取。
3. **计算 stream 和通信 stream（NCCL kernel，名字含 `ncclDevKernel`）在时间上重叠**：好。如果通信 kernel 在计算 kernel 结束之后才开始，并且计算 stream 在等，这是通信没被隐藏——看 [08 篇](08-distributed-training.md)的 FSDP 预取、DDP 梯度桶（bucket）大小、TP 通信重叠（FSDP：每张卡只存一份参数分片，用到某层时 all-gather 拼回整层，见 08 篇第 4 节；DDP：每卡一份完整模型，反向后 all-reduce 梯度，见第 3 节）。
4. **GPU 连续忙，但单个 kernel 比 roofline 估算慢很多**：kernel 本身的问题，交给 ncu（第 3 节）。

<div class="viz" id="prof-timeline"></div>
<script src="/llm-fundamentals/assets/17-timeline.js"></script>

试一试：默认 30 个 kernel、每个 GPU 10 μs、每次发射 20 μs，预测一步耗时和 GPU 利用率；再勾上 CUDA graph 看变化。（预期：610 μs、49%，CPU 发射受限；开 CUDA graph 后 310 μs、97%。把 GPU 耗时拖到 100 μs，不开 graph 也有 99%——kernel 够大时发射开销被隐藏。）

`17_profiling.py` 第 2 部分在 M1 上实测了这个效应：同样 2^20 个元素做加法，拆成 1024 次小 kernel 与 1 次大 kernel：

```
many_small    6.348 ms
one_big       0.240 ms
```

计算量相同，慢约 26 倍，差额就是 1024 次发射，平均每次约 6 μs。（空闲时 3 次运行 many_small 为 5.7、6.3、10.1 ms，上面取中位数；重负载下曾测到 23 ms。）

## 3. Nsight Systems 与 Nsight Compute

在 NVIDIA GPU 上，torch.profiler 之外还有两个 NVIDIA 工具，分工不同：

- **Nsight Systems（`nsys`）：** 全系统时间线，包括 CPU 线程、CUDA API、所有 kernel、内存拷贝、NCCL、NVTX 标记。开销低，能采整个训练步或一次服务请求。典型命令：`nsys profile -t cuda,nvtx,osrt -o step python train.py`，用 Nsight Systems GUI 打开 `.nsys-rep`。在代码里用 `torch.cuda.nvtx.range_push("forward")` / `range_pop()` 标区间。
- **Nsight Compute（`ncu`）：** 对单个 kernel 做细粒度分析：实际 DRAM 带宽、SM 利用率、Tensor Core 利用率、占用率（occupancy）、各级缓存命中率，并能直接给出该 kernel 在 roofline 上的位置。开销很大（每个 kernel 会重放多次），只对选定的几个 kernel 用，例如 `ncu --kernel-name regex:gemm --launch-count 5 python bench.py`。

流程：先 nsys 找到哪一段慢、慢在哪类 kernel，再 ncu 看那个 kernel 离 roofline 多远。

<div class="callout todo"><strong>TODO（需要 NVIDIA GPU）：</strong>用 nsys 采 vLLM 一步 decode（关/开 CUDA graph），截图标出 kernel 间的 gap；用 ncu 对一个 FP8 GEMM 和一个 FlashAttention kernel 读出 DRAM 吞吐与 Tensor Core 利用率，并画到 H100 的 roofline 上；用 nsys 看 FSDP 一步训练中 all-gather/reduce-scatter 与计算的重叠。</div>

## 4. 显存账本与 OOM 排查

OOM（Out Of Memory）排查的第一步永远是先按账本算一遍应该用多少，再看实际用了多少：

| 项 | 训练 | 推理 |
|---|---|---|
| 权重 | $N \times b$ | $N \times b$（量化见 [16 篇](16-quantization.md)） |
| 梯度 + 优化器状态 | AdamW 混合精度约 $N \times 16$ 字节（[03 篇](03-training.md)），ZeRO/FSDP（把这些状态切成分片、每卡只存 1/卡数，见 [08 篇第 4 节](08-distributed-training.md)）按卡数切分 | 无 |
| 激活 | 随批大小 × 序列长度线性增长，重计算可降 | 只有当前一步的，很小 |
| KV 缓存 | 无 | 每 token $L_{\text{attn}} \times 2 \times H_{kv} \times d_h \times b$（[04 篇](04-inference-kv-cache.md#kv-bytes-per-token)）× 并发 token 数 |
| 框架/通信缓冲 | NCCL 缓冲、CUDA 上下文（每卡数百 MB） | CUDA graph 池、采样缓冲 |
| 碎片 | 分配器缓存里空闲但无法拼成大块的显存 | 同左 |

`17_profiling.py` 第 3 部分在 MPS 上对账：

```
模型加载后：current_allocated 108.2 MiB，driver_allocated 1050.7 MiB
forward 后保留 logits：current_allocated 172.2 MiB（+64.0）；logits [8,256,8192] FP32 手算 64.0 MiB
释放后：current_allocated 108.2 MiB
```

108.2 MiB 对应 104.2 MiB 的权重加少量缓冲；保留 logits 多出的 64.0 MiB 与手算 $8 \times 256 \times 8192 \times 4$ 字节完全一致。`driver_allocated` 约 1 GiB，是 Metal 驱动为这个进程预留的总量，包括分配器缓存。这就是 CUDA 上 `memory_allocated`（张量实际占用）和 `memory_reserved`（分配器从驱动拿到的总量）的区别。

### CUDA 上的工具

- **`torch.cuda.memory_summary()`：** 打印分配器的统计，包括已分配、已保留、活跃/非活跃的块、各大小区间的分配次数。`reserved` 远大于 `allocated` 并且非活跃的拆分块（inactive split）很多，说明碎片严重。
- **显存快照（memory snapshot）：** 记录每次分配/释放的调用栈，事后可视化。

  ```python
  torch.cuda.memory._record_memory_history()      # 开始记录（带调用栈）
  run_your_code()
  torch.cuda.memory._dump_snapshot("my_snapshot.pickle")
  ```

  把 pickle 拖到 <https://pytorch.org/memory_viz>，能看到随时间堆叠的每块显存和它的分配位置。用它回答"峰值时刻是谁占着显存"。（PyTorch 文档 *Understanding CUDA Memory Usage*。）
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`：** 默认的缓存分配器按每次分配的大小创建段（segment），当分配大小每步变化（例如批大小或序列长度在变）时，段的尾部会留下许多碎片。打开 `expandable_segments` 后，分配器先建一个段，需要时再扩展它，减少碎片。PyTorch 文档把它标为实验性、默认关闭。另一个相关选项 `max_split_size_mb` 被文档称为"最后手段"。

### OOM 排查顺序

1. 报错里会给出"试图分配多少、总容量、已分配、已保留"。先判断是**真不够**（已分配接近总容量）还是**碎片**（已保留减已分配很大）。
2. 真不够：按账本找大头。训练：降微批大小（用梯度累积补）、开激活重计算、用 FSDP/ZeRO 切优化器状态。推理：vLLM 用 `gpu_memory_utilization` 控制 KV 池占比，降 `max_num_seqs` 或 `max_model_len`，或用 FP8 KV。
3. 碎片：开 `expandable_segments`；固定形状（padding 到固定长度的几档）。
4. 只在某一步 OOM：看那一步的输入是不是特别长（数据里的长尾样本），或者那一步是不是在做评估/保存检查点（额外缓冲）。
5. 显存随步数缓慢上涨：泄漏。最常见的是把带计算图的张量存进 Python 列表（例如 `losses.append(loss)` 而不是 `loss.item()`），导致整张计算图无法释放。用两个时刻的 snapshot 对比找增长的分配点。

## 5. NaN 与 loss 尖峰

loss 变 NaN 或突然跳升（尖峰，spike）时，要回答三个问题：从哪一步开始、哪一层先出问题、是数据还是数值。

**第一层出问题的地方：** 给每个模块挂 forward hook，记录输出的最大绝对值和是否有限。`17_profiling.py` 第 4 部分人为把第 3 个块 `fc1` 的一行权重放大 $10^{38}$（模拟一次坏的更新），然后跑一次前向：

```python
def hook(name):
    def f(mod, inp, out):
        stats.append((name, out.float().abs().amax().item(), bool(torch.isfinite(out).all())))
    return f
hs = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
      if isinstance(m, (nn.Linear, nn.LayerNorm, Block))]
```

真实输出：

```
blocks.2.fc2     max|x|= 7.007e-01 finite=True
blocks.2         max|x|= 4.492e+00 finite=True
blocks.3.ln1     max|x|= 4.105e+00 finite=True
blocks.3.qkv     max|x|= 2.789e+00 finite=True
blocks.3.proj    max|x|= 9.784e-01 finite=True
blocks.3.ln2     max|x|= 4.098e+00 finite=True
blocks.3.fc1     max|x|= 1.684e+38 finite=True
blocks.3.fc2     max|x|= 3.719e+36 finite=True
blocks.3         max|x|= 3.719e+36 finite=True
第一个异常模块： blocks.3.fc1
```

注意 FP32 下 1.7e38 还是"有限"的，只检查 `isfinite` 会漏掉；所以同时看最大值，设一个阈值（正常激活在 1e0–1e1 量级）。BF16 最大约 3.4e38、FP16 最大 65504，FP16 下这里早就是 inf 了。

**反向里出 NaN：** 用 `torch.autograd.detect_anomaly()` 包住前向和反向，它会在第一个产生 NaN 的反向函数处抛异常，并打印该操作在前向中的调用栈（见练习 3）。它会显著拖慢运行，只用于复现。

**生产训练里的做法：**

- 每步记录 loss、全局梯度范数（gradient norm）、各层梯度范数和参数范数，存到监控系统。尖峰之前梯度范数通常先上升。
- 梯度裁剪（[03 篇](03-training.md)）防止单步把权重推飞；检测到 loss/梯度范数超过移动平均若干倍时跳过这一步。
- 尖峰可复现时先怀疑数据：记录每步的样本 ID，把出问题那一步的批次单独喂给出事前的检查点。
- 怀疑硬件（单卡静默数据错误）时，用同一检查点同一批次在另一组卡上重跑，比较 loss 是否逐位一致。

## 6. 分布式作业卡住（hang）

先说两个词：rank 是分布式作业里每个进程的编号（通常一卡一个）；集合通信（collective）是所有 rank 必须一起调用才能完成的操作，例如 all-reduce（每个 rank 拿到所有 rank 张量之和），定义见 [08 篇第 2 节](08-distributed-training.md)。多卡作业卡住的典型原因：某个 rank 少调用或多调用了一次集合通信（例如只在 rank 0 上走了某个分支），或者调用顺序不同，或者某张卡/某条链路挂了。所有其他 rank 会在下一个集合通信里一直等。

排查工具：

1. **NCCL 超时：** `torch.distributed.init_process_group(..., timeout=datetime.timedelta(minutes=10))`。超时后进程组会报错退出，而不是永远挂着。
2. **`NCCL_DEBUG=INFO`：** 打印 NCCL 初始化、拓扑、选用的通信算法和传输方式（NVLink/IB/Socket）。用来确认通信走的是预期的链路（NVIDIA NCCL 环境变量文档）。
3. **Flight Recorder：** PyTorch 在每个 rank 上用环形缓冲记录最近的集合通信。设 `TORCH_NCCL_TRACE_BUFFER_SIZE=2000`、`TORCH_NCCL_DUMP_ON_TIMEOUT=true`、`TORCH_FR_DUMP_TEMP_FILE=<路径前缀>`，超时时每个 rank 写一份文件（这三个变量与 [08 篇](08-distributed-training.md)的通信环境变量表一致；`TORCH_NCCL_ASYNC_ERROR_HANDLING` 管的是检测到 NCCL 错误/超时后怎么中止进程，属于错误处理，不是 Flight Recorder 的开关）；用 `torchfrtrace`（或仓库里的 `fr_trace.py`）分析，它会指出哪个 rank 的哪次集合通信和其他 rank 对不上（PyTorch Flight Recorder 教程）。
4. **`py-spy dump --pid <PID>`：** 打印 Python 进程每个线程当前的调用栈，不需要停进程。在每个 rank 上执行一次，看谁停在不一样的地方。

规律：大多数 rank 停在同一个 all-reduce，一个 rank 停在别处 → 那个 rank 的代码路径不同（条件分支、数据长度不同导致循环次数不同）。所有 rank 都停在同一个集合通信 → 怀疑硬件/网络，看 `NCCL_DEBUG` 日志和系统日志里的 Xid 错误。

## 7. infra 改动的回归验证

换 kernel、换并行方式、换量化、升级引擎版本之后，要证明"模型行为没变"，或者变化在可接受范围内。按从严到宽的顺序：

1. **逐位一致（bitwise）：** 同一输入、同一硬件、同一代码路径两次运行，输出应逐位相同（`torch.equal`）。`17_profiling.py` 在 MPS 上 FP32 两次前向逐位相同（输出 `True`）。如果不同，说明有非确定性来源：原子加法的归约顺序、不同批大小选到不同 kernel、连续批处理中同一请求与不同请求拼批。vLLM/SGLang 中同一请求单独跑和混在批里跑，logits 通常不会逐位一致。
2. **logits 接近：** 比较最大绝对差和逐位置 KL 散度 $\mathrm{KL}(p_{\text{旧}} \| p_{\text{新}})$。
3. **贪心生成一致率：** 同一组提示词用贪心解码各生成 N 个 token，比较逐 token 一致率和首次分叉位置。
4. **固定评测集上的分数：** 见第 8 节。

`17_profiling.py` 第 5 部分把同一份权重分别用 FP32 和 BF16 跑，模拟"换精度"这类 infra 改动：

```
logits 最大绝对差 0.0226；逐位置 KL 均值 8.61e-06，最大 1.20e-05
teacher-forcing 下 argmax 一致率 95.70%
贪心生成 32 token：逐 token 一致率 32.0%，每条首次分叉位置 [25, 0, 5, 11]
FP32 两次运行是否逐位相同： True
```

KL 只有 1e-5 量级，但贪心生成从第 0–25 个 token 就分叉了。原因：这是随机初始化的模型，logits 很平，top-1 和 top-2 只差一点，微小数值差就能改变 argmax；一旦某一步选了不同 token，后面的上下文就完全不同，所以"一致率"对首次分叉之后的部分没有意义。训练好的模型输出分布更尖，一致率会高得多，但长生成最终分叉仍是正常现象。实际门禁：

- 主指标用**teacher-forcing 下**（每个位置都喂相同的前缀）的 KL 和 top-1 一致率，它不受分叉累积影响；
- 贪心生成看"首次分叉位置的分布"，并检查分叉处 top-1 与 top-2 的概率差是否本来就很小；
- 设阈值时先测"同一实现在不同批大小下的波动"作为噪声基线，改动引入的差异要显著大于噪声才算回归。

## 8. 评测基础

### 困惑度与基准测试

- **困惑度（Perplexity，PPL）：** $\exp$(验证集上每 token 平均交叉熵)。便宜、稳定，适合比较同一分词器下的预训练检查点。不能跨分词器比较（token 切法不同，"每 token"不是同一个单位），也不能反映指令遵循、推理、长上下文等能力。
- **基准测试（benchmark）：** 选择题（MMLU 类，用对各选项的对数概率打分或让模型生成答案）、生成题（GSM8K、HumanEval，抽取答案或运行单元测试）、长上下文（RULER）。
- **lm-evaluation-harness：** EleutherAI 的统一评测框架，同一套任务定义可以跑 Hugging Face 模型或 vLLM 后端。基本用法：`lm_eval --model hf --model_args pretrained=<模型> --tasks hellaswag --device cuda:0 --batch_size 8`。

### 会让分数失真的因素

- **数据污染（contamination）：** 基准题目出现在训练数据里，分数虚高。检查方法：在训练语料里做 n-gram 重叠检测；用题目改写版或发布日期晚于训练截止日的新题对比；看模型能否逐字补全题目。
- **提示词格式与少样本数：** 同一模型换一个模板、0-shot 改 5-shot，分数可差几个百分点。比较两个模型必须用同一份评测配置。
- **采样参数：** 温度 $\tau$、top-p 会改变生成题的分数和方差。$\tau > 0$ 时同一题多次采样结果不同，应报告多次采样的平均（或 pass@k）及其标准误；$\tau = 0$（贪心）可复现但可能低估推理模型。推理模型通常有官方推荐的采样参数，按推荐值评测。
- **统计噪声：** 一个 1,000 题、正确率约 50% 的基准，标准误约 $\sqrt{0.5 \times 0.5 / 1000} \approx 1.6\%$。差 1 个百分点在这里不显著。

### infra 团队的评测职责

infra 改动通常不需要跑完整排行榜，而是维护一个**固定评测集**：固定的提示词、固定的采样参数和随机种子、固定的引擎版本作为基线，再加上第 7 节的 KL 门禁。量化（[16 篇](16-quantization.md)）、新 kernel、新并行方式上线前都跑一遍。

## 9. 服务压测方法

推理服务的压测关心延迟分布和在延迟约束下的吞吐，而不只是峰值吞吐。

**指标**（定义见 [04 篇](04-inference-kv-cache.md)）：首 token 延迟（Time To First Token，TTFT）、每输出 token 时间（Time Per Output Token，TPOT）、token 间延迟（Inter-Token Latency，ITL）、端到端延迟（E2EL）、吞吐（请求/秒、输出 token/秒）。看 P50/P90/P99，不只看平均。

**SLO 与 goodput：** 先定服务等级目标（Service Level Objective，SLO），例如 "TTFT P99 < 2 s 且 TPOT P99 < 50 ms"，然后测满足 SLO 的请求占比和对应吞吐（goodput）。吞吐翻倍但 P99 TPOT 超标的配置不能上线。

**vLLM 的压测工具 `vllm bench serve`**（vLLM 文档）：

```bash
vllm bench serve --model <模型> \
  --dataset-name sharegpt --num-prompts 1000 \
  --request-rate 8 --max-concurrency 64 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --goodput ttft:2000 tpot:50
```

- `--request-rate`：每秒发起的请求数（`inf` 表示一次全部发出）；`--max-concurrency` 限制同时在跑的请求数。前者模拟开放式到达（open loop），后者模拟有上游并发上限的系统。
- `--dataset-name`：`sharegpt`（真实对话长度分布）、`random`（固定输入/输出长度）等。合成固定长度负载和真实对话负载得到的结论可能相反：Qwen4 部署分析（arXiv 2612.17856）发现 MTP 在对话负载上有帮助、在固定长度负载下反而降低吞吐。
- `--goodput`：按 "指标:毫秒" 给出 SLO，报告满足 SLO 的吞吐。

**方法要点：** 扫请求速率（例如 1、2、4、8、16…），画出"请求速率 → P99 TTFT / TPOT / goodput"曲线，找到 SLO 被打破的拐点，这才是这个配置的容量；每个点跑足够长时间，丢掉预热阶段；客户端和服务端分开机器，确认客户端本身不是瓶颈；固定随机种子和数据集，保证两次压测可比。

<div class="callout prod"><strong>生产中怎么做：</strong>
<ul>
<li><strong>持续采样，不是出事才采：</strong>训练任务定期（例如每几千步）用 <code>torch.profiler.schedule</code> 采几步 trace 存档，MFU（第 1 节）、步时、各 rank 步时差异进监控；某个 rank 持续慢是坏卡或慢链路的早期信号。</li>
<li><strong>训练数值监控：</strong>每步记录 loss、全局梯度范数、逐层参数/梯度范数，尖峰自动报警并保存那一步的批次 ID。</li>
<li><strong>分布式：</strong>所有生产作业设 NCCL 超时并开启 Flight Recorder，超时自动转储，再由调度系统重启到最近检查点（检查点与容错见 <a href="/llm-fundamentals/distributed-training/">08 篇</a>）。</li>
<li><strong>推理引擎发布门禁：</strong>新版本引擎或新 kernel 先过 logits KL / 一致率门禁，再跑固定评测集，最后用 <code>vllm bench serve</code> 在真实流量回放上测 goodput。</li>
<li><strong>部署论文的复现性：</strong>2612.17856 这类部署研究把引擎版本、启动参数和负载脚本全部公开；自己的压测报告也应附上这些，否则数字不可比。</li>
</ul></div>

## 读论文时怎么定位

性能、系统类论文的实验部分，按本篇的方法检查：

1. **它的基线测得对不对？** 基线有没有开 CUDA graph、FlashAttention、合理的批大小？基线的 MFU 或带宽利用率是多少？基线只有峰值 20% 时，"快 3 倍"不说明新方法好。
2. **它报告的是什么延迟？** 平均还是 P99？固定长度合成负载还是真实对话分布？是在 SLO 约束下的 goodput 还是不受约束的峰值吞吐？
3. **它怎么证明精度没变？** 只有 PPL？有没有下游任务？有没有和噪声基线比较？
4. **它能复现吗？** 引擎版本、启动参数、硬件、负载脚本是否公开。

## 动手练习

**练习 1：用你自己测的步时算 MFU。** 在自己机器上连跑 3 次 `17_profiling.py`，取 `forward 实测 … ms/步` 的中位数 $t$，用 MFU $= 97.9\text{ GFLOP} / t / \text{峰值}$ 计算（M1 GPU 的 FP32 标称 2.6 TFLOPS；别的芯片查官方数字），同时用 `uptime` 记下负载。再手算验证 97.9 GFLOP 这个数。**预期：** 本文机器空闲时 3 次为 72.9、71.3、70.9 ms，中位数 71.3 ms，MFU ≈ 53%；重负载时曾测到 273 ms、约 14%。你的数取决于芯片和负载，关键是方法：多次取中位数、注明负载、分母用同一精度的峰值。FLOPs 中线性层约占 97%。

<details markdown="1"><summary>参考解答</summary>

以本文中位数为例：97.9e9 / 0.0713 s = 1.37 TFLOP/s，1.37 / 2.6 ≈ 53%。换成你的 $t$ 代入即可；如果 3 次相差超过 10%，先查后台负载再重测。

FLOPs：非嵌入参数 $N' = 27.30\text{M} - 8192 \times 512 = 23.11\text{M}$（含输出头，嵌入查表不算乘法），线性层 $2 \times N' \times B \times T = 2 \times 23.11\text{M} \times 2048 \approx 94.7$ GFLOP（这里 $B=8$ 是批大小）；因果注意力每层 $QK^\top$ 和 $PV$ 各 $2T^2D$，因果减半，共 $2 \times B \times L \times T^2 \times D = 2 \times 8 \times 6 \times 65536 \times 512 \approx 3.2$ GFLOP。合计约 97.9 GFLOP，线性层占 97%。

</details>

**练习 2：读交互图。** 在第 2 节的时间线图里，设 30 个 kernel、每次发射 20 μs，GPU 耗时从 2 μs 往上调，找出 GPU 利用率超过 90% 的最小 GPU 耗时。**预期：**（按图的模型精确计算）19 μs（图上显示 619 μs、92%）；18 μs 时为 618 μs、87%。

<details markdown="1"><summary>参考解答</summary>

模型：CPU 每 20 μs 发一个 kernel，GPU 在 kernel 发出后才能开始。$g < c$ 时 GPU 每个 kernel 都要等发射，一步 ≈ $30c + g$，利用率 $= 30g / (30c + g)$；$g = 18$ 时 $540/618 = 87\%$，$g = 19$ 时 $570/619 = 92\%$。$g \ge c$ 时 GPU 一直排队有活，一步 ≈ $c + 30g$，利用率 $\ge 30g/(20+30g) \approx 97\%$ 以上。所以最小值是 19 μs。结论：kernel 执行时间低于发射开销时，GPU 利用率由 CPU 决定；这正是 decode 小批大小下要用 CUDA graph 的原因。

</details>

**练习 3：反向 NaN 定位。** 写一个小网络，在损失里对可能为负的输出开根号，先不开 anomaly 检测看梯度，再用 `torch.autograd.detect_anomaly()` 定位。**预期：**不开时 loss 为 nan，4 个参数的梯度全部含 NaN，看不出来源；开启后报错 `Function 'SqrtBackward0' returned nan values in its 0th output.`，并打印 `torch.sqrt(y)` 所在的源代码行。

<details markdown="1"><summary>参考解答</summary>

代码：[solutions/17_ex3.py](https://github.com/Folobe26/yifanswe.github.io/blob/master/llm-fundamentals/code/solutions/17_ex3.py)。真实输出（除警告中的调用栈外）：

```
loss = nan | 有 NaN 梯度的参数： ['0.weight', '0.bias', '2.weight', '2.bias']
detect_anomaly 报错： Function 'SqrtBackward0' returned nan values in its 0th output.
```

警告里的 forward 调用栈指向 `return torch.sqrt(y).sum()` 这一行。NaN 一旦出现在反向中，会通过链式法则传给所有上游参数，所以"哪些参数梯度是 NaN"不能用来定位。

</details>

**练习 4：换一种低精度再比。** 把 `17_profiling.py` 第 5 部分的 `torch.bfloat16` 改成 `torch.float16` 重跑，对比 KL 和贪心一致率。**预期：**KL 均值降到约 1e-7（BF16 为 8.6e-6），本机 32 个 token 贪心生成全部一致（100%，BF16 为 32%）。解释原因。

<details markdown="1"><summary>参考解答</summary>

本机真实输出：

```
logits 最大绝对差 0.0030；逐位置 KL 均值 1.18e-07，最大 9.40e-07
teacher-forcing 下 argmax 一致率 98.83%
贪心生成 32 token：逐 token 一致率 100.0%，每条首次分叉位置 [None, None, None, None]
```

FP16 有 10 位尾数，BF16 只有 7 位，相对舍入误差小 8 倍；这个小模型的激活远小于 FP16 的上限 65504，FP16 的范围劣势用不上。logits 误差从 0.023 降到 0.003，KL 降约 70 倍，贪心路径就不再分叉。teacher-forcing 一致率仍不是 100%，说明某些位置 top-1/top-2 几乎并列——即使没出现分叉，也不能断定数值完全等价。训练用 BF16 是为了范围（梯度、大激活不溢出），不是为了精度（见 03 篇）。

</details>

## 自检：你现在应该能

- 给定模型参数量、批大小、序列长度和实测步时，算出 MFU；并说出 decode 阶段应改看带宽利用率。
- 看一张 profiler 时间线，指出 CPU 发射受限、同步等待、通信未重叠三种形状各长什么样，以及各自的解决办法（CUDA graph/融合、去掉同步点、预取/重叠）。
- 解释 `memory_allocated` 与 `memory_reserved` 的区别，以及什么情况下打开 `expandable_segments`。
- 用 forward hook 定位第一个数值异常的层，并说明为什么只检查 `isfinite` 不够。
- 为一次 kernel 替换设计回归门禁：说出为什么主指标用 teacher-forcing KL 而不是贪心生成一致率。

## 延伸阅读

- PyTorch Profiler 教程：<https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html>
- Perfetto UI：<https://ui.perfetto.dev>
- PyTorch，*Understanding CUDA Memory Usage*（显存快照）：<https://docs.pytorch.org/docs/stable/torch_cuda_memory.html>
- PyTorch CUDA 语义 · 内存管理（`PYTORCH_CUDA_ALLOC_CONF`、`expandable_segments`）：<https://docs.pytorch.org/docs/stable/notes/cuda.html>
- PyTorch Flight Recorder 教程：<https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html>
- NVIDIA NCCL 环境变量：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- py-spy：<https://github.com/benfred/py-spy>
- EleutherAI lm-evaluation-harness：<https://github.com/EleutherAI/lm-evaluation-harness>
- vLLM `vllm bench serve` 文档：<https://docs.vllm.ai/en/latest/cli/bench/serve.html>
- *Qwen4-35B-A3B on One H100*，arXiv 2612.17856：<https://arxiv.org/abs/2612.17856>
