# 里程碑计划 · 0.6B reranker 的 Nsight 硬件剖析与 CUDA Graph 断链攻克

在 RTX 5080 上追踪 Qwen3-Reranker-0.6B 的 ToolRet 请求，**量化当前 llama.cpp 构建中 GPU 等主机的精确毫秒数、找出 CUDA Graph 未稳态复用的根因，并验证可复用 Graph / Shape Bucketing 能收回多少端到端延迟**；以 Nsight Compute 补齐已有 FA 补丁（`0003`/`0004`）的硬件级证据链；“追平默认 vLLM”作为挑战目标而非前置假设。原有双模型 Agent 基准（[tool-agent-plan.md](tool-agent-plan.md)）保留作引擎改动后的应用侧验证。

## 起点与已核实的基线事实

1. **总体对照与 4B 口径澄清**（[已记录的对照](report.md#43-against-vllm)）：
   - 0.6B held-out：N=1 P50 补丁版 **14.5 ms** vs vLLM **6.0 ms**（P95 32.8 vs 14.9 ms）；N=32 P50 **79.5 ms** vs **39.5 ms**（P95 138.5 vs 49.6 ms）。
   - 4B N=32 的“反超 vLLM 21%”指**吞吐**（P95 519.1 vs 625.3 ms），P50 为 llama.cpp 266.9 ms vs vLLM 256.7 ms，且混合了 Q8_0 与 bf16 权重差异。
2. **N=32 的 40 ms 差距集中在 `apibank`，且混入了跨轮次整条 Prompt 的 APC 命中**：
   - 核对 [ab-all-vllm.json](../results/ab-holdout/ab-all-vllm.json) 与 [vllm-noapc-stock-vllm-noapc.json](../results/configs/vllm-noapc-stock-vllm-noapc.json)：
     - **`N=32 / metatool`**：补丁版 P50 **32.5 ms**（P95 41.4 ms）**已快于默认开启 APC 的 vLLM**（P50 38.4 ms，P95 49.1 ms）；`N=8 / metatool` 为 16.6 vs 17.2 ms。
     - **`N=32 / apibank`**：补丁版 **129.8 ms** vs vLLM 默认 **41.4 ms**；关闭 APC 后 vLLM 升至 **143.1 ms**（慢于补丁版）。
   - [rerank_bench.py](../scripts/rerank_bench.py) 在 1 轮 warmup + 5 轮测量中重复发送同一批 20 条 query 与候选文档，使 vLLM（`--gpu-memory-utilization 0.8`）跨轮缓存了整条 `(query + doc)`。即便在 **`N=1 / apibank`**，开/关 APC 也造成 **2.77 ms** 差值（6.03 vs 8.80 ms）。剥离跨轮 APC 后，N=1 的真实差距为 **4.5–6.5 ms**（`metatool` 13.0 vs 6.46 ms；`apibank` 13.3 vs 8.80 ms，见 [n1-only.txt](../results/ab-holdout/n1-only.txt)）。
   - 同时，`N=32 / apibank` 在补丁版里变慢，还叠加了 [0001 补丁](../patches/0001-server-rerank-shared-prefix.patch) 跨 2048-token ubatch 溢出重算 prefix 与多轮 `llama_decode` 的开销。
3. **N=1 存在显著双峰长尾**：
   - 在 [all.jsonl](../results/ab-holdout/runs/all.jsonl) 中，N=1 分位数为 min **9.5** / P25 **12.0** / P50 **14.4** / P90 **31.5** / P95 **32.8 ms**（同一条 query 跨轮在 9.5–44.9 ms 波动）；[vllm.jsonl](../results/ab-holdout/runs/vllm.jsonl) 中同样存在 min **5.0** / P50 **6.0** / P90 **13.3** / P95 **14.9 ms** 的跃升。必须在 Phase 1 定位该 15–20 ms 尖刺（GPU P-state 降频、WSL2/WDDM 调度批处理，或服务端停顿），避免噪声淹没后续收益。
4. **`ggml-cuda` 已有 Graph 机制，断链需定位到具体请求与字段**：
   - 旧版开发实验的 Nsight SQLite 记录显示，旧 stock 与 patch5 的 N=32 整段 trace 分别出现 106 和 70 次 `cudaGraphLaunch`，旧日志也记录过一次 warmup 完成与一次 reset；这些全进程计数不能代表当前四补丁构建在稳态请求中的复用率。
   - 固定基线 `b94959a` 的 [ggml-cuda.cu](https://github.com/ggml-org/llama.cpp/blob/b94959a64d011915d77a5381c7d4846dcda99530/ggml/src/ggml-cuda/ggml-cuda.cu#L3345) 以首节点指针（`cgraph->nodes[0]`）作为图缓存 key（单图缓冲区仅存一份 Graph 状态），且要求连续 2 次调用所有比较项（节点数、张量尺寸 `ne`、stride `nb`、数据指针 `data`、`op_params`）不变才完成 warmup，否则触发 `warmup reset`。
   - vLLM 两份 0.6B 服务日志均显示 pooling 路径采用 `PIECEWISE` 并完成 51 个捕获规格，逐请求实际重放率待测。
   - 当前机器已定位到 Nsight Systems 2026.6.1；WSL2 下 Nsight Compute 硬件计数器访问尚待实测。

---

## Phase 0 · 环境与工具链冒烟（0.5 天）

1. **验证 `nsys` 采集参数（WSL2）**：
   - 验证 `nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --trace-fork-before-exec=true`（WSL2 下先确认 CPU sampling 是否受限，不可用则显式关闭；`--trace-fork-before-exec=true` 为覆盖 vLLM V1 子进程 worker 所必需）。
   - 验证 `--cuda-graph-trace=node` 与 `--cuda-graph-trace=graph` 均可正常导出 SQLite（`nsys export --type=sqlite`）。
2. **打通 WSL2 `ncu` 硬件计数器权限**：
   - 若遇 `ERR_NVGPUCTRPERM`，在 **Windows 宿主机 NVIDIA Control Panel → Desktop → Enable Developer Settings → Developer → Manage GPU Performance Counters → Allow access to all users** 开启权限后执行 `wsl --shutdown` 重启 WSL2。
   - 用 `test-backend-ops` 单个 FA 用例跑 `--set basic --launch-count 3` 冒烟，确认可采集硬件计数器，并记录 `--clock-control`（WDDM 下 `base` 或 `none`）与 `--replay-mode`（`kernel` / `application`）配置。
3. **准备固定基线 `b94959a` 的诊断与对照构建**：
   - 准备 3 套 `test-backend-ops`：`stock`（仅含 0003 测试用例）、`p0003`、`all (0001–0004)`，用于 `ncu` 剥离 0003 与 0004 各自贡献。
   - 准备带轻量 NVTX 区间标记（请求起止 + 每次 `llama_decode`/ubatch 起止）的诊断版 `llama-server`，并用无 profiler 短跑验证 NVTX 开销 `< 0.1 ms`。

---

## Phase 1 · 硬件级 Profiling 与 0.6B 延迟归因（1.5–2 天）

### 1.1 `nsys` 双框架端到端时间线拆解与因果消融

1. **受控输入集（仅用 dev 集，严禁碰 holdout）**：
   - **N=1 固定形状**：等 token 长度、不同文本的连续请求，彻底区分**形状复用**与**前缀缓存命中**。
   - **N=1 交错形状**：2–4 种真实长度交替发送，观察是否触发 `warmup reset`。
   - **N=32 三工况对照**（覆盖 `metatool` 与 `apibank`）：
     - **Cold-All**：每条请求注入唯一前缀，彻底屏蔽跨请求缓存；
     - **Same-Query / Cold-Doc**：同一 query + 未见过文档（贴近生产重排，允许 llama.cpp 0001 与 vLLM 请求内共享 query）；
     - **Hot-Round**：复现现有 [rerank_bench.py](../scripts/rerank_bench.py) 多轮行为，量化跨轮整句 APC 占比。
2. **变量隔离对照矩阵（明确标注 Q8_0 vs bf16）**：
   - `llama.cpp (all, Q8_0)`：默认（Graph ON） vs `GGML_CUDA_DISABLE_GRAPHS=1`（Graph OFF），计时场次关闭 debug 日志。
   - `vLLM 0.34.0 (bf16)`：`APC ON + Graph ON`（默认 PIECEWISE） vs `APC OFF + Graph ON` vs `APC OFF + --enforce-eager`（Graph OFF），核对日志中的实际模式与缓存命中 token 数。
   - 对带 `--cuda-graph-trace=node` 的采集，均配对关闭 profiler 的交替场次核对 HTTP P50/P95（[Nsight Systems 分析指南](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)）。
3. **自动化 SQLite 5 桶时间线归因（`scripts/nsys_analyze.py`）**：
   - 按 NVTX / 请求窗口 $[T_{\text{req\_start}}, T_{\text{req\_end}}]$，合并所有 stream 的 kernel、memcpy、memset 为不交活跃区间集合 $U$，将每条请求墙钟时间严格拆分为互斥且加和为 100% 的 5 桶（ms 与 %）：
     1. **Host Pre-GPU**：HTTP 解析、template/tokenize、batch 组装与首个 kernel 前 H2D；
     2. **GPU Active**：合并后的 GPU 活跃总时长（细分 MMQ/GEMM、FA [scan/main/fixup]、Norm/RoPE/Elementwise、Memcpy）；
     3. **Launch-Starvation Bubble**：GPU 空闲间隙 $(e_i, s_{i+1})$ 中，下一 kernel 的 Host 提交 API 起点晚于 $e_i$ 的部分，**即 CUDA Graph 理论上可收回的严格上界**（不拿“750 × 10 µs”直接换算）；
     4. **Sync / Inter-ubatch Host Bubble**：由 `cudaStreamSynchronize`、多 ubatch 间主机 KV 调度与 D2H 读回导致的 GPU 空闲；
     5. **Host Post-GPU**：最后一次 GPU 操作完成后的分数计算与 HTTP 回包。
   - 分别统计稳态直接发射、首次捕获、图更新与重放次数。
   - **专项排查 N=1 双峰尖刺**：抽取同一 query 的最快 3 次 vs 最慢 3 次请求，对比 GPU kernel 自身时长（核实是否 P-state 降频）与 Host 侧停顿分布。

### 1.2 `ggml-cuda` Graph 断链精准诊断

在短诊断场次开启 `GGML_CUDA_GRAPH_DEBUG=1`（绝不混入计时场次），对以下 5 个嫌疑点逐一核实并输出首个失效/变化节点与字段：
1. 是否存在 op 在 `ggml_cuda_graph_check_comp` 中不兼容（如 RANK pooling 或同步路径）？
2. `ggml_cuda_graph_get_key(cgraph)`（`cgraph->nodes[0]`）跨请求是否恒定导致不同形状共享同一槽位、彼此冲掉 warmup？
3. `ggml_cuda_graph_update_required` 中第一个发生变化的节点、op 类型及字段（`n_nodes`、`ne`、`nb`、`src->data`、`dst->data`、`op_params`）及其变化频率？
4. `launch_fattn` 中 `KV_max.alloc(3*ne_KV_max)` 临时池地址在同形状连续调用中是否稳定、是否存在捕获期内池扩容？
5. 是否存在按值传入 CUDA kernel 参数且随请求变化的标量（如 `n_kv`、offset），可能影响图安全重放？

### 1.3 `ncu` 硬件级剖析 FA 补丁（`stock` vs `0003` vs `0003+0004`）

- **目标二进制与用例**：直接测 `test-backend-ops`（复用 [fa_kernel_ab.sh](../scripts/fa_kernel_ab.sh) 的精确 `-p` 正则，避免 server 噪声），分开捕获 `flash_attn_mask_to_KV_max`、`flash_attn_ext_f16`、`flash_attn_stream_k_fixup` 三个 kernel（[Nsight Compute 剖析指南](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)）。
- **3 个代表性形状**：
  1. `kv=2304, nb=2048, seqs=9, prefix=96`：多序列共享前缀，验证 [0003](../patches/0003-cuda-fa-skip-masked-kv.patch) 跳块 + [0004](../patches/0004-cuda-fa-whole-tiles-sm120.patch) 整块（总耗时 `-59.5%`）；
  2. `kv=2048, nb=2048, seqs=1, prefix=0`：短单序列，纯隔离 `0004` 整块调度 vs stock Stream-K 负载不均（总耗时 `-26.3%`）；
  3. `kv=8192`（或 `32768`）`, nb=2048, seqs=1, prefix=0`：长单序列，定量解释 `0003` 引入 `+0.7%–0.8%` 微小回归的硬件来源。
- **必报指标（将“总工作量削减”与“硬件利用率”分开解释）**：
  - 时长与总工作量：`gpu__time_duration.sum`、`dram__bytes.sum`、`lts__t_bytes.sum`；
  - 算力与占用：`sm__throughput.avg.pct_of_peak_sustained_elapsed`、`sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active`、`sm__warps_active.avg.pct_of_peak_sustained_active`（Achieved Occupancy）、寄存器/线程（对照 `ptxas -v` 的 255 regs 零增量结论）；
  - 瓶颈归因：`dram__throughput` / `lts__throughput`（% peak）、Top-3 `smsp__warps_issue_stalled_*` 原因，并核对 `0004` 消除 `stream_k_fixup` 后的 tail-wave 改善。

### Phase 1 交付与 Go / No-Go 决策闸门

**交付**：产出可从 trace 重算的 5 桶时间线归因表、N=1 双峰成因结论、`ggml-cuda` 首个断链字段报告、以及 FA 三形状 NCU 硬件对照表（附代表性输入、跨场次波动与采集配置）。

根据 N=1（Cold）实测的 **`Launch-Starvation Bubble`** 决定是否进入 Phase 2：

| N=1 (Cold) Launch 气泡实测值 | 决策 | 下一步动作 |
| :--- | :--- | :--- |
| **≥ 3.5 ms** 且 Graph 结构可复用 | **GO** | 按 Phase 2 四步法推进原型与分桶 |
| **1.5–3.5 ms** | **有限 GO** | 先用 1 天完成 Step 2.1/2.2 拿到无 padding 成本的稳定收益；并行评估 `N=32 / apibank` 跨 ubatch 前缀驻留 |
| **< 1.5 ms** | **PIVOT** | 用 `nsys` 证据链证伪“纯 launch-bound”假设（里程碑同样成立），转向实测暴露的真正第一瓶颈 |

---

## Phase 2 · 攻克 CUDA Graph 断链与 Shape-Bucketed 捕获重放（3–5 天，受闸门约束）

### Step 2.1 · 单高频 N=1 形状原型，验证真实收益天花板（0.5–1 天）
- 锁定一个高频 N=1 dev 形状（如 `n_tokens = 256, n_kv = 256, n_outputs = 1`）。
- 优先解决 Phase 1.2 定位到的首个阻断点（无论是指针偏移、临时池分配、布局还是输出映射），实现稳态 100% `cudaGraphLaunch` 重放、0 次 warmup reset。
- 对照 Graph OFF vs ON：记录实际 launch 次数、`Launch-Starvation Bubble` 缩减量、首次捕获/实例化耗时、稳定复用所需次数，以及**关闭 profiler 后的 HTTP P50/P95**。
- **退出条件**：关闭 profiler 后端到端 P50 稳定下降且与 `nsys` 气泡缩减吻合，方才向下扩展。

### Step 2.2 · `ggml-cuda` 多条目形状键 + 有界 LRU 图缓存（1 天）
- 将 `cuda_graphs` 缓存键从单一 `cgraph->nodes[0]` 扩展为 `(base_key, graph_shape_sig)`（覆盖 `n_nodes`、关键张量 `ne`/`nb` 与 `op_params`），每个键独立维护 warmup 与 `cudaGraphExec_t`。
- 增加可配置上限（如 `GGML_CUDA_GRAPH_CACHE_SIZE`，默认 16–32）与 LRU 淘汰，防止长尾形状耗尽 16 GB 显存。
- **验证**：交替发送 2–4 个固定形状 `[A, B, C, A, B, C, ...]`，确认各形状独立稳定重放、零互相 reset、LRU 淘汰后回退与重建正常，并量化每个缓存图的显存占用。

### Step 2.3 · 面向混合输入的 Shape-Bucketed Padding（1.5–2 天）
- 先统计 dev 集在 N=1 / 8 / 32 下实际 ubatch 的 `(n_tokens, n_kv, n_outputs)` 分布，数据驱动选定桶边界（例如 `n_tokens` 桶 `{128, 256, 384, 512, 768, 1024, 1536, 2048}`、`n_outputs` 桶 `{1, 8, 32}`、`n_kv` 沿用现有 256 对齐），定量平衡命中率与 padding 计算开销。
- **必须逐项验证的 5 条正确性不变量**：
  1. **Attention Mask 隔离**：pad token 列对所有真实 token 设为 `-inf`，pad token 自身行仅可见合法位置（如 pos 0），杜绝 softmax `NaN`；
  2. **KV Cache 零污染**：pad token 不占用有效序列位置、不影响并发槽位、不缩减有效 KV 容量；
  3. **输出映射准确**：`n_outputs` 分桶时 host 侧精确截取前 `n_outputs_real` 行，文档索引与分数严格一致；
  4. **与补丁 `0001`/`0003`/`0004` 协同核验**：特别验证 [0003](../patches/0003-cuda-fa-skip-masked-kv.patch) 在 `Q->ne[1] >= 256` 触发 `find_masked` 时，对 pad `-inf` 列的处理正确且无异常耗时；
  5. **未命中平滑回退**：超最大桶、非 rerank 或受限配置（LoRA/SWA/并发边界）安全回退原路径。

### Step 2.4 · 冻结 Holdout 终极验收与文档收口（0.5–1 天）
- **正确性**：
  - `test-backend-ops test -o FLASH_ATTN_EXT -b CUDA0` 全量 4,464 用例通过；
  - `tools/server/tests/unit/test_rerank.py` 全量 12 个测试 + 新增 CUDA Graph 命中率、桶边界、变长交替与 LRU 淘汰测试通过；
  - Holdout 上逐项核对 `max|ds|`、`p95|ds|`、`top-1`、`nDCG@10`，检查相对原版的新增偏差。
- **性能（关闭 profiler，交替顺序，复用 [ab_holdout.sh](../scripts/ab_holdout.sh)）**：
  - 在 N=1 / 8 / 32（并分列 `metatool` 与 `apibank`）比较 `stock`、`all (0001–0004)`、`all + 0005 (Graph)`、`vLLM (APC OFF)`、`vLLM (APC ON)` 的 P50、P95（95% CI）、吞吐与峰值显存。
  - 原型在混合负载上取得稳定收益且正确性无回归后，补跑 [openloop.sh](../scripts/openloop.sh) / [mixed_load.sh](../scripts/mixed_load.sh)，更新 [report.md](report.md)，并视需要执行 [tool-agent-plan.md](tool-agent-plan.md) 做端到端应用验证。达到同配置下的 vLLM 水平作为额外结果记录。

---

## 交付物清单

| 阶段 | 代码 / 脚本 / 数据 | 核心产出 |
| :--- | :--- | :--- |
| **Phase 1** | `scripts/nsys_rerank.sh`、`scripts/nsys_analyze.py`、`scripts/ncu_fa.sh`、`results/profile/` | ① 0.6B N=1/N=32 双框架 5 桶时间线归因表（GPU Active vs Launch Bubble vs APC）；② `stock / 0003 / 0003+0004` 三形状 NCU 硬件计数器对照表；③ `ggml-cuda` Graph 断链首个失效节点与字段实证 |
| **Phase 2** | `patches/0005-cuda-graph-rerank-buckets.patch`（通过闸门时）、`results/cuda-graph/`、更新 [report.md](report.md) | 完整四层系统优化闭环（Batch 前缀共享 → FA 跳块与零寄存器增量 → Nsight 硬件归因 → CUDA Graph 捕获重放），含无 profiler Holdout 延迟 / 吞吐 / 显存 / 精度核验 |
