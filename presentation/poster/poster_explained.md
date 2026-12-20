# Poster 精讲：每句话、每张图的意义

按 poster 的阅读顺序：顶部标题、banner，然后是卡 1–13。每张卡分成三部分：
- **作用**：这张卡在故事里负责什么；
- **逐句**：英文原句，后面是含义、数字来源和为什么重要；
- **图怎么读**：坐标轴、颜色、标记分别代表什么，以及该看哪里。

最后一节汇总容易混淆的地方。

---

## 顶部：标题和 banner

**眉题 "STATEVALUE · KV-CACHE MANAGEMENT FOR LLM AGENTS"**：项目名和领域，即面向 LLM agent 的 KV cache 管理。

**标题 "StateValue: Value-Based KV Retention Across Agent Tool Gaps"**
- **StateValue**：我们的策略名，意思是"给状态估价"。
- **Value-Based KV Retention**：按价值决定保留哪些 KV，而不是按时间（LRU）或超时（TTL）。
- **Across Agent Tool Gaps**：作用的时间段是 agent 调用工具、等待工具返回的空档。

**副标题 "While an agent waits for a tool, when is its idle KV state worth keeping on GPU, offloading to CPU, or recomputing later?"**：这就是原课题的问题本身，三个选项对应三条恢复路径。

**作者栏**：姓名、课程（链接到课程主页）、邮箱。

**Banner（THE PRINCIPLE）**：整张 poster 的结论，一共三句。
1. *"A retention decision is worth at most the cost gap between the paths it chooses between, weighted by the chance the agent returns."*
   - 一般原则：一个保留决策的价值 ≤ 两条路径的成本差 × 会话回来的概率。
   - 举例：如果"留在 GPU"和"从 CPU 恢复"只差 10 ms，再怎么精确地决定留谁，每次最多也只能省这 10 ms，而且只在会话真的回来时才省得到。
2. *"With a CPU copy a miss costs only 10 ms, so GPU policies stay near LRU: even known return times gain a median 2.7%."*
   - 有 CPU 副本时，一次 miss 只多花约 10 ms（卡 11 的表里是 10–12 ms），成本差很小。
   - 所以任何 GPU 保留策略都和 LRU 差不多。即使提前知道每个会话什么时候回来，也只快了中位数 2.7%（卡 9 的 9 次对比）。
3. *"Turn the CPU tier off and a miss costs 62–73 ms: the same known return times save 8.5%."*
   - 关掉 CPU tier 后，每次 miss 只能重算，多花 62–73 ms，成本差变大。
   - 同样的"已知返回时间"能省 8.5%（卡 11）。
   - 收益随成本差变大而变大，这正是原则预测的结果。

---

## 卡 1 · Motivation

**作用**：交代场景、问题，以及一个可以被证伪的论断。

**示意图**：上面一条时间线是 `LLM call | tool call: KV prefix idle | LLM call`。agent 调用 LLM，然后调工具，工具运行期间这个会话的 KV prefix 闲置，工具返回后再调 LLM。下面三个标签是闲置期间的三种选择：keep on GPU / offload to CPU / drop, recompute。

**逐句**
- *"Agent sessions alternate LLM calls with tool calls (search, code, builds, user questions)."*
  agent 会话是 LLM 调用和工具调用交替进行的。
- *"While a tool runs, the session's KV prefix sits idle as other sessions compete for the same GPU KV budget."*
  - **KV prefix**：这个会话到目前为止的上下文所对应的 KV cache。
  - 工具运行时它闲置，但仍然占着 GPU 显存，而别的会话也需要这块显存。
- *"vLLM evicts idle blocks in LRU order and LMCache can keep a CPU copy, but neither knows when the agent will return or what a miss will cost."*
  - 现有系统的做法：vLLM 按最近最少使用（LRU）的顺序驱逐，LMCache 可以在 CPU 上留一份副本。
  - 它们的盲点：都不知道"会话什么时候回来"和"回来时没命中要多付多少代价"。我们的策略正好补上这两个信息。
- *"Question. Which idle prefixes should keep GPU memory, live only on CPU, or be recomputed? How much of the benefit comes from return-time prediction, and how much from the storage tier?"*
  - 第一问就是原课题。
  - 第二问是我们的分析角度：把收益拆成两部分，一部分来自"预测返回时间"，一部分来自"有没有 CPU 存储层"。卡 10、卡 11 分别回答这两部分。
- *"Claim, stated so it can fail. With known return times, ranking idle prefixes by recovery value per byte beats LRU at the same budget, by an amount set by the cost gap. It fails if it cannot, or if the gain does not grow with the gap."*
  - 事先写明的可证伪论断：在知道返回时间的前提下，按"每字节的恢复价值"排序能赢 LRU，而且赢多少由成本差决定。
  - 失败条件有两个：赢不了；或者收益不随成本差增长。
  - **结果**：两个条件都没触发，论断成立。有 CPU 副本时赢 2.7%，没有时赢 8.5%，收益随成本差增长。

---

## 卡 2 · Challenge 1：返回时间不确定

**作用**：说明第一个难点，也就是 p 难以预测。

**图怎么读**
- **横轴 "Time already waited (s)"**：这个工具调用已经等了多久。刻度是 0、0.5、1、2、5、10、30、60、120 秒，按类别等距排列，不是线性刻度。
- **纵轴 "Return in 10 s (%)"**：在已经等了 t 秒、还没回来的所有 gap 中，接下来 10 秒内回来的比例。计算方法是"t 到 t+10 秒内结束的 gap 数 ÷ 等到 t 时还没结束的 gap 数"。
- **线和点**：估计值。
- **浅色带**：95% 置信区间，做法是整个会话一起重抽样（session bootstrap），因为同一个会话里的 gap 彼此相关。
- **空心点（60 和 120 秒）**："open: < 10 sessions at risk"，也就是等到这么久的会话不到 10 个，样本太少，只作参考。
- **该看哪里**：
  - 曲线从约 55% 降到 33%（30 秒），再降到约 15%（60 秒以后）。
  - 一开始也只有一半左右会在 10 秒内回来，说明返回时间不确定。
  - 等得越久越不容易很快回来。这说明"最近用过的更可能被再用"是成立的，也就解释了**为什么 LRU 是一个很强的基线**：LRU 本身就隐含了一部分返回时间信息。

**逐句**
- *"1,224 tool gaps from 25 FreeInference sessions: median 8.1 s, P95 75 s, maximum 97 min."*
  - 数据来自 FreeInference 的真实 agent trace，25 个会话，一共 1,224 个工具等待间隔。
  - **gap** 是工具调用到下一次 LLM 请求之间的时间。
  - 中位数 8.1 秒，95 分位 75 秒，最长 97 分钟，是典型的长尾分布。
- *"The chance of returning within 10 s falls from 56% to 33% after 30 s of waiting (band: 95% session bootstrap)."*
  图的结论；括号里说明了浅色带的含义。

**表**：Tool category / Gaps / P50 s / P90 s

| 工具类别 | gap 数 | 中位数 | 90 分位 |
|---|---|---|---|
| Search | 42 | 2.4 s | 9.1 s |
| Interpreter | 86 | 7.9 s | 50.3 s |
| Wait/poll | 98 | 22.4 s | 69.0 s |

意义：不同工具的等待时间差异很大，所以工具类别是预测 p 的有用信息。这也是卡 4 里 p 要按 "tool category" 计算的原因。

---

## 卡 3 · Challenge 2：三条路径，三种代价

**作用**：说明第二个难点：三条路径的成本差异很大。成本差就是 banner 里那个"gap"。

**表**：Path / KV lives / Pays with

| 路径 | KV 存在哪里 | 代价是什么 |
|---|---|---|
| Keep | GPU | 占用 GPU 显存 |
| Offload | 只在 CPU | PCIe 传输和 CPU 内存 |
| Recompute | 哪里都没有 | 回来时重新 prefill |

**图怎么读**
- **横轴 "Idle prefix length (tokens)"**：prefix 长度，512、1,024、2,048、4,096 tokens，按 2 的对数刻度。
- **纵轴 "Return TTFT (ms)"**：会话回来时第一个 token 出来要多久。
- **三条线**：
  - 橙色 Recompute：27 → 164 ms；
  - 青色 Restore from CPU：20 → 37 ms；
  - 深色 Keep on GPU：16 → 23 ms。
- **竖线**：四分位范围（中间 50% 的测量值）。
- **橙色阴影**（restore 与 recompute 之间）：有 CPU 副本能省下的时间。
- **青色阴影**（keep 与 restore 之间）：在此基础上留在 GPU 还能再省的时间。
- **箭头和 "126 ms"**：4,096 tokens 时 recompute 比 restore 慢 126 ms。
- **"14 ms"**：同一长度下 restore 只比 keep 慢 14 ms。
- **该看哪里**：橙色阴影远大于青色阴影。CPU 副本拿走了大部分收益，留在 GPU 只剩一点点额外收益。这就是后面"Copy to CPU first"的来源。

**逐句**
- *"Restoring beats recomputing at every length, by 6 ms at 512 tokens and 126 ms at 4,096; keeping on GPU saves only 4–14 ms more."*
  恢复永远比重算快，而且 prefix 越长差距越大。留在 GPU 只比恢复再快 4–14 ms。
- *"Entering the restore path costs 12–22 ms even for 16–256 tokens, so a prefix is worth keeping whole."*
  - 只要 prefix 有一小段（哪怕 16–256 个 token）不在 GPU 上，就要进入恢复路径，固定开销 12–22 ms。
  - 所以只驱逐 prefix 的一部分很不划算，要么整个留，要么整个放走。对应卡 12 的 "keep prefixes whole"。
- *"Median of 10 runs per point; each return adds a 16-token suffix and generates 32 tokens."*
  - 测量方法：每个点是 10 次的中位数。
  - 每次"回来"的请求是在 prefix 后面加 16 个新 token，再生成 32 个 token，模拟 agent 把工具结果追加进上下文后继续生成。

---

## 卡 4 · Design：StateValue 评分

**作用**：给出我们的方法。

**公式**：S_i(t) = p_i(t) · ΔC_i ÷ M_i
- i 是第 i 个闲置 prefix，t 是当前时刻。
- S 的含义：**每字节显存带来的期望节省时间**。
- 驱逐时从 S 最小的开始。

**逐句**
- *"p: chance the session returns within H = 10 s, given its tool category and time already waited; fitted on Aug 30."*
  - p 是这个会话在 10 秒内回来的概率，取决于工具类别和已经等了多久。
  - 它是从 Aug 30 那天的 trace 统计出来的一张表，也就是卡 2 那条曲线按工具类别分开的版本。样本太少的工具类别用总体比例代替。
  - 拟合完就冻结，从没见过测试日的数据。
- *"ΔC: profiled cost of the fallback (CPU restore if a confirmed copy exists, else recompute) minus GPU reuse."*
  - ΔC 是如果把它赶出 GPU、回来时要多花的时间。
  - 有已确认的 CPU 副本就按恢复成本算，没有就按重算成本算，再减去留在 GPU 的成本。数值来自卡 3 的实测曲线。
  - "confirmed" 指 CPU 副本已经确认写完。
- *"M: KV bytes the prefix holds."*
  M 是这个 prefix 占的显存字节数。
- *"Under pressure, vLLM evicts the idle blocks with the lowest score first; with LMCache write-through, StateValue only reorders GPU eviction."*
  - 显存满了、需要腾地方时，vLLM 按分数从低到高驱逐闲置块，原来是按 LRU 顺序。
  - **write-through**：LMCache 在计算时就把每个 prefix 都写一份到 CPU。所以 StateValue 不决定"要不要拷到 CPU"，只决定"GPU 上先赶走谁"。
- *"Scoring adds about 0.5 ms per request."*
  评分的开销，很小。
- *"Without size normalization, misses rise from 108 to 162 of 192 (synthetic workload)."*
  - 消融实验：去掉 ÷M，只按 p·ΔC 排序，在合成负载上 miss 从 108 升到 162（总共 192 次返回）。
  - 原因：不除以大小时，大 prefix 的 ΔC 大，总是被优先保留，挤掉了很多小 prefix。按每字节价值排序，等于在固定显存预算下做背包选择。

---

## 卡 5 · Design：收益的上界

**作用**：整张 poster 的核心思想，后面的实验都在验证它。

**逐句**
- *"A policy changes the cache path of only 24–42 of 192 returns, so its saving is bounded by the gap on those few returns."*
  - **cache path**：一次返回是 hit（prefix 全在 GPU）还是 miss。
  - 和 LRU 相比，任何策略只会改变 192 次返回里 24–42 次的路径，包括 miss 变 hit 和 hit 变 miss；其余返回的路径完全一样。
  - 例子：Known returns 在 Sep 5 有 26 次 miss→hit、12 次 hit→miss，一共 38 次路径改变，净减少 14 次 miss。
  - 所以收益只来自这少数返回，每次最多省一个成本差。
- **框中公式** *"saving ≈ misses avoided ÷ returns × gap"*
  平均节省 ≈ 减少的 miss 数 ÷ 总返回数 × 每次 miss 的代价。
- *"E.g. Sep 5 test day, CPU tier on: 14 ÷ 192 × 10–16 ms ≈ 0.7–1.2 ms; measured +0.5 to +0.8 ms."*
  - 代入数字：Known returns 减少 14 次 miss，miss 代价 10–16 ms，预测节省 0.7–1.2 ms。
  - 实测 +0.5 到 +0.8 ms，是三次 Sep 5 replay 里"路径改变部分"的节省（+0.49、+0.56、+0.78 ms），和预测吻合。
  - 卡 11 写的 +0.3 ms 是总节省，还包含路径没变的那些返回之间的计时噪声，所以和这里不一样，并不矛盾。
- *"With a CPU copy, even removing every LRU miss would cut its mean by only 13–19%."*
  - 天花板：有 CPU 副本时，就算把 LRU 的每一次 miss 都变成 hit，平均 TTFT 也只降 13–19%。
  - 这是任何 GPU 策略在这个设置下的绝对上限。

---

## 卡 6 · Experimental Setup

**作用**：建立可信度。

**逐句**
- *"Serving. vLLM 0.30 with a 4 GiB LMCache 0.5 CPU tier or none; Qwen2.5-1.5B-Instruct FP16, pinned; one RTX A6000; 256 MiB GPU KV (512 MiB in one check)."*
  - 软件版本：vLLM 0.30，LMCache 0.5。CPU 层 4 GiB，或者关掉（"none"，用于卡 8 和卡 11）。
  - 模型 Qwen2.5-1.5B-Instruct，FP16，版本固定（pinned）。
  - 硬件：一张 RTX A6000。
  - GPU KV 预算故意设得很小（256 MiB），制造显存压力。有一次检查用了 512 MiB，见卡 13 的 "Ample memory"。
- *"Two gap distributions. Real: FreeInference agent traces (Nixon et al., Zenodo 2026); return model fitted on Aug 30, each later day (Sep 1–5) a held-out test day. Synthetic: lognormal search (median 2 s) and wait/poll (20 s) gaps, σ = 1. Prefixes of 512–4,096 tokens."*
  - **真实数据**：trace 按记录日期分组。Aug 30 用来拟合，Sep 1–5 每一天都是没见过的测试日（held-out test day）。
  - **合成数据**：两类工具，等待时间服从对数正态分布，search 中位数 2 秒、wait/poll 中位数 20 秒，σ = 1。用来在可控条件下验证。
  - prefix 长度 512–4,096 tokens。
- *"Replay. One replay runs 48 unseen sessions of a test day (two returns each) under every policy, in both orders: the same 192 returns for each. Tool gaps advance a logical clock; TTFT is real GPU time."*
  - **replay**：一次完整实验。从一个测试日取 48 个会话，每个会话 2 次返回，每个策略按两种先后顺序各跑一遍（抵消先后顺序的影响），所以每个策略都经历 48 × 2 × 2 = **192** 次返回，而且是完全相同的 192 次。
  - **logical clock**：工具等待时间按 trace 推进一个逻辑时钟，不需要真的等 97 分钟；但每次请求的 GPU 计算是真实执行、真实计时的。
- *"Metrics. A return is a session's next request after a tool call; it misses if its prefix is not fully on GPU. Measured: return TTFT (time to first token), completion time (32nd token), misses, mean GPU KV, restored or recomputed tokens. Requests run one at a time, so goodput is not measured."*
  - **return**：工具调用之后的下一次请求。**miss**：这时 prefix 不完全在 GPU 上。
  - 测量的指标：
    - 返回时的首 token 延迟；
    - 完成时间（第 32 个 token）；
    - miss 数；
    - 平均 GPU KV 占用；
    - 恢复或重算的 token 数。
  - 请求是一个接一个串行执行的，所以没有测吞吐（goodput）。

---

## 卡 7 · Baselines

**作用**：说明对比对象，对应原课题要求的 LRU、fixed/adaptive TTL、cost-aware。

| 策略 | "Evicts first"（谁先被赶走） | 解释 |
|---|---|---|
| LRU | least recently used (vLLM) | vLLM 默认：最久没用的先走 |
| Fixed TTL | prefixes idle over 10 s | 闲置超过 10 秒的先走 |
| Adaptive TTL | idle past their tool's 84th-percentile gap: 3.7 s (Read) to 61 s (Wait/poll) | 每类工具有自己的超时：Aug 30 数据里这类工具 gap 的 84 分位数。选 84% 是为了和"固定 10 秒"覆盖同样比例的 gap（84% 的 gap 短于 10 秒），保证比较公平 |
| Mean-duration | lowest saving ÷ the tool's mean wait (cost-aware) | 成本感知基线：节省 ÷ 该工具的平均等待时间，借鉴了 InferCept 的成本推理 |
| StateValue | lowest p · ΔC ÷ M | 我们的方法 |
| Known returns | StateValue given the true return label: a ceiling for p | 把 p 换成真实答案（这个会话 10 秒内到底回没回来），其他都不变。它是"预测做到完美"的上限，不是一个可以部署的策略 |

---

## 卡 8 · Evaluation：全部基线，CPU tier 关闭

**作用**：最干净的主对比，回答原课题"和各基线比怎么样"。

**逐句**
- *"Six policies replay the same sessions; each column is one test day."*
  六个策略跑同样的会话。表里 Sep 4、Sep 5 两列分别是两个测试日。
- *"Without the CPU tier every miss is a recompute, and identical work repeats within 2.5 ms."*
  - 为什么关掉 CPU 层：这样每次 miss 都是重算，代价大且稳定。
  - 同一个请求做同样的工作时，在不同策略下的计时差异不超过 2.5 ms，说明噪声很小，比 2.5 ms 大的差异是真实的。

**表怎么读**
- **LRU 那一行**：LRU 的平均返回 TTFT（Sep 4 是 90 ms，Sep 5 是 77 ms）和 LRU 的 miss 数。
- **其他行**：比 LRU 节省了百分之几。**正数 = 比 LRU 快，负数 = 比 LRU 慢**。
- **Misses 列**：192 次返回里的 miss 数，格式是 "Sep 4 / Sep 5"。

| 策略 | 结果 | 含义 |
|---|---|---|
| Fixed TTL | −4.5% / −6.7%，miss 162 / 126 | 两天都比 LRU 慢，miss 都比 LRU 多 |
| Adaptive TTL | −2.7% / −6.8%，miss 158 / 124 | 比固定 TTL 少丢一点，但仍然比 LRU 慢 |
| Mean-duration | +0.5% / −17.0%，miss 154 / 140 | 不稳定，Sep 5 很差 |
| StateValue | +0.8% / +0.8%，miss 154 / 124 | 和 LRU 基本打平 |
| Known returns | +8.0% / +9.1%，miss 148 / 114 | 两天都明显更快：完美信息的价值 |

**最后一段**
- *"A timeout only evicts earlier."*
  核心解释。显存满时 LRU 本来就赶走最老的；TTL 只是让某些 prefix 更早被赶走，所以只会增加 miss，不可能减少 miss。
- *"Neither TTL turned a single LRU miss into a hit, in any of four replays."*
  证据：四次 replay（两天，各开关 CPU 层一次）里，两种 TTL 都没有把 LRU 的任何一次 miss 变成 hit。
- *"Per-tool timeouts lose fewer returns than a fixed 10 s (158 vs. 162 misses on Sep 4) but still trail LRU, for 3–6% less GPU KV held."*
  - 按工具设超时确实比固定 10 秒好（miss 158 对 162），但仍然不如 LRU（156）。
  - 唯一的好处是平均少占 3–6% 的 GPU KV。只有当有别的东西在等这块显存时（比如并发场景），这个好处才有意义。

---

## 卡 9 · Evaluation：每一次 replay 和 LRU 的对比

**作用**：展示全部开着 CPU tier 的实验，说明有 CPU 副本时所有策略都贴近 LRU。

**图怎么读**
- **每个点**：一次配对对比，即同一次 replay 里某个策略的平均返回 TTFT 相对 LRU 的变化：（策略 ÷ LRU − 1）× 100%。
- **横轴 "TTFT vs. LRU (%), negative = faster"**：**注意符号和卡 8 相反**，这里负数表示比 LRU 快，正数表示比 LRU 慢。
- **竖虚线（0）**：和 LRU 一样。
- **浅色竖带（−5% 到 +5%）**：视觉参考，表示和 LRU 差不多的区间。它不是统计区间。
- **实心圆**：真实 trace 的测试日（held-out）。**空心方块**：合成负载（synthetic）。
- **每行右侧**：对比次数 n 和中位数。

| 行 | n | 中位数 | 含义 |
|---|---|---|---|
| Fixed TTL | 5 | +2.1% | 略慢 |
| Adaptive TTL | 2 | +13.5% | 只有两个点，其中一个 +25% 是噪声很大的那次 Sep 4 replay |
| Mean-duration | 6 | +1.4% | 略慢 |
| StateValue | 21 | +1.7% | 中位数略慢，点分布在 0 两侧 |
| Known returns | 9 | −2.7% | 9 次里 7 次更快，但幅度很小 |

**逐句**
- *"43 paired comparisons: every 256 MiB replay that includes LRU and the CPU tier."*
  项目里所有 256 MiB、开着 CPU 层、包含 LRU 的 replay 都画在这里，没有挑选。
- *"Fitted StateValue sits at a median +1.7% and changes sign between replays;"*
  我们拟合的 StateValue 中位数慢 1.7%，有时快有时慢，说明和 LRU 的差别在噪声范围内。
- *"known return times are faster in 7 of 9, by a median 2.7%."*
  就算知道返回时间，也只快一点点。这就是 banner 里的 2.7%。
- *"The TTL outliers (+22%, +25%) are one replay of Sep 4 in which identical work varied by up to 46 ms between repeated measurements."*
  图右边那两个很慢的 TTL 点，来自同一次 Sep 4 replay。那次 CPU 恢复路径的计时噪声很大，同样的工作重复测量能差 46 ms，所以这两个点主要是噪声，不是策略本身有多差。

---

## 卡 10 · Analysis：隔离返回时间信息

**作用**：第一个隔离实验，只改变预测信息的质量，回答"有多少收益来自返回时间预测"。

**逐句**
- *"Swap p for the true return label and flip a share ε of labels; nothing else changes."*
  - 把 p 换成真实答案（回来记为 1，不回来记为 0），再随机翻转其中 ε 比例的答案，制造不同质量的"预测"。
  - 除此之外，成本、显存、会话全都不变。
- *"Known returns avoid 14 of LRU's 120 misses; the fitted p (AUC 0.72) avoids none."*
  完美信息让 LRU 的 120 次 miss 减少 14 次；我们拟合的 p 一次都没减少（实际多了 2 次）。

**图怎么读**
- **横轴 "Return-prediction quality (AUC)"**：预测质量。在 1,427 次驱逐决策的时刻，衡量 p 能否把"10 秒内会回来"的 prefix 排在"不会回来"的前面。1.0 是完美，0.5 相当于随机。
- **纵轴 "Misses avoided"**：比 LRU 少了几次 miss。
- **虚线 0（标 "LRU"）**：和 LRU 一样多。
- **青色折线**：真实答案翻转不同比例后的结果。

  | 翻转比例 | AUC | 少的 miss |
  |---|---|---|
  | ε = 0 | 1.0 | 14 |
  | ε = 0.1 | 0.91 | 12 |
  | ε = 0.2 | 0.77 | 14 |
  | ε = 0.3 | 0.66 | 4 |

- **橙色菱形 "fitted p"**：我们的预测器，AUC 0.72，比 LRU 多 2 次 miss。
- **该看哪里**：
  - 开着 CPU 时，AUC 到 0.77 左右，少掉的 miss 就和完美预测一样多；低于这个水平迅速消失。我们的 0.72 正好在门槛以下。
  - 纵轴是 miss 数，不是时间。开着 CPU 每少一次 miss 只省 7–10 ms，所以即使完美预测也只省约 0.3–1.3 ms。
  - 这个门槛只在开 CPU 时成立。关掉 CPU 后，同样 20% 翻转（AUC 0.77）的标签反而比 LRU 多 10 次 miss、慢约 2 ms（卡 11）。miss 越贵，预测要求越高。
  - 0.91 比 0.77 少 2 次：每个 ε 只抽了一组翻转，这点差别不代表趋势。

**图下注释** *"Sep 5 test day, CPU tier on; AUC over 1,427 eviction decisions."*：实验条件，以及 AUC 是在多少次决策上算的。

**最后一句** *"With a CPU copy each prevented miss saves only 7–10 ms, so even perfect information is worth little."*：结论。有 CPU 副本时，每避免一次 miss 只省 7–10 ms，14 次 ÷ 192 次返回，平均下来不到 1 ms。所以完美信息也没多大价值，这和卡 5 的上界一致。

---

## 卡 11 · Analysis：隔离存储层（带边框的重点卡）

**作用**：第二个隔离实验，只把 CPU 层关掉，验证"收益随成本差增长"。这张卡直接证明了 banner 的原则，所以用了强调色边框。

**逐句**
- *"Turning the CPU tier off makes every miss a recompute; nothing else changes."*
  同样的 Sep 5 会话、同样的预测、同样的成本表，只有 CPU 层不同。

**图怎么读**
- **四行**：Known returns、20% labels flipped、30% labels flipped、Fitted StateValue。
- **横轴 "TTFT saved vs. LRU (ms)"**：比 LRU 节省多少毫秒。**正数 = 更快**（和卡 8 同号）。
- **青色圆点**：CPU tier 开（miss 代价 +10–12 ms）。**橙色方块**：CPU tier 关（miss 代价 +62–73 ms）。
- **横线**：95% 置信区间，把两次 replay 的配对返回合在一起，做请求级 bootstrap。
- **竖虚线 "LRU"**：0。
- **该看哪里**：
  - **Known returns**：开时 +0.3 ms，紧贴 0；关时 +6.9 ms，区间完全在 0 右边。
  - **翻转 20%/30% 标签**：开时略正（+1.3、+0.2），关时变成负数（−2.0、−2.8），比 LRU 还慢。
  - **结论**：成本差变大以后，好的决策收益放大，坏的决策损失也放大。决策的价值（无论正负）都和成本差成正比，这正是原则的内容。

**表**：Sep 5, two replays

| 行 | Tier on | Tier off | 含义 |
|---|---|---|---|
| LRU miss penalty | 10–12 ms | 62–73 ms | LRU 下一次 miss 比 hit 慢多少，即成本差 |
| Saved per miss turned hit | 7–10 ms | 51–61 ms | 把一次 miss 变成 hit 实际省下多少 |
| Known returns vs. LRU | +0.3 ms | +6.9 ms | 完美信息的总收益 |

**逐句（续）**
- *"Without the tier, known return times save 8.5% of LRU's mean (95% CI 4.0–9.8 ms): 6.8 and 7.1 ms in two replays on different nodes, positive in all six cohorts."*
  - 关掉 CPU 层后，完美信息节省 LRU 平均时间的 8.5%，95% 置信区间是 4.0–9.8 ms。
  - 在两台不同机器上各跑一次，分别是 6.8 和 7.1 ms。
  - 六个小组（3 个 cohort × 2 次 replay）全部为正。结果稳健。
- *"With 20–30% of labels flipped it falls 1.5–3.3 ms behind LRU."*
  信息有 20–30% 是错的时候，反而比 LRU 慢 1.5–3.3 ms。错误决策在 miss 很贵时代价也很大。
- *"Replicated with every baseline: tier off, known returns save +8.0% on Sep 4 and +9.1% on Sep 5."*
  卡 8 那组六策略实验独立重复出了这个结论，而且覆盖两个测试日。
- *"Tier on, every policy is within 2 ms of LRU on Sep 5, while on Sep 4 identical work varied by up to 46 ms between repeated measurements."*
  开着 CPU 层时，Sep 5 所有策略都在 LRU ±2 ms 以内，和原则一致；Sep 4 那次 replay 噪声太大，无法判断。

---

## 卡 12 · Conclusion：对 serving 的启示

**作用**：把发现翻译成系统设计建议。

- *"Copy to CPU first, predict second. A CPU copy turns a 164 ms recompute into a 37 ms restore at 4,096 tokens, leaving GPU retention worth a few ms."*
  - 先建 CPU 副本，再考虑做预测。CPU 副本把 4,096 tokens 的代价从 164 ms 降到 37 ms，剩下留在 GPU 的价值只有几毫秒。
  - 注意边界：offload 不是免费的。CPU 容量没满，但开着 CPU 层时，同样的 GPU 命中慢了 8–14 ms；而每次 miss 快了 43–54 ms。只有 miss 比例超过约 14–25%，拷贝才划算。
- *"Predict returns where misses are expensive. Known return times gain a median 2.7% with a CPU copy and 8.5% without one."*
  预测只在 miss 代价高的地方才值得做，比如没有 CPU 层、prefix 很长、模型更大的时候。
- *"A timeout is not a value. Fixed or per-tool, a TTL only evicts earlier than LRU: it frees 3–6% of GPU KV but never avoided a single miss."*
  超时不是价值。无论固定还是按工具设，TTL 只会更早驱逐；它省下 3–6% 显存，却一次 miss 都没避免。
- *"Rank per byte, keep prefixes whole. Without size normalization, misses rise by half, and even a 16-token restore costs 12–22 ms."*
  - 按每字节价值排序：去掉 ÷M 后 miss 增加一半（108 → 162）。
  - 整个 prefix 一起留或一起走：哪怕只缺 16 个 token，恢复也要 12–22 ms（卡 3）。

---

## 卡 13 · Limitations：原则在哪里不适用

**作用**：回应 session 的主题"原则在哪里失效"。

- *"Ample memory. At 512 MiB GPU KV, LRU and StateValue miss on the same 70 of 192 returns."*
  显存充足时，两种策略 miss 在完全相同的 70 次返回上，驱逐顺序已经无关紧要。原因是被改变路径的返回数接近 0，上界公式里"减少的 miss"趋近 0。
- *"Short prefixes. At 512 tokens a recompute costs only 6 ms more than a restore, so dropping them is nearly free."*
  prefix 很短时成本差很小，丢掉重算几乎没有损失，保留决策没什么价值。
- *"Weak prediction. With a CPU tier, below AUC ≈ 0.77 exact costs do not beat recency. Without one, 20–30% flipped labels fall behind LRU in both replays."*
  - 预测太弱时，精确的成本模型也赢不了简单的"最近使用"。
  - 没有 CPU 层时，错误预测甚至比 LRU 更差。
- *"Serial replay. One request at a time on one GPU: concurrent serving, goodput and CPU capacity pressure are untested."*
  实验设计的边界：没测并发、吞吐和 CPU 内存被占满的情况。
- *"Partial prefixes. Without a CPU tier, about half the known-return saving comes from returns that miss either way but recompute fewer tokens; a per-path view misses it."*
  - 没有 CPU 层时，有些返回在两种策略下都是 miss，但 Known returns 让更多部分留在 GPU，所以需要重算的 token 更少。
  - 这部分节省约占一半。如果只按 hit/miss 统计（卡 5 的公式就是这样），会低估这部分收益。所以卡 5 的上界在没有 CPU 层时是保守的估计。

---

## 容易混淆的地方（被问到时要能说清）

1. **正负号**：
   - 卡 8 的表和卡 11 的图是"节省量"，正数 = 比 LRU 快；
   - 卡 9 的图是"TTFT 变化"，负数 = 比 LRU 快。

   所以 StateValue 在卡 8 是 +0.8%（快一点），在卡 9 是 +1.7%（慢一点），两者讲的是不同的实验，也都在噪声范围内。
2. **2.7% 和 8.5% 的来源**：
   - 2.7% 是卡 9 里 9 次开着 CPU 层的对比的中位数；
   - 8.5% 是卡 11 里 Sep 5 关掉 CPU 层、两次 replay 合并的结果；
   - 卡 8 的 8.0% 和 9.1% 是另一组实验对它的重复验证。
3. **"10 ms"、"10–12 ms"、"10–16 ms"、"7–10 ms"**：
   - banner 的 10 ms 是约数；
   - 10–12 ms 是卡 11 两次 replay 的 LRU miss 代价；
   - 10–16 ms 是卡 5 引用的、多次运行的 miss 代价范围；
   - 7–10 ms 是"把一次 miss 变成 hit"实际省下的时间。
4. **+0.3 ms 和 +0.5–0.8 ms**：
   - 卡 11 的 +0.3 ms 是总节省；
   - 卡 5 的 +0.5–0.8 ms 只算路径改变的部分，另一部分是路径没变的返回之间的计时噪声。
5. **192**：48 个会话 × 每个会话 2 次返回 × 2 种先后顺序。每个策略面对的是完全相同的 192 次返回，所以是配对比较。
6. **Known returns 不是可以部署的策略**：它用了真实答案，是 p 的上限，用来回答"预测做到完美能值多少"。
7. **replay 和 comparison**：
   - 一次 replay 同时跑多个策略；
   - 一次 comparison 是某个策略和同一 replay 里的 LRU 比。

   卡 9 的 43 个点就是 43 次 comparison。
8. **test day 和 cohort**：
   - test day 是一个日期的 trace（Sep 1–5）；
   - cohort 是一个 test day 里抽出来一起跑的 16 个会话，一次 replay 有 3 个 cohort。

## 术语速查

| 术语 | 含义 |
|---|---|
| KV cache / KV prefix | 模型为已处理的上下文保存的注意力状态；prefix 是某个会话到目前为止的那部分 |
| block | vLLM 管理 KV 显存的基本单位，一个 prefix 占多个 block |
| hit / miss | 返回时 prefix 是否完全在 GPU 上 |
| TTFT | time to first token，首 token 延迟 |
| CPU tier / LMCache | 把 KV 存在 CPU 内存的那一层 |
| write-through | 计算时就把 KV 同步写一份到 CPU |
| restore / recompute | 从 CPU 拷回 GPU / 重新 prefill 计算 |
| p, ΔC, M | 回来的概率、被驱逐后要多付的代价、占用的字节数 |
| H = 10 s | p 的预测时间窗 |
| AUC | 预测把"会回来"和"不会回来"分开的能力，1.0 完美，0.5 随机 |
| ε | 人为翻转的真实标签比例 |
| bootstrap CI | 重抽样得到的 95% 置信区间 |
| path change | 和 LRU 相比，一次返回从 miss 变 hit 或从 hit 变 miss |
| logical clock | 按 trace 推进的模拟时钟，工具等待不需要真等 |
