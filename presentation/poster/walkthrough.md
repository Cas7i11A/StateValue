# Poster walkthrough: 3-minute talk

Card numbers are in brackets. Style: point at the figure first, then say what
it shows. The results are told as three bottlenecks the testbed exposed.
Numbers appear only where they are the conclusion (8 to 9%, 14 of 120,
8.5%); everything else is in "Numbers to know by heart" below,
for questions. Stage directions and optional lines are in *(italics)*. The
script is about 345 spoken words, about 2:35 at 135 words per minute, which
leaves about 25 seconds for pointing and pauses; if you run late, shorten the
pointing, not the three bottlenecks. Checkpoints: reach [8] by 1:20 and [12]
by 2:15.

Poster map (four columns, left to right):
[1] Motivation, [2] Challenge 1, [3] Challenge 2 | [4] Design: score,
[5] Design: bound, [6] Setup, [7] Baselines | [8] Evaluation: all baselines,
[9] Evaluation: every replay, [10] Analysis: return times | [11] Analysis:
storage tier, [12] Conclusion, [13] Limitations. The banner across the top is
the principle.

## 3-minute version

### 0:00–0:25 · Question and answer (title, [1], banner)

> When an LLM agent calls a tool, its
> KV cache is idle on the GPU but still holds memory. We can keep it,
> offload it to CPU, or drop it and recompute later. When is idle state worth
> keeping? The answer is on the banner: at most the cost gap between those
> paths, times the chance the agent comes back.

### 0:25–0:50 · Why it is hard ([2], [3])

> Two things make it hard. *(trace the line in [2])* We can't tell when the
> agent returns: the chance it comes back in the next 10 seconds starts at
> about half and falls the longer it waits. *(point at the lines in [3])* And
> the paths cost very different amounts: recompute climbs steeply with
> prefix length, while restoring from CPU stays close to keeping on GPU.

### 0:50–1:20 · What we built ([4]–[7])

> Our policy, StateValue, scores each idle prefix [4]: the chance it returns,
> times the time it saves, divided by its size. We also found , bounded misses avoided, times the cost of each miss. We built
> this end to end in vLLM with an LMCache CPU tier, and replay real agent
> traces: fit on August 30, test on later days, every policy on exactly the
> same returns [6], [7].

### 1:20–2:15 · Three bottlenecks ([8]–[11])

> The experiments found three bottlenecks. **One is recompute, not the
> policy.** With the CPU tier off [8], even perfect knowledge of returns is
> only 8 to 9% faster. *(sweep down the dashed line in [9])* Turn the tier
> on, and everything collapses onto LRU.
>
> **Two, with a CPU copy, is memory, not prediction.** When memory is full,
> keeping one prefix evicts another, so even perfect answers fix just 14 of
> LRU's 120 misses [10]. Ours fixes none, and a timeout only evicts earlier,
> so it can only add misses.
>
> **Three, without a CPU copy, is accuracy.** *(point at the top row of
> [11]: teal dot, then orange square)* Remove the CPU copy, and perfect
> answers jump from zero to 8.5%. *(point at the 20% flipped row)* But
> answers that are one in five wrong now fall behind LRU. A bigger gap makes
> prediction worth more, and mistakes cost more.

### 2:15–2:35 · Takeaways and limits ([12], [13])

> For serving [12]: copy to CPU first, predict second, and don't rely on
> timeouts. It stops paying with ample memory, short prefixes or weak
> prediction [13]. In one line: find the bottleneck before building the
> predictor. Happy to take questions.

## 2-minute version (same sentences, about 160 words)

For when someone is waiting or a visitor has a couple of minutes. It is the
60-second version with each bottleneck filled in by its sentence from the
3-minute version, so there is nothing new to learn. It keeps [13], because
where the principle stops applying is the session's theme.

> When an LLM agent calls a tool, its KV cache is idle on the GPU. When is
> idle state worth keeping? At most the cost gap between keeping, restoring
> and recomputing, times the chance the agent comes back. We built this end
> to end in vLLM and replayed real agent traces, and found three
> bottlenecks.
>
> **One is recompute, not the policy.** With the CPU tier off [8], even
> perfect knowledge is only 8 to 9% faster. *(cut if late: sweep down the
> dashed line in [9]. Turn the tier on, and everything collapses onto LRU.)*
>
> **Two, with a CPU copy, is memory, not prediction.** Even perfect answers
> fix just 14 of LRU's 120 misses [10].
>
> **Three, without a CPU copy, is accuracy.** *(point at the top row of
> [11])* Perfect answers jump from zero to 8.5%. But answers that are one in
> five wrong now fall behind LRU.
>
> So: copy to CPU first, predict second [12]. It stops paying with ample
> memory, short prefixes or weak prediction [13]. In one line: find the
> bottleneck before building the predictor. Happy to take questions.


## 60-second version (for visitors who walk up)

> When an LLM agent calls a tool, its KV cache is idle on the GPU. When is
> idle state worth keeping? At most the cost gap between keeping, restoring
> and recomputing, times the chance the agent comes back. We built this end
> to end in vLLM and replayed real agent traces, and found three
> bottlenecks: recompute, not the policy; with a CPU copy, memory, not
> prediction; and without one, accuracy. So: copy to CPU first, predict
> second. *(then point at [8] and let them ask)*

## 30-second version

> An agent's idle KV cache is worth at most the cost gap between keeping,
> restoring and recomputing, times the chance the agent comes back. We found
> three bottlenecks: recompute, memory, and accuracy. So: copy to CPU first,
> predict second.

> a retention decision is worth at most the cost gap,
> weighted by the chance of return. In plain words: a prediction is only
> worth as much as the mistake it prevents.

## Short answers (learn these first)

Each is about 30 words, roughly 30 seconds at your pace: one sentence of
answer, one fact, point at the card, then stop. They follow the order of the
talk, so a question about a bottleneck is answered in that bottleneck's
words. If they want more, they will ask, and the longer answers under
"Likely questions" are the follow-ups.

*What we built*

1. **How do you predict returns?** From a table fitted on August 30: for each
   tool type and time already waited, the share of sessions that came back
   within 10 seconds. It reaches AUC 0.72, not enough to beat recency [10].

*One: recompute, not the policy*

2. **Isn't the tier on/off result just card 3 again?** Card 3 gives the price
   of one miss. The replay counts how many misses a policy can change, and
   that is the surprise: even perfect knowledge fixes only 14 of 120 [10].

*Two: with a CPU copy, memory, not prediction*

3. **Why only 14 of 120?** Memory is full: keeping one prefix evicts another,
   so a better ranking mostly changes who misses. With twice the memory, LRU
   and ours miss on the same 70 returns [13].
4. **Why do timeouts lose?** When memory is full, LRU already evicts the
   oldest prefix. A timeout only evicts earlier, so it can only add misses: it
   never turned a miss into a hit [8].

*Three: without a CPU copy, accuracy*

5. **How good does a predictor need to be?** With a CPU copy, one answer in
   five wrong is as good as perfect [10]. Without one, the same answers miss
   10 more times than LRU [11]. The bar rises with the gap.
6. **Is it significant?** Every policy replays the same returns, so
   comparisons are paired. Without a CPU copy, known returns are faster in all
   six cohorts, 95% interval 4 to 10 ms [11].

*Takeaways and limits*

7. **So should you always offload?** No. With the CPU tier on, every GPU hit
   got 8 to 14 ms slower, and every miss 43 to 54 ms faster. Most returns
   missed here, so it paid off. Below about one miss in five, it would not.
8. **Your policy doesn't beat LRU. What is the contribution?** Finding the
   bottleneck before building the predictor. The bound [5] gives the ceiling
   from the cost gap and a replay with known returns: 8.5% without a CPU copy,
   under 3% with one.
9. **Why a 1.5B model? Does it hold for bigger ones?** It is a testbed. We
   also measured costs on 14B: there, recompute is 11 times a restore, against
   4 times here. We have not replayed policies on 14B.
10. **What about concurrency? What next?** Not tested: requests run one at a
    time [13]. Under load, memory a timeout frees could serve other requests.
    That is our main next step, with a better predictor from the agent's plan.

**If you don't know:** "We didn't measure that. Our bound predicts X, because
Y." Never invent a number. **If a question sounds hostile:** agree with the
true part first ("Yes, the oracle isn't deployable"), then give the fact
("it's the ceiling, which is why we report it").

## Numbers to know by heart

| What | Number | Card |
|---|---|---|
| Real tool gaps | 1,224; median 8.1 s; max 97 min | [2] |
| Return within 10 s | 56% at first, 33% after 30 s of waiting | [2] |
| Cost at 4,096 tokens | recompute 164 ms, restore 37, keep 23 | [3] |
| Returns per replay | 192; a policy changes the path of 24–42 | [5], [6] |
| Miss penalty | 10–12 ms with CPU tier, 62–73 ms without | [11] |
| Known return times vs. LRU | median +2.7% with CPU tier; +8.5% without (8.0% Sep 4, 9.1% Sep 5) | [8], [9], [11] |
| Timeouts vs. LRU, tier off | −2.7% to −6.8%; 0 misses turned into hits; 3–6% less GPU KV | [8] |
| Fitted StateValue | +0.8% tier off (a tie); median 1.7% slower tier on | [8], [9] |
| Predictor quality | AUC 0.72; ≈0.77 enough with CPU tier, loses without (20% flipped: −2.0 ms) | [10], [11] |
| Size ablation | without ÷ size, misses 108 → 162 of 192 | [4] |
| CPU tier cost on hits (LRU, same returns) | hits +8.5 ms (Sep 5), +14.4 ms (Sep 4); misses −54, −43 ms; break-even 14–25% misses | — |
| 14B cost profile (after printing) | at 4K: keep 62, restore 107, recompute 1,187 ms; restore − keep 44 ms (1.5B: 14) | — |
| Ample memory | at 512 MiB, same 70 misses as LRU | [13] |
| Scoring overhead | about 0.5 ms per request | [4] |

## Likely questions

Grouped in the order of the talk, so a question about one part of the talk
has its answer under that part, in the same words. Answer in one sentence
first, point at the card, give one piece of evidence, then stop. Most answers
below take 15–30 seconds.

### The question and the banner ([1])

- **What is the KV cache, and why care?** It is the attention state the
  model keeps for a conversation so it doesn't reprocess the whole prompt.
  Rebuilding it for 4,096 tokens costs 164 ms on our GPU [3], and agents
  return to the same long prompt after every tool call.
- **Why not keep everything on GPU?** GPU memory is shared with other
  sessions. Under our 256 MiB budget something must be evicted; the
  question is what.
- **How is this different from vLLM and LMCache?** vLLM evicts by recency,
  and LMCache keeps a CPU copy. Neither knows when the agent will return or
  what a miss costs. We change only the order of GPU eviction.
- **What does the banner mean in plain words?** A prediction is only worth
  as much as the mistake it prevents. If keeping, restoring and recomputing
  cost the same, knowing when the agent returns is worth nothing; the wider
  the gap, the more it is worth.

### Why it is hard ([2], [3])

- **Is [2] what you trained on?** No. [2] is an earlier 25-session sample;
  the return table is fitted on 254 sessions and 26,814 gaps from August 30.
  Both fall the same way the longer a session waits.
- **Why a 10-second horizon?** It matches the fixed-TTL baseline, and the
  adaptive TTL is set to the same calibration coverage, its 84th-percentile
  gap per tool, so the comparison is fair. We did not tune the horizon.
- **Where does ΔC come from?** Profiled on this GPU: return time by prefix
  length for each path, median of 10 runs [3].

### What we built ([4]–[7])

- **How do you estimate p?** From a table fitted on the Aug 30 traces: for
  each tool category and time already waited, the share of gaps that ended
  within 10 seconds. Rare tools fall back to the pooled rate. It is frozen
  before testing and never sees the test days.
  - *If asked whether the same tool always gets the same p:* yes, at the same
    waiting time. It ignores the tool's arguments, which the trace
    anonymizes, so a one-second script and a five-minute test both count as
    Interpreter. That is why it reaches only AUC 0.72; using the agent's plan
    or tool arguments is our next step.
- **Why divide by size?** Freeing memory is what eviction buys, so value per
  byte is the knapsack rule. Without it, large prefixes crowd out many small
  ones, and misses rise from 108 to 162 of 192 [4].
- **What does the bound [5] say?** A policy gains at most the misses it
  avoids, times the cost of each miss, spread over all returns. So you can
  find the ceiling before building a predictor: measure the cost gap [3],
  and replay your trace with known return times. On all four runs the
  estimate is within 1.5 ms of the measured saving.
- **Why not decide offload versus drop as well?** With write-through, every
  prefix already has a CPU copy, so we only reorder GPU eviction. Choosing
  what to copy is the natural next step: a CPU admission rule.
- **How does it relate to prior work?** Our mean-duration baseline adapts
  InferCept's cost reasoning (saving divided by expected wait), and the TTL
  baselines stand for timeout-based retention. What we add is the bound,
  which explains when any of these can help, plus end-to-end measurements.
- **Why run requests one at a time?** To isolate cache effects. Tool gaps
  come from real traces and advance a logical clock, so policies see real
  gap lengths without waiting 97 minutes; GPU time is real. Concurrency and
  goodput are the main thing we did not test [13].

### Bottleneck one: recompute, not the policy ([8], [9])

- **"Recompute, not the policy": what do you mean?** Turning on the CPU
  tier is worth far more than any policy. It cuts LRU's mean return TTFT
  from 76.8 to 46.3 ms on Sep 5 and from 89.9 to 57.6 ms on Sep 4, 36–40%.
  The best any policy reaches with the tier off is 8 to 9% [8].
- **Isn't [8]/[9] just [3] again? Tier off is keep versus recompute, tier
  on is keep versus restore.** Yes, the two tier settings are the two gaps
  from [3], on purpose. [3] gives the price of one miss; it cannot say how
  many misses a policy can change. That count is what the replay measures,
  and it is the surprise: with GPU memory full, keeping one prefix means
  evicting another, so even perfect knowledge avoids only 6 to 8 net misses
  of 192 returns. Price times count is the bound, and the replay checks it:
  on all four runs the estimate is within 1.5 ms of the measured saving.
  Three results are not in [3] at all: timeouts lose, our predictor ties
  LRU even at the large gap, and the accuracy a predictor needs rises with
  the gap.
  - *If asked for the check:* tier on, estimate 0.7 vs measured 0.4–0.8 ms
    (Sep 5) and 1.8 vs 1.7 ms (Sep 4); tier off, 2.3 vs 3.8 and 3.0 vs
    3.9 ms. With a large gap the estimate runs low, because cost-aware
    ranking also trades cheap misses for expensive hits.
- **Why does everything collapse onto LRU with the tier on?** Because a miss
  then costs only a restore, 10 to 12 ms [11], so there is little left to
  save. And the restore is mostly fixed overhead: restoring even one 16-token
  block adds 12–22 ms, about as much as a whole prefix [3], so evicting part
  of a prefix costs nearly as much as evicting all of it.
  - *If asked where the restore time goes:* we measured end to end, not by
    component, so we have no split into lookup, PCIe transfer and
    scheduling. A component breakdown is a next step.
- **Why is the CPU-tier data noisy?** Restores from CPU vary in time: in one
  replay of Sep 4, identical work varied by up to 46 ms between repeated
  measurements [9]. That is why the main comparison runs with the tier off,
  where identical work repeats within 2.5 ms [8].
- **Why is mean-duration so bad on Sep 5 (−17%)?** It had 140 misses against
  LRU's 120. It ranks by each tool's mean wait, and gap times are heavy-
  tailed (median 8 s, maximum 97 min), so a mean is a fragile summary. We
  did not trace which tools caused it.

### Bottleneck two: with a CPU copy, memory, not prediction ([10])

- **Why can even perfect answers fix only 14 of LRU's 120 misses?** Because
  memory is full: keeping one prefix evicts another, so a better ranking
  mostly changes who misses, not how many. When memory is not tight, the
  ranking stops mattering: at 512 MiB, LRU and StateValue miss on exactly
  the same 70 of 192 returns [13].
- **Ours fixes none: why?** It reaches AUC 0.72, and with a CPU copy the bar
  is about 0.77: labels with one answer in five flipped avoid as many misses
  as perfect ones [10]. It has to beat recency, not chance, because LRU
  already knows that long-idle sessions return less often [2]. And it sees
  only the tool type and the time waited, not the tool's arguments.
- **What is on the x-axis of [10]? What is AUC?** How well a predictor
  tells sessions that will come back soon from those that won't: 1 is
  perfect, 0.5 is a coin flip. We make weaker predictors by flipping a share
  of the true answers; one in five flipped is AUC 0.77.
- **Why do timeouts lose?** When memory is full, LRU already evicts the
  oldest prefix. A timeout evicts earlier, so it can only add misses: it
  never turned a miss into a hit [8]. The 3–6% of memory it frees would help
  only if something else were waiting for it.

### Bottleneck three: without a CPU copy, accuracy ([11])

- **Why does one in five wrong match perfect with a CPU copy, but lose
  without one?** Each wrong eviction now costs a recompute, 62 to 73 ms,
  not a restore of 10 to 12 [11]. Without the tier, labels one in five wrong
  end with 10 more misses than LRU, where perfect answers have 6 fewer. A
  bigger gap makes prediction worth more, and mistakes cost more.
  - *If asked whether "behind LRU" is significant:* the miss count is clear,
    the time is not: −2.0 ms, 95% interval −5.2 to +1.1 ms over two
    replays. The safe claim is "no better than LRU, with more misses".
- **Is the 8.5% real? Is it significant?** Every policy replays the same
  returns, so comparisons are paired. With the tier off, known return times
  save 6.8 and 7.1 ms in two replays on different nodes (95% CI 4.0–9.8 ms),
  positive in all six cohorts [11]. Our fitted score's +0.8% is not
  distinguishable from LRU.
- **Would a better predictor fix it?** Only where misses are expensive, and
  there it has to be good. With a CPU tier even perfect information gains a
  median 2.7%. Without one, perfect information gains 8.5%, but labels one
  in five wrong (AUC 0.77) already fall behind LRU. Where the bar sits in
  that regime we have not measured.
- **So does return prediction help at all?** It does reduce misses: perfect
  answers remove 14 of 120. Whether that saves time depends on the gap:
  about 1 ms with a CPU copy, 8.5% without one [11]. And a bad prediction
  hurts more when misses are expensive: with 20–30% wrong answers and no
  CPU copy, the policy falls behind LRU.

### Takeaways and limits ([12], [13])

- **Your policy doesn't beat LRU. What is the contribution?** A way to find
  the bottleneck before building the predictor. The bound [5] gives the
  ceiling from the cost gap and a replay with known return times: 8.5%
  without a CPU copy, 2.7% with one. The bar for a predictor rises with the
  gap: one answer in five wrong is enough with a CPU copy and loses without
  one. And a negative result: timeouts never help.
- **"Copy to CPU first": so should you always offload?** No, and our own
  data shows why. The copy is not free: on the same returns, with the same LRU decisions, a GPU
  hit took 40.2 ms with the CPU tier on against 31.7 ms off on Sep 5, and
  45.9 against 31.5 ms on Sep 4, so 8.5 to 14.4 ms more per hit. A miss took
  50.0 against 103.8 ms (Sep 5) and 60.3 against 103.3 ms (Sep 4), so 43 to
  54 ms less. It paid off because LRU missed 62–81% of returns: the mean fell
  by 30 to 32 ms. This is the banner's rule applied to the copy itself: copy
  when the chance of a miss times the saving beats the chance of a hit times
  the overhead. Break-even is about 14% misses on Sep 5 and 25% on Sep 4, so
  with plenty of GPU memory, copying everything would cost more than it
  saves. CPU capacity was never the limit (about 1.6 of 4 GiB used).
  - *If asked where the hit overhead comes from:* every request goes through
    the LMCache connector and writes its new tokens to CPU. We did not split
    that overhead into lookup and store.
- **Why a 1.5B model? Does it have practical value?** The 1.5B model is a
  testbed, not the target. After the poster was printed, we ran the same
  cost profile on Qwen2.5-14B: same GPU, same inputs, same token capacity.
  At 4K tokens, keeping is 62 ms, restoring 107 and recomputing 1,187 (1.5B:
  23, 37 and 164). Two things change. The CPU copy matters far more:
  recompute is 11 times a restore, against 4.4 times at 1.5B. And what GPU
  retention can save on top of a CPU copy triples in milliseconds, from 14
  to 44 ms per avoided miss, but stays about the same relative to the
  request: a restore costs 1.7 times a keep, against 1.6. So "copy to CPU
  first, predict second" gets stronger with model size, and prediction's
  stake grows in milliseconds, not in percent. We have not replayed the
  policies on 14B.
  - *If asked why 1.5B in the first place:* it runs on one A6000 at 11–26
    minutes per replay, which gave us 43 paired comparisons and repeats
    across test days and both tier settings.
  - *If asked for the numbers:* KV per token is 28 KiB at 1.5B (a 4K prefix
    is 112 MiB) and 192 KiB at 14B (768 MiB); a 70B model would be about
    320 KiB (1.25 GiB, an estimate from its public config). The 14B gaps
    are tight: 10 paired samples per length, restore minus keep at 4K
    44.4 ms (IQR 43.3–45.3), recompute minus restore 1,079 ms (1,077–1,086).
  - *If asked what the bound predicts for 14B:* with the 14B gap and the 14
    misses that known returns avoided on Sep 5 with the tier on, about 14 ×
    44 ÷ 192 ≈ 3 ms per return. That is a projection, not a replay.
  - *What carries over:* the bound, the timeout argument and per-byte
    ranking. The method takes ΔC and M as measured inputs, so a new model
    only needs a new cost profile, which is exactly what the 14B run is.
    The ms, the percentages and the AUC ≈ 0.77 threshold do not carry over.
- **What about completion time and memory?** Completion time to the 32nd
  token follows TTFT; for example, known returns finish 11.7 ms sooner on
  Sep 4 with the tier off. Mean GPU KV is measured: timeouts hold 3–6% less.
  Goodput was not measured, because requests run one at a time.

### Skeptical questions

- **Isn't the oracle unfair?** It is a ceiling, not a competitor: it shows
  how much any predictor could ever gain.
- **Did you tune on the test days?** No. The model is fitted on Aug 30 only,
  cohorts are frozen before running, and the adaptive-TTL predictions were
  written down before the runs.
- **One model and one GPU; does it generalize?** The specific numbers don't;
  the principle does, because it is stated in terms of the cost gap and the
  returns a policy changes. Measure your own gap and you know your ceiling.

### Next steps

> A more accurate return predictor (for example from the agent's plan or
> tool arguments), concurrent serving with goodput, a CPU admission
> rule, and larger models where the gap is wider.
