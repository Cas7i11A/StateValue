# Live partial CPU restoration sweep

The sweep uses the same RTX A6000 serving runtime and pinned Qwen2.5-1.5B
checkpoint as the policy replays. Each trial cold-primes a fixed 4096-token
prefix, confirms completed LMCache storage, and invalidates exactly the
selected tail of idle GPU blocks. The returning request adds a fixed 16-token
suffix and generates 32 tokens. CPU and GPU hits are verified independently
of the intended tail action. Invalidation and initial CPU writes occur
before the timed return.

Seven restoration amounts run in rotated order over 14 measurement rounds
after two excluded warmup rounds. There are 98 measured returns, 14 warmup
returns and 112 separate cold primers. TTFT differences pair each return
with the full GPU control from the same round.

| Restored tokens | Median TTFT | Paired median TTFT extra | Allocation to restore ready | LMCache restore log |
|---:|---:|---:|---:|---:|
| 0 | 49.24 ms | 0.00 ms | — | 0.00 ms |
| 16 | 81.37 ms | 22.09 ms | 14.24 ms | 1.00 ms |
| 64 | 69.85 ms | 20.46 ms | 10.29 ms | 1.00 ms |
| 256 | 63.18 ms | 11.91 ms | 10.40 ms | 1.00 ms |
| 1024 | 83.67 ms | 26.34 ms | 10.48 ms | 2.00 ms |
| 2048 | 78.83 ms | 31.21 ms | 10.01 ms | 3.00 ms |
| 4096 | 88.25 ms | 30.44 ms | 20.16 ms | 4.50 ms |

One-block restoration is slower than the matched full GPU hit in 11 of
14 rounds. Its allocation-to-ready time is already 14.24 ms, even though the
server reports 1 ms. Across all amounts the median scheduled prefill to
first token interval stays near 32 ms. The results support a nonzero
cost associated with entering the restore path, as well as an increase
in the server's logged duration as more tokens are restored. TTFT is
variable and not monotonic across the middle amounts. This sweep does not
yield a universal fixed-cost estimate or attribute prior policy slowdowns
to a specific connector component.

Allocation to ready is measured from the connector's post-allocation state
update to the scheduler observing the completed receive. This interval
includes engine-side wait and polling and is not a pure copy time.
The rounded LMCache log duration can overlap other work and must not be
added to the engine interval. The scheduled prefill to first token
interval includes sampling and output processing.

A follow-up policy experiment could give extra retention value to keeping
a whole reusable prefix resident, where losing its first GPU block may
trigger CPU restoration. It should report the number of restores as well
as transferred tokens, and validate latency against native LRU on held-out
sessions.

Raw run: `runs/live-policy/recovery-sweep-01`. The figure and paired CSV
retain all measurements.
