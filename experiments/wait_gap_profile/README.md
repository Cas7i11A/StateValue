# Tool-related waiting gaps

How long does an agent take to send its next request after a tool call? A gap
runs from the end of one request to the start of the next tool-triggered
request in the same turn, with the same model and provider and no subagents.
A batch of tool calls counts as one gap. The input is the local FreeInference
sample `data/freeinference/2026-05-17.jsonl.zst`. It yields 25 sessions,
1,375 requests and 1,224 eligible gaps (97 of them batched).

| Gap | Seconds |
|---|---:|
| Median | 8.1 |
| Mean | 25.7 |
| P90 | 41.2 |
| P95 | 74.7 |
| Max | 5,834 (97 min) |

| Tool category | Gaps | P50 | P90 |
|---|---:|---:|---:|
| Search | 42 | 2.4 s | 9.1 s |
| Interpreter | 86 | 7.9 s | 50.3 s |
| Wait/Poll | 98 | 22.4 s | 69.0 s |

**Conditional return.** The chance of a request within the next 10 s is 55.5%
at t = 0 and 48.3% after 10 s of waiting. After 30 s it is 32.5%, from 191
gaps in 12 sessions. Session-bootstrap intervals are wide and overlap
(`conditional_rates.csv`, `conditional_return.pdf`). In a leave-one-session-out
check, an elapsed-time-only forecast does not beat a constant rate (macro
Brier 0.2360 vs 0.2352 at H = 10 s). This motivated conditioning on the tool
category and, later, on the session's own pace.

The trace's tool latency fields equal these request gaps, so they are not
independent tool runtimes. Sessions that end on a tool call (3) are counted
separately, not as non-returns.

Run: `python scripts/wait_gap_profile.py data/freeinference/2026-05-17.jsonl.zst --output DIR`.
`analysis_source.py` is the analysis source as run.

Data: Nixon et al. (2026), *From Requests to Sessions: A Large-Scale
Characterization of Human-Driven Agentic Workloads*, doi:10.5281/zenodo.23903440,
CC-BY-4.0 ([dataset](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace)).
