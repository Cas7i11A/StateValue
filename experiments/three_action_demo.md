# Three-action midterm demo

On 2026-11-05 (America/New_York), the global single-prefix controller passed
two rounds of retain, offload and discard on the RTX A6000 / CUDA 12.9 deployment.
All 12 requests succeeded and all six action trials passed, with zero active
preemptions. The final source hashes and measurements are preserved in
[three_action_demo.json](three_action_demo.json).

Each trial cold-clears both tiers and primes a frozen 4096-token prefix. It
then applies the chosen action and submits the identical prefix plus a fixed
16-token suffix; generation is fixed at 32 tokens, seed 42.

| Action | GPU hits | CPU hits / retrieved | Computed prefill tokens |
| --- | ---: | ---: | ---: |
| Retain (both rounds) | 4096 | 0 / 0 | 16 |
| Offload (both rounds) | 0 | 4096 / 4096 | 16 |
| Discard (both rounds) | 0 | 0 / 0 | 4112 |

All actions begin with completed CPU storage and no in-flight request/session,
read/write lock, or temporary CPU object. Offload leaves the CPU copy intact;
discard verifies zero CPU objects/used bytes after clearing. GPU reset success
is checked explicitly. The final regression suite has 36 passing tests.

This demonstrates controllable reuse paths, not a complete three-action policy:
retention is not pinned under pressure, offload uses the connector's already
stored copy, and discard globally invalidates caches rather than targeting a
session. Reset does not shrink the reserved CUDA KV pool. No TTL, mean-duration
or StateValue decisions are implemented by this demo. Timing fields are
functional observations, not a controlled performance comparison.

Reproduce using [Cache-action guide](../docs/cache-actions.md). Raw logs, HTTP
acknowledgements, per-request metrics and source snapshots are in
`runs/action-control/demo-02/`; that directory is ignored by Git. Test output
is in its `tests.log`. Both services were stopped after validation and the
ports were checked closed.
