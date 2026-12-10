# Three-action control demo

This is a functioning **global, isolated, single-prefix** action controller for
midterm validation. It reuses the CUDA 12.9 vLLM/LMCache deployment and does not
modify either package. It is not a per-session cache manager or a StateValue policy.

## Actions and evidence

Each trial starts with empty GPU prefix and CPU caches, computes the same frozen
4096-token A prefix, and confirms at least 4096 tokens of CPU storage. With no
other requests in flight, the controller executes one chosen action and queries
A plus a fixed 16-token suffix (4112 input tokens, 32 generated tokens, seed 42).

| Action | Execution | Required measured reuse behavior |
| --- | --- | --- |
| `retain` | Leave the GPU prefix cache intact | 4096 GPU hit tokens, 0 CPU hit/retrieval tokens, 16 prefill tokens |
| `offload` | Confirm completed CPU storage; invalidate GPU prefix cache only | 0 GPU hits, 4096 CPU hit and log-confirmed retrieval tokens, 16 prefill tokens |
| `discard` | Invalidate GPU prefix cache, then clear CPU L1 | 0 GPU/CPU hits or retrievals, 4112 prefill tokens |

All trials also require exact input/output token counts and zero active-request
preemptions. Missing metrics fail acceptance. Latency alone is not action evidence.

Important semantics:

- Retain is a no-op in this isolated workload. It does **not** pin or protect
  blocks against concurrent capacity pressure.
- LMCache stores a CPU copy during priming. Offload reuses this completed copy;
  the action does not initiate a fresh GPU-to-CPU transfer.
- GPU reset invalidates prefix lookup. It does **not** release the CUDA KV pool
  to the OS, zero the KV bytes, or prove a physical transfer.
- Discard clears **all** CPU L1 entries and GPU prefix lookup, not a selected
  session. No L2 tier is allowed in this demo.
- The suffix avoids the final-block cache-hit boundary and differs from the
  generated continuation. The repeated input is frozen independently of output.

## Run

From an allocated GPU node with the environment installed:

```bash
cd ~/statevalue/StateValue
source environment/activate-cu129.sh
python scripts/action_demo.py --output runs/action-control/my-demo-01
```

By default all three actions run twice. For a shorter or individual demo:

```bash
python scripts/action_demo.py --actions offload --repeats 1 \
  --output runs/action-control/my-offload-01
```

Choose a new output directory every time. The runner refuses ports 5555, 8000
or 8080 already in use, serializes cooperating demos with a file lock, starts its
own two services, and stops only those services in `finally`. Do not send any
other requests to these services during a demo.

Only the owned demo vLLM process receives `VLLM_SERVER_DEV_MODE=1`, needed for
`POST /reset_prefix_cache`. Normal baseline startup does not enable it. All HTTP
and cache ports bind to loopback.

The controller requires three consecutive idle observations: no running/waiting
vLLM requests, no active LMCache sessions, and no CPU read/write locks or
temporary objects. GPU reset must return `success=true`; held blocks cause a
bounded retry. CPU clear runs only afterward and must leave zero objects and
zero used CPU bytes. LMCache's clear API currently force-clears internally even
when `force=false`, which is why isolated ownership and quiescence are required.

## Code and output

- `statevalue/cache/actions.py`: action execution, quiescence checks, acknowledgements,
  and evidence-based acceptance.
- `statevalue/demos/actions.py`: owned service lifecycle, frozen inputs, CPU storage
  confirmation, repeated trials, version/source capture and failure records.
- `summary.json`: per-action measurements and acceptance; exit code 0 only
  when every requested trial passed and cleanup succeeded.
- `events.jsonl`: ordered request/action/acknowledgement records and raw request
  results; CPU status before and after each action.
- `*-before.prom`, `*-after.prom`, `*-cpu.log`: raw metric and retrieval evidence.
- `config.json`, `workload.json`, `source/`, `services/`,
  `service-lifecycle.json`: reproducibility and service cleanup records.

Raw output is ignored by Git. Keep the compact validated result under
`experiments/` for a transferable midterm artifact. These are functional tests,
not a latency benchmark: first-use JIT and action ordering may affect timings.

## Validated result (2026-11-05, America/New_York)

Final run: `runs/action-control/demo-02/`. All 6 trials (two per action) and all
12 priming/reuse requests passed. The 36-test regression suite passed. Each
action produced exactly the token counts in the table above, with zero active
preemptions. The discard receipt records zero CPU objects and used bytes before
the reuse request; offload retains the CPU objects and restores the full prefix.

The tested source hashes match the final implementation. Both owned services
were stopped, all three ports were closed, and GPU usage returned to 1 MiB.
See [the compact result](../experiments/three_action_demo.json) and
[experiment notes](../experiments/three_action_demo.md). The earlier `demo-01`
also passed six trials; the final run includes the active-session guard.
