# StateValue midterm — 5-minute speaker notes

Seven slides. Total time: 5:00. Slides and speaker notes are in English.

The deck separates proposed policy, implemented mechanisms, and measured evidence.

## 1. Tool waits create a cache-placement decision

Time: 0:00–0:35 (35 seconds)

When a coding agent calls a tool, its KV cache may sit idle until the tool returns. We can keep it on the GPU, keep a CPU copy, or discard it. These choices trade GPU capacity against recovery cost. The question is how to choose when return time is uncertain and other requests may need the same memory.

## 2. StateValue ranks expected recovery savings

Time: 0:35–1:15 (40 seconds)

StateValue gives each idle state a score. We estimate its chance of returning soon, multiply by the recovery time that retention could save, and divide by its size. Under GPU memory pressure, lower-value states would be released first. The savings depend on the fallback: CPU restoration or recomputation. This is our proposed policy; it has not yet been evaluated.

## 3. Estimating return probability from waiting gaps

Time: 1:15–2:00 (45 seconds)

We estimate return probability using timestamps from real agent traces. For an agent still waiting, we look at past waits that lasted that long and count how often a request arrived soon afterward. The curve shows that the observed frequency changes, but long waits have fewer examples. On held-out sessions, this simple estimate did not beat a constant probability. So the calculation is implemented, but a reliable return model remains open.

## 4. Native LRU is our reproducible baseline

Time: 2:00–2:30 (30 seconds)

Our serving baseline is vLLM's native block LRU, with an optional LMCache CPU tier. We fix the model, workloads, cache budgets, and generation settings. This gives us a reproducible reference for comparing fixed TTL, mean-duration cost-aware, and StateValue policies.

## 5. What we have built: system architecture

Time: 2:30–3:15 (45 seconds)

We built the Python harness shown in the middle. The replay runner sends fixed requests, reproduces tool gaps, and collects timings and cache metrics. The cache-control adapter executes the actions we specify, after checking that operations are idle. vLLM and LMCache handle inference, allocation, and transfers. Our controller currently works globally on an isolated prefix; automatic policy decisions and selective block control are still missing.

## 6. Profiling: recovery cost across prefix lengths

Time: 3:15–4:20 (65 seconds)

Here we compare GPU reuse, CPU restoration, and recomputation across context lengths. The main finding is that recomputation becomes much more expensive for longer contexts, while CPU restoration avoids much of that cost. So if a CPU copy exists, GPU retention should be valued against CPU restoration, not full recomputation.

GPU reuse is fastest for the returning request, but it occupies capacity other requests could use. We have measured recovery savings; the remaining question is whether those savings justify the GPU space under contention.

## 7. Milestones: prototype to policy evaluation

Time: 4:20–5:00 (40 seconds)

For P2, our baseline, controlled prototype, and profiling results are ready. By P3, we aim to fix the evaluation setup and show initial policy comparisons. P4 targets the main results, ablations, and a boundary case. The main policy risk is that prediction errors or transfer and decision overhead could erase the expected savings.

## Evidence sources

- `experiments/three_action_demo.json`: final action run, six trials and twelve requests.
- `runs/current-cu129/{probe-no-cpu-01,probe-cpu-01,probe-large-01}/summary.json`: native pressure probes.
- `docs/cache-actions.md`: controller scope and execution semantics.
- `runs/plans/native-lru-probe-v2.json`: frozen probe input.

The three-path engineering checks are summarized on the implementation slide, not presented as a research experiment.
Slide 3 estimates the probability term from observed gaps and reports a session-held-out forecast check; neither is a cache-policy evaluation.
Slide 6 reports repeated recovery-cost profiling; warmups are excluded, all measured samples are retained, and StateValue is not evaluated.
The 106-request trace is future work on the current machine.

Profiling source: `experiments/recovery_cost_profile/results.json`, `samples.csv`, and `README.md`.

Waiting source: `experiments/wait_gap_profile/results.json`, `gaps.csv`, `heldout_predictions.csv`, `README.md`.
Dataset attribution: Nixon et al. (2026), From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads; doi:10.5281/zenodo.23903440; CC-BY-4.0.
Field definition: https://github.com/HarvardMadSys/freeinference_agentic_trace#trace-format
