# Offline StateValue prototype

See [StateValue policy guide](../../docs/statevalue-policy.md) for features, formulas,
commands and serving limitations.

- `return_model.json`: lookup table fitted to 1,224 completed gaps from 25
  source sessions, with source/code hashes and a separate session-held-out
  diagnostic. 528 rows have past command-template history.
- `example_states.json`: constructed idle-state metadata, **not** live trace
  measurements. Costs use the previous RTX A6000 recovery profile.
- `example_plan.json`: a pressure plan requesting 224 MiB. It selects offload
  for the backed 4,096-token state, discard for the unbacked 4,096-token state,
  and retain for the high-value 512-token state. All states are evictable;
  retention follows score ordering rather than a protected-state flag.

H=10 seconds, minimum risk support 20 gaps / 3 source sessions; fixed elapsed
landmarks 0, .5, 1, 2, 5, 10, 30, 60, 120 seconds. No tuning search was run.
Session-macro Brier: constant 0.23518, pooled elapsed 0.23602, tool+elapsed
0.21886, tool+elapsed+history 0.20346. This is retrospective forecast evidence,
not a StateValue-vs-LRU experiment or a statistically established improvement.

No GPU services were launched for this prototype. Multi-state plans remain
offline until selective cache control is integrated. The isolated executor
bridge has only been tested with a mock controller in this change.
