"""Control and time the existing CPU restore path in an owned live engine."""
import csv
import time

TOKEN_COUNTS = (0, 16, 64, 256, 1024, 2048, 4096)
PREFIX_TOKENS = 4096


class RecoveryTiming:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        connector = scheduler.connector
        self.originals = (
            (scheduler, "schedule", scheduler.schedule),
            (scheduler, "_update_from_kv_xfer_finished", scheduler._update_from_kv_xfer_finished),
            (connector, "get_num_new_matched_tokens", connector.get_num_new_matched_tokens),
            (connector, "update_state_after_alloc", connector.update_state_after_alloc),
        )
        self.base = None
        self.events = {}
        scheduler.schedule = self.schedule
        scheduler._update_from_kv_xfer_finished = self.transfer_finished
        connector.get_num_new_matched_tokens = self.lookup
        connector.update_state_after_alloc = self.allocated

    def start(self, base):
        self.base = base
        self.events.clear()

    def mark(self, name):
        if self.base is not None and name not in self.events:
            self.events[name] = (time.perf_counter() - self.base) * 1000

    def schedule(self, *args, **kwargs):
        output = self.originals[0][2](*args, **kwargs)
        if output.total_num_scheduled_tokens > 0:
            self.mark("prefill_scheduled")
        return output

    def transfer_finished(self, output):
        if output.finished_recving:
            self.mark("restore_ready")
        return self.originals[1][2](output)

    def lookup(self, *args, **kwargs):
        self.mark("lookup_start")
        result = self.originals[2][2](*args, **kwargs)
        if result[0] is not None:
            self.mark("lookup_resolved")
        return result

    def allocated(self, request, blocks, num_external_tokens):
        result = self.originals[3][2](request, blocks, num_external_tokens)
        if num_external_tokens:
            self.mark("restore_allocated")
        return result

    def metrics(self):
        self.base = None
        keys = ("lookup_start", "lookup_resolved", "restore_allocated", "restore_ready", "prefill_scheduled")
        return {name + "_ms": self.events.get(name) for name in keys}

    def close(self):
        for owner, name, original in self.originals:
            setattr(owner, name, original)


def invalidate_prefix_tail(controller, key, restore_tokens):
    context = controller.contexts[key]
    pool = controller.pool
    block_size = pool.hash_block_size
    if restore_tokens < 0 or restore_tokens > len(context["tokens"]) or restore_tokens % block_size:
        raise ValueError("Requested restore size must be aligned and within the prefix")
    if controller.scheduler.has_requests() or not context.get("cpu_copy"):
        raise RuntimeError("Tail invalidation requires an idle engine and confirmed CPU copy")
    count = restore_tokens // block_size
    ids = context["captured_prefix_blocks"]
    if len(ids) != len(context["tokens"]) // block_size:
        raise RuntimeError("Incomplete ordered prefix block capture")
    victims = ids[len(ids)-count:]
    if any(pool.blocks[i].ref_cnt or controller.owner(pool.blocks[i]) != key for i in victims):
        raise RuntimeError("Tail contains active or stale blocks")
    if victims:
        pool.evict_blocks(set(victims))
    if controller.residency()[key] != len(context["tokens"]) - restore_tokens:
        raise RuntimeError("Unexpected GPU prefix residency after tail invalidation")
    return len(victims)


def run_sweep(args, source, engine, controller, tier, request):
    steps = source["sessions"][0]["steps"]
    prefix = source["prompts"][steps[0]["prompt_ref"]][:PREFIX_TOKENS]
    suffix = source["prompts"][steps[-1]["prompt_ref"]][-16:]
    if len(prefix) != PREFIX_TOKENS or len(suffix) != 16:
        raise RuntimeError("Recovery sweep needs a 4096-token prefix and a 16-token suffix")
    timing = RecoveryTiming(controller.scheduler)
    rows = []
    try:
        for stage, rounds in (("warmup", args.sweep_warmups), ("measurement", args.sweep_repeats)):
            print(f"STAGE_BEGIN {stage}", flush=True)
            for repeat in range(rounds):
                rotation = repeat % len(TOKEN_COUNTS)
                amounts = TOKEN_COUNTS[rotation:] + TOKEN_COUNTS[:rotation]
                for position, amount in enumerate(amounts):
                    if not engine.reset_prefix_cache():
                        raise RuntimeError("Recovery sweep cold reset refused")
                    tier.clear()
                    key = "profile"
                    controller.reset("lru", {key: dict(tokens=prefix, tool_type="unknown", capture_prefix_blocks=True)})
                    label = f"sweep-{stage}-{repeat}-{amount}"
                    prime = request(prefix, label+"-prime", key, True)
                    if prime["total_cached_tokens"] or prime["preemptions"]:
                        raise RuntimeError("Recovery primer must be cold and unpreempted")
                    invalidated = invalidate_prefix_tail(controller, key, amount)
                    row = request(prefix + suffix, label, key, False, timing=timing)
                    if (row["cpu_restore_tokens"], row["gpu_hit_tokens"], row["computed_prefill_tokens"], row["preemptions"]) != (
                            amount, PREFIX_TOKENS-amount, len(suffix), 0):
                        raise RuntimeError(f"Unexpected recovery path for {label}: {row}")
                    if amount:
                        marks = [row[k+"_ms"] for k in ("lookup_start", "lookup_resolved", "restore_allocated",
                                                        "restore_ready", "prefill_scheduled")]
                    else:
                        if row["restore_allocated_ms"] is not None or row["restore_ready_ms"] is not None:
                            raise RuntimeError("GPU control unexpectedly used the restore path")
                        marks = [row[k+"_ms"] for k in ("lookup_start", "lookup_resolved", "prefill_scheduled")]
                    if any(t is None for t in marks) or not marks == sorted(marks) or marks[-1] > row["ttft_ms"]:
                        raise RuntimeError(f"Missing or unordered timing checkpoints: {label}: {marks}")
                    row.update(stage=stage, repeat=repeat, position=position, target_cpu_tokens=amount,
                               invalidated_blocks=invalidated)
                    rows.append(row)
                    with (args.output/"requests.csv").open("a") as f:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        if len(rows) == 1:
                            writer.writeheader()
                        writer.writerow(row)
                print(f"SWEEP_DONE {stage} round={repeat} conditions={len(amounts)}", flush=True)
    finally:
        timing.close()
    return dict(passed=True, measurement_requests=args.sweep_repeats*len(TOKEN_COUNTS),
                excluded_warmup_requests=args.sweep_warmups*len(TOKEN_COUNTS), primer_requests=len(rows))
