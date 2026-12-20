"""Validate and plot the interleaved real-GPU paired policy experiment."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics

from statevalue.baselines.workload import digest
from statevalue.cache.cpu_tier import transfer_stats
from statevalue.cache.live_priority import MARGINAL_POLICY, ORACLE_NO_END_POLICY, ORACLE_NOISE, ORACLE_POLICY, SCORING_ONLY_POLICY
from statevalue.workloads.trace import file_sha256


def dump_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def summarize(rows):
    returns = [r for r in rows if r['role'] == 'return']
    number = lambda key, selected=returns: [float(r[key]) for r in selected]
    total = sum(int(r['prefix_tokens']) for r in returns)
    return dict(requests=len(rows), returns=len(returns),
                all_request_ttft_mean_ms=statistics.mean(number('ttft_ms', rows)),
                all_request_ttft_p95_ms=p95(number('ttft_ms', rows)),
                all_request_latency_mean_ms=statistics.mean(number('latency_ms', rows)),
                cpu_drain_ms_per_request=statistics.mean(number('cpu_drain_ms', rows)),
                decision_ms_p95=p95(number('decision_ms', rows)),
                return_ttft_mean_ms=statistics.mean(number('ttft_ms')),
                return_ttft_median_ms=statistics.median(number('ttft_ms')),
                return_ttft_p95_ms=p95(number('ttft_ms')),
                return_latency_mean_ms=statistics.mean(number('latency_ms')),
                return_latency_p95_ms=p95(number('latency_ms')),
                return_storage_inclusive_mean_ms=statistics.mean(number('storage_inclusive_latency_ms')),
                gpu_prefix_percent=100*sum(int(r['gpu_hit_tokens']) for r in returns)/total,
                cpu_prefix_percent=100*sum(int(r['cpu_restore_tokens']) for r in returns)/total,
                recomputed_prefix_tokens=sum(int(r['computed_prefill_tokens'])-16 for r in returns),
                computed_prefill_tokens=sum(int(r['computed_prefill_tokens']) for r in rows),
                cpu_store_tokens=sum(int(r['cpu_store_tokens']) for r in rows),
                cpu_restore_tokens=sum(int(r['cpu_restore_tokens']) for r in rows),
                returning_requests_with_cpu_restore=sum(int(r['cpu_restore_tokens']) > 0 for r in returns),
                # A miss is any return whose prefix is not fully on GPU (CPU restore or recompute).
                returning_requests_with_prefix_miss=sum(int(r['gpu_hit_tokens']) < int(r['prefix_tokens'])
                                                        for r in returns),
                cpu_store_server_ms_per_request=statistics.mean(number('cpu_store_server_ms', rows)),
                cpu_restore_server_ms_per_return=statistics.mean(number('cpu_restore_server_ms')),
                decision_ms_per_request=statistics.mean(number('decision_ms', rows)),
                hook_ms_per_request=statistics.mean(number('hook_ms', rows)),
                ttl_expired_blocks=sum(int(r.get('ttl_expired_blocks', 0)) for r in rows),
                evicted_blocks=sum(int(r['evicted_cached_blocks']) for r in rows),
                cpu_resident_bytes_max=max(int(r['cpu_resident_bytes']) for r in rows),
                cached_gpu_bytes_max=max(int(r['cached_gpu_bytes']) for r in rows),
                cuda_peak_allocated_bytes=max(int(r['torch_peak_allocated_bytes']) for r in rows),
                cuda_peak_reserved_bytes=max(int(r['torch_peak_reserved_bytes']) for r in rows))


def report(run, output):
    config = json.loads((run/'config.json').read_text())
    status = json.loads((run/'summary.json').read_text())
    workloads = json.loads((run/'workloads.json').read_text())
    trials = json.loads((run/'trials.json').read_text())
    rows = list(csv.DictReader((run/'requests.csv').open()))
    assert status['passed'] and config['kind'] == 'live_gpu_interleaved_policy_comparison'
    assert digest(workloads) == config['workload_sha256']
    assert len({r['label'] for r in rows}) == len(rows)
    for name, sha in config['sources'].items():
        assert file_sha256(run/'source'/name) == sha, name
    for name, sha in config['inputs'].items():
        assert file_sha256(Path(name)) == sha, name
    cpu_enabled = config['cpu_budget_bytes'] > 0
    for row in rows:
        n, gpu, cpu, computed = [int(row[k]) for k in ('prompt_tokens','gpu_hit_tokens','cpu_restore_tokens','computed_prefill_tokens')]
        assert gpu+cpu+computed == n
        assert int(row['output_tokens']) == 32 and int(row['preemptions']) == 0
        assert 0 < float(row['ttft_ms']) <= float(row['latency_ms'])
        if cpu_enabled:
            log = (run/'cpu-requests'/(row['label']+'.log')).read_text()
            stats = transfer_stats(log)
            assert stats['restore_tokens'] == cpu and stats['store_tokens'] == int(row['cpu_store_tokens'])
            if row['role'] == 'prime':
                assert gpu+cpu == 0 and stats['store_tokens'] >= int(row['prefix_tokens'])
            else:
                assert gpu+cpu == int(row['prefix_tokens']) and computed == 16
            assert int(row['cpu_resident_bytes']) < config['cpu_budget_bytes']
        else:
            # No CPU tier: a return either hits its prefix on GPU or recomputes the missing part.
            assert cpu == 0 and row['cpu_restore_status'] == 'cpu_tier_disabled'
            if row['role'] == 'prime':
                assert gpu == 0
            else:
                assert gpu <= int(row['prefix_tokens']) and computed == n - gpu and computed >= 16
    if config.get('functional_checks'):
        functional = json.loads((run/'functional-checks.json').read_text())
        assert functional['passed'] and set(functional['checks']) == {'fixed_ttl', 'mean_duration'}
    else:
        functional = None
    measured = [r for r in rows if r['stage'] == 'measurement']
    policies = config['policies']
    reference = config.get('reference_policy', 'lru')
    rounds = config.get('measurement_pairs_per_workload', 1)
    assert len(measured) == sum(len(w['events']) for w in workloads)*len(policies)*rounds == status['measurement_requests']
    assert len(trials) == (len(workloads)*rounds+1)*len(policies)
    for workload in workloads:
        orders = []
        for pair_round in range(rounds):
            members = [t for t in trials if t['stage']=='measurement' and t['seed']==workload['seed']
                       and t['scenario']==workload['mix'] and t.get('pair_round', 0)==pair_round]
            order = [t['policy'] for t in members]
            assert sorted(order) == sorted(policies)
            orders.append(order)
            for policy in policies:
                selected = [r for r in measured if int(r['seed']) == workload['seed']
                            and r['scenario'] == workload['mix'] and r['policy'] == policy
                            and int(r.get('pair_round', 0)) == pair_round]
                assert len(selected) == len(workload['events'])
                for row, event in zip(selected, workload['events']):
                    assert row['context'] == event['context'] and int(row['turn']) == event['turn']
                    assert float(row['synthetic_order_time_s']) == event['order_time_s']
                    assert int(row['prefix_tokens']) == len(workload['contexts'][event['context']]['tokens'])
                    assert row.get('first_policy', order[0]) == order[0]
        if config.get('arm_order') == 'counterbalanced':
            assert len(orders) == 2 and orders[0] == list(reversed(orders[1]))
    metrics, seed_metrics, pairs, length_metrics = [], [], [], []
    for mix in config['scenarios']:
        for policy in config['policies']:
            selected = [r for r in measured if r['scenario'] == mix and r['policy'] == policy]
            metrics.append(dict(scenario=mix, policy=policy, **summarize(selected)))
            wall_s = sum(t['wall_ms']/1000 for t in trials if t['stage']=='measurement' and t['scenario']==mix and t['policy']==policy)
            metrics[-1]['harness_requests_per_s'] = len(selected)/wall_s
            metrics[-1]['harness_output_tokens_per_s'] = sum(int(r['output_tokens']) for r in selected)/wall_s
            for length in sorted({int(r['prefix_tokens']) for r in selected}):
                length_metrics.append(dict(scenario=mix, policy=policy, prefix_tokens=length,
                                           **summarize([r for r in selected if int(r['prefix_tokens'])==length])))
            for seed in config['workload_seeds']:
                seed_metrics.append(dict(scenario=mix, policy=policy, seed=seed,
                                         **summarize([r for r in selected if int(r['seed']) == seed])))
        for seed in config['workload_seeds']:
            for pair_round in range(rounds):
                samples = [r for r in measured if r['scenario']==mix and int(r['seed'])==seed
                           and int(r.get('pair_round', 0)) == pair_round]
                by_policy = {p: summarize([r for r in samples if r['policy']==p]) for p in policies}
                a = by_policy[reference]
                for policy in policies:
                    if policy == reference:
                        continue
                    b = by_policy[policy]
                    pairs.append(dict(scenario=mix, seed=seed, policy=policy, reference_policy=reference, pair_round=pair_round,
                                      first_policy=samples[0]['policy'],
                                      ttft_mean_saving_ms=a['return_ttft_mean_ms']-b['return_ttft_mean_ms'],
                                      ttft_mean_saving_percent=100*(a['return_ttft_mean_ms']-b['return_ttft_mean_ms'])/a['return_ttft_mean_ms'],
                                      ttft_p95_saving_ms=a['return_ttft_p95_ms']-b['return_ttft_p95_ms'],
                                      latency_mean_saving_ms=a['return_latency_mean_ms']-b['return_latency_mean_ms'],
                                      gpu_prefix_change_pp=b['gpu_prefix_percent']-a['gpu_prefix_percent']))
    log = run.with_suffix('.log').read_text()
    measured_log = log.split('STAGE_BEGIN measurement',1)[-1]
    validation = dict(passed=True, completed_requests=len(rows), measurement_requests=len(measured),
                      warmup_requests=len(rows)-len(measured), returning_requests=sum(r['role']=='return' for r in measured),
                      verified_cpu_logs=len(rows) if cpu_enabled else 0, cpu_tier=config.get('cpu_cache_mode', 'lmcache'),
                      source_hashes_verified=len(config['sources']),
                      functional_checks_passed=bool(functional),
                      zero_preemptions=True, exact_token_accounting=True, paired_inputs_verified=True,
                      measurement_jit_warning_lines=sum('JIT' in line and ('WARNING' in line or 'compil' in line.lower()) for line in measured_log.splitlines()))
    if SCORING_ONLY_POLICY in policies:
        scoring_trials = [t for t in trials if t['stage'] == 'measurement' and t['policy'] == SCORING_ONLY_POLICY]
        scored_allocations = 0
        for trial in scoring_trials:
            assert not any(record['reordered'] for record in trial['allocations'])
            scored_allocations += sum(bool(record['scores']) for record in trial['allocations'])
        assert scored_allocations > 0, "The scoring-only arm did not exercise scoring"
        event_key = ('scenario', 'seed', 'pair_round', 'sequence')
        cache_fields = ('gpu_hit_tokens', 'cpu_restore_tokens', 'computed_prefill_tokens')
        paths = {
            policy: {tuple(r[field] for field in event_key): tuple(r[field] for field in cache_fields)
                     for r in measured if r['policy'] == policy}
            for policy in ('lru', SCORING_ONLY_POLICY)
        }
        assert paths['lru'] == paths[SCORING_ONLY_POLICY], "Scoring-only and LRU cache paths diverged"
        validation.update(scoring_only_allocations=scored_allocations,
                          lru_cache_path_matches=len(paths['lru']))
    for name, prefix in ((ORACLE_POLICY, 'oracle'), (ORACLE_NO_END_POLICY, 'oracle_no_end'),
                         *((n, n.removeprefix('statevalue_')) for n in ORACLE_NOISE)):
        if name not in policies:
            continue
        oracle_allocations = [record for trial in trials
                              if trial['stage'] == 'measurement' and trial['policy'] == name
                              for record in trial['allocations']]
        validation.update({f'{prefix}_scored_allocations': sum(bool(record['scores']) for record in oracle_allocations),
                           f'{prefix}_reordered_allocations': sum(record['reordered'] for record in oracle_allocations)})
    if MARGINAL_POLICY in policies:
        marginal_allocations = [record for trial in trials
                                if trial['stage'] == 'measurement' and trial['policy'] == MARGINAL_POLICY
                                for record in trial['allocations']]
        validation['marginal_reordered_allocations'] = sum(record['reordered'] for record in marginal_allocations)
        if config.get('marginal_audit'):
            audited = [record for record in marginal_allocations if 'marginal_audit' in record]
            assert audited, "Marginal audit found no pressured allocations"
            settings = {name: dict(exchange_allocations=0, counts=Counter())
                        for name in audited[0]['marginal_audit']}
            for record in audited:
                assert record['marginal_audit']['configured']['exchange'] == record['reordered']
                for name, audit in record['marginal_audit'].items():
                    settings[name]['exchange_allocations'] += audit['exchange']
                    settings[name]['counts'].update(audit['counts'])
            validation['marginal_audit'] = dict(pressured_allocations=len(audited), settings=settings)
    output.mkdir(parents=True, exist_ok=False)
    result = dict(config=config, validation=validation, metrics=metrics, seed_metrics=seed_metrics, length_metrics=length_metrics, paired=pairs,
                  functional_checks=functional,
                  analysis_source_sha256=file_sha256(Path(__file__)))
    (output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    for name, data in (('metrics',metrics),('seed_metrics',seed_metrics),('length_metrics',length_metrics),('paired',pairs),('requests',rows)):
        dump_csv(output/(name+'.csv'),data)
    figures(result, output)
    lines = ['# Interleaved real-GPU policy comparison', '',
             f'Paired comparisons use {reference} as the reference under sustained idle cache pressure with a common CPU tier.', '',
             f"Policies: {', '.join(policies)}. {config['model']['name'].split('/')[-1]} FP16, "
             f"{config['gpu_kv_bytes']/2**20:g} MiB GPU KV, "
             f"{config['cpu_budget_bytes']/2**30:g} GiB LMCache write-through CPU tier. "
             f"{len(workloads)} workloads ({rounds} paired replays per workload) of 16 independent sessions with three requests each. "
             f"{len(measured)} measured requests ({validation['returning_requests']} returning), "
             f"plus {validation['warmup_requests']} excluded warmup requests. All requests generate 32 tokens. "
             "GPU/CPU token sources are checked against completed CPU transfer logs.", '',
             '| Mix | Policy | Return mean TTFT (ms) | Return p95 TTFT (ms) | GPU prefix (%) | CPU prefix (%) |',
             '|---|---|---:|---:|---:|---:|']
    for r in metrics:
        lines.append(f"| {r['scenario']} | {r['policy']} | {r['return_ttft_mean_ms']:.2f} | {r['return_ttft_p95_ms']:.2f} | {r['gpu_prefix_percent']:.1f} | {r['cpu_prefix_percent']:.1f} |")
    if config.get('marginal_audit'):
        lines += ['', 'This diagnostic run includes instrumented counterfactual calculations in the marginal arm. Use its candidate and rejection counts for diagnosis, and use audit-free runs for latency comparisons.']
    lines += ['', f'Positive paired savings favor the named policy over {reference}. Seed results in paired.csv describe workload variation. Arm order is recorded in trials.json and may introduce time effects.', '',
              config['workload'] + '. ' + config['ordering'], '',
              'Policy, probability model, recovery profile, GPU budget, and CPU admission are frozen. StateValue changes only idle, zero-reference GPU victim priority. All arms already have CPU copies, so GPU eviction leads to CPU restoration; discard is not exercised for returning prefixes. This experiment cannot establish optimal three-action admission. Retain is a priority, not a pin. Shared-prefix ownership, concurrent serving, CPU capacity pressure, and fresh offload admission costs remain outside scope.', '',
              'TTFT measures the request path through its first token and includes the TTL check before submission when enabled. It excludes external queueing, cache reset, initial CPU storage and between-request verification. Storage-inclusive completion includes CPU drain and verification. Harness throughput includes request checks, status polling and per-request log persistence; it is not concurrent serving capacity. CPU server durations are rounded transfer-path measurements, not isolated PCIe costs. GPU occupancy is logical cache residency; the CUDA pool remains allocated. The scorer uses an earlier recovery profile rather than fitting to these results.', '',
              f'Raw data, exact allocation decisions, frozen workloads, source snapshot and service logs: `{run}`.', '']
    (output/'README.md').write_text('\n'.join(lines))
    return result


def figures(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':10,'text.color':'#142536','axes.labelcolor':'#142536',
                         'xtick.color':'#142536','ytick.color':'#142536','figure.facecolor':'#F7F8FA','axes.facecolor':'#F7F8FA'})
    fig, axes = plt.subplots(2,2,figsize=(11,7.5))
    colors = ['#142536','#0A7E80','#BD7E24','#6266A4','#9C4A6B','#5D8A3A']
    names = dict(lru='LRU', statevalue='StateValue', fixed_ttl='Fixed TTL', adaptive_ttl='Adaptive TTL', mean_duration='Mean duration',
                 statevalue_score_only='LRU + StateValue scoring',
                 statevalue_marginal='Marginal StateValue',
                 statevalue_oracle='StateValue with oracle returns',
                 statevalue_oracle_no_end='Oracle returns, no session end',
                 statevalue_oracle_eps10='Oracle, 10% labels flipped',
                 statevalue_oracle_eps20='Oracle, 20% labels flipped',
                 statevalue_oracle_eps30='Oracle, 30% labels flipped',
                 statevalue_no_size='StateValue without size normalization',
                 statevalue_tail_fix='StateValue with tail fix',
                 statevalue_seq='StateValue, sequence model',
                 statevalue_fixed_probability='StateValue with fixed probability',
                 statevalue_full_prefix='StateValue + whole prefix bonus')
    mixes = result['config']['scenarios']
    mix_labels = [dict(uniform='Uniform 4096', mixed='Mixed lengths', heldout_trace='Held-out trace')[m] for m in mixes]
    policies = result['config']['policies']
    reference = result['config'].get('reference_policy', 'lru')
    width = .72 / len(policies)
    for ax, field, title in zip(axes[0], ['return_ttft_mean_ms','return_ttft_p95_ms'], ['Mean return TTFT','p95 return TTFT']):
        for j,p in enumerate(policies):
            vals = [next(r[field] for r in result['metrics'] if r['scenario']==m and r['policy']==p) for m in mixes]
            bars=ax.bar(np.arange(len(mixes))+(j-(len(policies)-1)/2)*width, vals, width, label=names[p], color=colors[j])
            ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
        ax.set_xticks(range(len(mixes)),mix_labels); ax.set_ylabel('Milliseconds'); ax.set_title(title)
        ax.set_ylim(0,ax.get_ylim()[1]*1.16)
    handles, legend_labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc='upper center', bbox_to_anchor=(.5,.925),
               ncol=len(policies), frameon=False, fontsize=9)
    ax=axes[1,0]
    labels=[]; gpu=[]; cpu=[]
    short_names = dict(lru='LRU', statevalue='SV', fixed_ttl='TTL', adaptive_ttl='Adapt TTL', mean_duration='Mean', statevalue_no_size='SV without size', statevalue_tail_fix='SV tail fix', statevalue_seq='SV seq',
                       statevalue_score_only='LRU + scoring',
                       statevalue_marginal='Marginal SV',
                       statevalue_oracle='Oracle SV',
                       statevalue_oracle_no_end='Oracle SV no end',
                       statevalue_oracle_eps10='Oracle 10%',
                       statevalue_oracle_eps20='Oracle 20%',
                       statevalue_oracle_eps30='Oracle 30%',
                       statevalue_fixed_probability='SV fixed probability',
                       statevalue_full_prefix='SV whole prefix')
    for m in mixes:
        for p in policies:
            row=next(r for r in result['metrics'] if r['scenario']==m and r['policy']==p)
            labels.append(dict(uniform='Uniform', mixed='Mixed', heldout_trace='Trace')[m]+'\n'+short_names[p])
            gpu.append(row['gpu_prefix_percent']); cpu.append(row['cpu_prefix_percent'])
    ax.bar(range(len(labels)),gpu,color='#0A7E80',label='GPU reuse')
    ax.bar(range(len(labels)),cpu,bottom=gpu,color='#7B8FA2',label='CPU restoration')
    ax.set_xticks(range(len(labels)),labels,fontsize=7); ax.set_ylim(0,120); ax.set_ylabel('Prefix tokens (%)'); ax.set_title('Returning-prefix recovery path'); ax.legend(fontsize=8)
    ax=axes[1,1]
    for j,p in enumerate(p for p in policies if p != reference):
        for k,m in enumerate(mixes):
            selected = [r for r in result['paired'] if r['scenario']==m and r['policy']==p]
            offset = (j-(len(policies)-2)/2)*.17
            ax.scatter([k+offset]*len(selected), [r['ttft_mean_saving_percent'] for r in selected],
                       color=colors[j+1], s=34, label=names[p] if k==0 else None)
    ax.axhline(0,color='#7B8FA2',linewidth=1)
    ax.set_xticks(range(len(mixes)),mix_labels)
    ax.set_xlim(-.4,len(mixes)-.6)
    ax.set_ylabel('Mean TTFT reduction (%)')
    ax.set_title(f'Paired replays vs {names[reference]}')
    ax.legend(fontsize=8, loc='upper center', ncol=len(policies)-1)
    ax.margins(y=.20)
    fig.suptitle('Interleaved idle-cache pressure',fontsize=15)
    config = result['config']
    fig.text(.5,.015, f"16 sessions × 3 requests · {len(config['workload_seeds'])} seeds · "
             f"{config['gpu_kv_bytes']/2**20:g} MiB GPU KV · {config['cpu_budget_bytes']/2**30:g} GiB CPU",
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.89))
    for extension in ('pdf','png','svg'):
        fig.savefig(output/('live_policy_comparison.'+extension),dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=report(args.run,args.output)
    print(json.dumps(result['validation'],indent=2))

if __name__=='__main__':
    main()
