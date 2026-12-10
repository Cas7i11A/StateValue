"""Profile observed tool-related request gaps, with session-held-out diagnostics.

These are completed request gaps, not independent tool runtimes or non-return
probabilities. No tool latency/outcome is used as a prediction feature.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import shutil
import statistics

from statevalue.workloads.trace import convert_session, file_sha256, number, open_trace
from statevalue.workloads.replay import percentile

SOURCE_URL = "https://github.com/HarvardMadSys/freeinference_agentic_trace#trace-format"
DEFAULT_AGES = [0, .5, 1, 2, 5, 10, 30, 60, 120]
DEFAULT_HORIZONS = [1, 10]
PREDICTION_AGES = [0, 1, 5, 10, 30]


def extract(paths):
    rows, sessions, seen = [], [], set()
    audit, exclusions = Counter(), Counter()
    for path in paths:
        with open_trace(path) as stream:
            for line in stream:
                if not line.strip():
                    continue
                audit["source_records"] += 1
                try:
                    session = json.loads(line)
                except json.JSONDecodeError:
                    exclusions["invalid_json"] += 1
                    continue
                if (not isinstance(session, dict) or not session.get("week") or not session.get("session_id")
                        or not isinstance(session.get("requests"), list)):
                    exclusions["invalid_session"] += 1
                    continue
                sid = f"{session['week']}:{session['session_id']}"
                if sid in seen:
                    exclusions["duplicate_source_session"] += 1
                    continue
                seen.add(sid)
                requests = session["requests"]
                audit["source_requests"] += len(requests)
                meta = dict(session_id=sid, eligible_gaps=0, terminal_tool_without_next_request=False)
                if requests and isinstance(requests[-1], dict) and requests[-1].get("tool_calls"):
                    audit["terminal_tool_without_next_request"] += 1
                    meta["terminal_tool_without_next_request"] = True
                    end, last_end = session.get("end_ms"), requests[-1].get("end_ms")
                    meta["recorded_terminal_followup_s"] = ((end-last_end)/1000
                            if number(end) and number(last_end) and end >= last_end else None)
                for index, (left, right) in enumerate(zip(requests, requests[1:])):
                    audit["adjacent_pairs"] += 1
                    try:
                        pair = convert_session(dict(session, requests=[left, right]), allow_tool_batches=True)
                    except ValueError as exc:
                        exclusions[str(exc)] += 1
                        continue
                    gap = pair["steps"][0]["gap_after_s"]
                    tools = left["tool_calls"]
                    latencies = [tool.get("latency_ms") for tool in tools]
                    all_known = all(number(x) for x in latencies)
                    agreement = (all(abs(x-gap*1000) < .001 for x in latencies) if all_known else None)
                    row = dict(session_id=sid, gap_index=index, gap_s=gap,
                               tool_count=len(tools), category="batch" if len(tools)>1 else str(tools[0].get("category") or "unknown"),
                               reported_latency_matches_gap=agreement)
                    rows.append(row); meta["eligible_gaps"] += 1
                    audit["eligible_gaps"] += 1
                    audit["batch_gaps" if len(tools)>1 else "single_call_gaps"] += 1
                    if agreement is not None:
                        audit["gaps_with_all_tool_latencies_known"] += 1
                        audit["gaps_with_all_tool_latencies_equal_to_gap"] += int(agreement)
                sessions.append(meta)
    return rows, sessions, dict(audit), dict(exclusions)


def distribution(values):
    if not values or any(not number(x) for x in values):
        raise ValueError("Require finite nonnegative completed gaps")
    return dict(n=len(values), mean_s=statistics.mean(values), min_s=min(values), max_s=max(values),
                median_s=statistics.median(values), p25_s=percentile(values,.25),
                p75_s=percentile(values,.75), p90_s=percentile(values,.90),
                p95_s=percentile(values,.95), p99_s=percentile(values,.99))


def conditional(rows, ages, horizons, min_risk=30, min_sessions=10):
    points=[]
    for horizon in horizons:
        for age in ages:
            risk=[r for r in rows if r["gap_s"] > age]
            successes=[r for r in risk if r["gap_s"] <= age+horizon]
            grouped=defaultdict(list)
            for r in risk:
                grouped[r["session_id"]].append(int(r["gap_s"]<=age+horizon))
            points.append(dict(horizon_s=horizon,elapsed_s=age,risk_gaps=len(risk),risk_sessions=len(grouped),
                returned_within_horizon=len(successes),estimate=len(successes)/len(risk) if risk else None,
                session_equal_estimate=statistics.mean(statistics.mean(v) for v in grouped.values()) if grouped else None,
                supported=len(risk)>=min_risk and len(grouped)>=min_sessions))
    return points


def bootstrap_intervals(rows, points, draws=1000, seed=42):
    grouped=defaultdict(list)
    for row in rows: grouped[row["session_id"]].append(row["gap_s"])
    ids=sorted(grouped)
    counts=[]
    for point in points:
        t,h=point["elapsed_s"],point["horizon_s"]
        counts.append([(sum(g>t for g in grouped[s]),sum(t<g<=t+h for g in grouped[s])) for s in ids])
    samples=[[] for _ in points];rng=random.Random(seed)
    for _ in range(draws):
        weights=Counter(rng.choices(range(len(ids)),k=len(ids)))
        for index,cells in enumerate(counts):
            n=sum(cells[j][0]*w for j,w in weights.items())
            k=sum(cells[j][1]*w for j,w in weights.items())
            if n: samples[index].append(k/n)
    for p,values in zip(points,samples):
        p.update(cluster_bootstrap_low=percentile(values,.025),cluster_bootstrap_high=percentile(values,.975),
                 bootstrap_valid_draws=len(values))


def heldout_check(rows, horizons, ages=PREDICTION_AGES, min_risk=30, min_sessions=10):
    """Retrospective LOSO: the held-out session never contributes training labels."""
    sessions=sorted({r["session_id"] for r in rows});predictions=[];skipped=0
    for sid in sessions:
        train=[r for r in rows if r["session_id"]!=sid]
        test=[r for r in rows if r["session_id"]==sid]
        mean=statistics.mean(r["gap_s"] for r in train) if train else 0
        for horizon in horizons:
            constant=(sum(r["gap_s"]<=horizon for r in train)+1)/(len(train)+2)
            mean_exponential=-math.expm1(-horizon/mean) if mean>0 else 1.0
            for age in ages:
                risk=[r for r in train if r["gap_s"]>age]
                risk_sessions=len({r["session_id"] for r in risk})
                if len(risk)<min_risk or risk_sessions<min_sessions:
                    skipped+=1;continue
                p=(sum(r["gap_s"]<=age+horizon for r in risk)+1)/(len(risk)+2)
                for row in test:
                    if row["gap_s"]<=age:continue
                    predictions.append(dict(session_id=sid,gap_index=row["gap_index"],elapsed_s=age,horizon_s=horizon,
                        label=int(row["gap_s"]<=age+horizon),constant_frequency=constant,
                        mean_exponential=mean_exponential,elapsed_conditional=p,
                        training_risk_gaps=len(risk),training_risk_sessions=risk_sessions))
    report=[]
    for horizon in horizons:
        selected=[r for r in predictions if r["horizon_s"]==horizon]
        session_scores={}
        for sid in sessions:
            examples=[r for r in selected if r["session_id"]==sid]
            if not examples:continue
            session_scores[sid]={name:statistics.mean((r[name]-r["label"])**2 for r in examples)
                                 for name in ("constant_frequency","mean_exponential","elapsed_conditional")}
        metrics={name:dict(macro_session_brier=statistics.mean(v[name] for v in session_scores.values()) if session_scores else None,
                          pooled_example_brier=statistics.mean((r[name]-r["label"])**2 for r in selected) if selected else None)
                 for name in ("constant_frequency","mean_exponential","elapsed_conditional")}
        differences=[v["constant_frequency"]-v["elapsed_conditional"] for v in session_scores.values()]
        report.append(dict(horizon_s=horizon,evaluation_examples=len(selected),heldout_sessions=len(session_scores),
            metrics=metrics,macro_brier_saving_vs_constant=statistics.mean(differences) if differences else None,
            sessions_improved=sum(d>1e-12 for d in differences),sessions_worsened=sum(d< -1e-12 for d in differences),
            sessions_tied=sum(abs(d)<=1e-12 for d in differences),session_scores=session_scores))
    return dict(method="leave-one-source-session-out",landmark_ages_s=ages,results=report,
                skipped_training_landmarks=skipped,
                note="Exploratory retrospective diagnostic on completed gaps; not chronological/user-held-out or deployment validation. "
                     "Mean-exponential adds an exponential assumption and is not the mean-duration cache policy. "
                     "Landmark examples within a session are correlated; macro scores weight each tested session equally."),predictions


def csv_write(path,rows):
    if not rows:return
    with path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def figures(result,rows,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from bisect import bisect_right
    plt.rcParams.update({'font.size':11,'text.color':'#142536','axes.labelcolor':'#142536',
                         'xtick.color':'#142536','ytick.color':'#142536','svg.fonttype':'none'})
    durations=sorted(r['gap_s'] for r in rows); groups=defaultdict(list)
    for r in rows:groups[r['session_id']].append(r['gap_s'])
    groups={k:sorted(v) for k,v in groups.items()}
    positive=[g for g in durations if g>0]
    xs=sorted(set([max(min(positive)*.8,.001)]+positive))
    survival=[(len(durations)-bisect_right(durations,x))/len(durations) for x in xs]
    equal=[statistics.mean((len(v)-bisect_right(v,x))/len(v) for v in groups.values()) for x in xs]
    single=sorted(r['gap_s'] for r in rows if r['tool_count']==1)
    ss=[(len(single)-bisect_right(single,x))/len(single) for x in xs]
    fig,ax=plt.subplots(figsize=(9,4.8),facecolor='#F7F8FA')
    ax.step(xs,survival,where='post',color='#0A7E80',lw=2,label=f"Gap-weighted (n={len(durations):,})")
    ax.step(xs,equal,where='post',color='#142536',lw=1.6,ls='--',label='Equal weight per source session')
    ax.step(xs,ss,where='post',color='#7B8FA2',lw=1.3,ls=':',label=f'Single-call sensitivity (n={len(single):,})')
    ax.set_xscale('log');ax.set_ylim(0,1.03);ax.set_xlabel('Observed tool-related request gap (seconds, log scale)')
    ax.set_ylabel('Fraction of completed gaps longer than t')
    ax.set_title('Observed waiting gaps have a long tail',loc='left',weight='bold',pad=14)
    ax.grid(alpha=.15);ax.legend(frameon=False)
    for side in ('top','right'):ax.spines[side].set_visible(False)
    fig.text(.11,.015,'One local input file; completed serial tool-related transitions only. No non-return probability is estimated.',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1))
    for ext in ('png','pdf','svg'):fig.savefig(output/f'gap_survival.{ext}',dpi=220,facecolor=fig.get_facecolor())
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.6),facecolor='#F7F8FA')
    for ax,horizon in zip(axes,result['horizons_s']):
        curve=[p for p in result['conditional_rates'] if p['horizon_s']==horizon]
        supported=[p for p in curve if p['supported']]
        ax.plot([p['elapsed_s'] for p in supported],[p['estimate'] for p in supported],'-o',color='#0A7E80',label='Gap-weighted estimate')
        ax.fill_between([p['elapsed_s'] for p in supported],[p['cluster_bootstrap_low'] for p in supported],
                        [p['cluster_bootstrap_high'] for p in supported],color='#0A7E80',alpha=.14,label='95% session-bootstrap interval')
        ax.plot([p['elapsed_s'] for p in supported],[p['session_equal_estimate'] for p in supported],'--',color='#142536',label='Equal risk-session weights')
        sparse=[p for p in curve if not p['supported'] and p['estimate'] is not None]
        ax.scatter([p['elapsed_s'] for p in sparse],[p['estimate'] for p in sparse],facecolors='none',edgecolors='#7B8FA2',label='Sparse support')
        ax.set_xscale('symlog',linthresh=1);ax.set_xticks([0,1,5,10,30,60,120]);ax.set_xticklabels(['0','1','5','10','30','60','120'])
        ax.set_ylim(0,1);ax.set_xlabel('Already waited t (seconds)');ax.set_ylabel(f'P(return within {horizon:g}s | gap > t)')
        ax.set_title(f'Fixed horizon H = {horizon:g} seconds',loc='left',weight='bold')
        ax.grid(alpha=.15)
        for side in ('top','right'):ax.spines[side].set_visible(False)
    axes[1].legend(frameon=False,fontsize=8,loc='upper right')
    fig.text(.08,.015,f"Solid curves require ≥{result['support_thresholds']['min_risk_gaps']} gaps and ≥{result['support_thresholds']['min_risk_sessions']} source sessions. Completed returns only; no tool-runtime attribution.",fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('png','pdf','svg'):fig.savefig(output/f'conditional_return.{ext}',dpi=220,facecolor=fig.get_facecolor())
    plt.close(fig)

    # Legible 16:9 slide export: focus on the fixed 10-second window and supported ages.
    horizon=10 if 10 in result['horizons_s'] else result['horizons_s'][-1]
    curve=[p for p in result['conditional_rates'] if p['horizon_s']==horizon and p['supported']]
    fig,ax=plt.subplots(figsize=(12.5,3.5),facecolor='#F7F8FA')
    ax.plot([p['elapsed_s'] for p in curve],[p['estimate'] for p in curve],'-o',lw=2.4,color='#0A7E80',label=f'Observed return within next {horizon:g}s')
    ax.fill_between([p['elapsed_s'] for p in curve],[p['cluster_bootstrap_low'] for p in curve],
                    [p['cluster_bootstrap_high'] for p in curve],color='#0A7E80',alpha=.15,label='95% session-bootstrap interval')
    first=next(p for p in curve if p['elapsed_s']==0)
    ax.axhline(first['estimate'],ls='--',lw=1,color='#7B8FA2',label='t = 0 reference')
    for age in (0,10,30):
        point=next((p for p in curve if p['elapsed_s']==age),None)
        if point:
            ax.annotate(f"{100*point['estimate']:.1f}%\nn={point['risk_gaps']:,}, sessions={point['risk_sessions']}",
                        (age,point['estimate']),xytext=(8,27),textcoords='offset points',fontsize=10,color='#142536')
    ax.set_xlim(-1,max(p['elapsed_s'] for p in curve)+5);ax.set_ylim(0,.9)
    ax.set_xlabel('Already waited t (seconds)');ax.set_ylabel(f'Return within next {horizon:g}s')
    ax.legend(frameon=False,loc='lower left',fontsize=10);ax.grid(axis='y',alpha=.15)
    for side in ('top','right'):ax.spines[side].set_visible(False)
    fig.tight_layout(pad=.5)
    fig.savefig(output/'conditional_return_slide.png',dpi=220,facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--horizons',nargs='+',type=float,default=DEFAULT_HORIZONS)
    parser.add_argument('--ages',nargs='+',type=float,default=DEFAULT_AGES)
    parser.add_argument('--bootstrap-draws',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--min-risk',type=int,default=30)
    parser.add_argument('--min-sessions',type=int,default=10)
    parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args()
    if args.output.exists():parser.error('Output exists; choose a new directory')
    if (len(args.horizons)!=2 or 0 not in args.ages or any(not number(x) or x<=0 for x in args.horizons)
            or any(not number(x) for x in args.ages) or args.bootstrap_draws<1 or args.min_risk<1 or args.min_sessions<1):
        parser.error('Require two positive horizons, nonnegative ages including 0, and positive bootstrap/support counts')
    rows,sessions,audit,exclusions=extract(args.inputs)
    if not rows:parser.error('No eligible completed gaps')
    points=conditional(rows,args.ages,args.horizons,args.min_risk,args.min_sessions)
    bootstrap_intervals(rows,points,args.bootstrap_draws,args.seed)
    heldout,predictions=heldout_check(rows,args.horizons,min_risk=args.min_risk,min_sessions=args.min_sessions)
    category=[]
    for name in sorted({r['category'] for r in rows}):
        selected=[r for r in rows if r['category']==name]
        category.append(dict(category=name,sessions=len({r['session_id'] for r in selected}),**distribution([r['gap_s'] for r in selected])))
    counts=Counter(r['session_id'] for r in rows)
    result=dict(kind='observed_tool_related_gap_profile',source_dataset='harvardMadsys/freeinference_agentic_trace',
        source_license='CC-BY-4.0',format_reference=SOURCE_URL,
        attribution='Nixon et al. (2026), From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads, doi:10.5281/zenodo.23903440',
        sources=[dict(path=str(p),sha256=file_sha256(p)) for p in args.inputs],
        analysis_source_sha256=file_sha256(Path(__file__)),audit=audit,exclusions=exclusions,
        contributing_sessions=len(counts),session_gap_counts=dict(counts),session_metadata=sessions,
        definition='T=(next request start_ms - previous request end_ms)/1000; adjacent contiguous steps, tool-triggered next request in same turn, model/provider unchanged, no subagents. Batches count as one gap.',
        distribution=distribution([r['gap_s'] for r in rows]),single_call_distribution=distribution([r['gap_s'] for r in rows if r['tool_count']==1]),
        sensitivity_excluding_ask_user=distribution([r['gap_s'] for r in rows if r['category']!='Ask User']) if any(r['category']!='Ask User' for r in rows) else None,
        categories=category,horizons_s=args.horizons,elapsed_grid_s=args.ages,
        support_thresholds=dict(min_risk_gaps=args.min_risk,min_risk_sessions=args.min_sessions),
        bootstrap=dict(unit='source session',draws=args.bootstrap_draws,seed=args.seed,interval='percentile 2.5–97.5%; exploratory'),
        conditional_rates=points,heldout_check=heldout,
        limitations=[f"{len(args.inputs)} local input file(s), {len(counts)} contributing source sessions; not the entire released dataset.",
          'Only observed eligible completed returns are included. Terminal calls without follow-up are counted separately, not treated as zero gaps or non-return labels.',
          'Tool latency_ms is a request-gap field, not independent execution-time profiling; batched calls do not yield independent timing samples.',
          'Request gaps can include orchestration, communication and other overhead; no tool-runtime attribution is made.',
          'Session-bootstrap intervals do not account for repeated-user dependence or source selection bias.',
          'Conditional frequency changes do not alone establish forecasting accuracy or cache-policy benefit.',
          'Risk-set composition changes with elapsed time; aggregate curves can reflect session/tool mixtures, not a causal within-tool aging effect.',
          'Held-out checks are retrospective and session-held-out, not user-held-out, chronological or deployment evaluation.',
          'Small category and long-tail risk sets limit reliable tool-specific conclusions.'])
    result['limitations'].append('Waiting gaps are a mixed-source-model/harness trace analysis; the A6000 Qwen recovery-cost microbench is separate. No joint probability/cost model or policy benefit is estimated.')
    args.output.mkdir(parents=True)
    csv_write(args.output/'gaps.csv',rows);csv_write(args.output/'conditional_rates.csv',points)
    csv_write(args.output/'heldout_predictions.csv',predictions);csv_write(args.output/'category_summary.csv',category)
    (args.output/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    shutil.copyfile(__file__,args.output/'analysis_source.py')
    lines=['# Tool-related waiting-gap profiling','', '## Purpose','',
      'Measure observed waiting-time distributions and conditional remaining-return frequencies. Test an exploratory elapsed-only forecaster on held-out source sessions. These are statistical inputs/diagnostics, not a StateValue policy evaluation.','',
      '## Definition and source','',result['definition'],'',
      f"Analyzed {audit['source_records']} local records / {audit['source_requests']} requests; {len(rows)} eligible gaps from {len(counts)} source sessions. No replay time scaling is applied.",'',
      f"Excluded adjacent transitions: `{json.dumps(exclusions)}`. Batched gaps: {audit.get('batch_gaps',0)}; single-call gaps: {audit.get('single_call_gaps',0)}. Terminal tool calls without a next request: {audit.get('terminal_tool_without_next_request',0)} sessions; no return/no censoring duration is imputed.",'',
      f"[Official trace-format reference]({SOURCE_URL}) identifies tool latency as the gap to the next LLM request. In this local input, {audit.get('gaps_with_all_tool_latencies_equal_to_gap',0)} / {len(rows)} eligible gaps match all attached tool latency fields, so those fields are not independent tool-runtime evidence.",'',
      '## Distribution','', '| Metric | Seconds |','|---|---:|']
    for name in ('min_s','median_s','mean_s','p75_s','p90_s','p95_s','p99_s','max_s'):
        lines.append(f"| {name} | {result['distribution'][name]:.3f} |")
    sensitivity=result['sensitivity_excluding_ask_user']
    if sensitivity:
        lines += ['',f"Sensitivity excluding the explicit Ask User category (descriptive only; main analysis unchanged): n={sensitivity['n']}, median={sensitivity['median_s']:.3f} s, P95={sensitivity['p95_s']:.3f} s."]
    lines += ['', '## Conditional rates','',
      'Estimator: count(t < T ≤ t + H) / count(T > t), conditional on observed eligible returns. Fixed windows H=1 and 10 seconds; no horizon optimization. Intervals resample whole source sessions, retaining within-session dependence. Solid curves require the configured gap and source-session support; unsupported estimates remain in the CSV.','',
      '| H (s) | Already waited (s) | Risk gaps | Risk sessions | Return frequency | Session-bootstrap interval |','|---:|---:|---:|---:|---:|---:|']
    for p in points:
        estimate='N/A' if p['estimate'] is None else f"{p['estimate']:.3f}"
        interval='N/A' if p['cluster_bootstrap_low'] is None else f"{p['cluster_bootstrap_low']:.3f}–{p['cluster_bootstrap_high']:.3f}"
        lines.append(f"| {p['horizon_s']:g} | {p['elapsed_s']:g} | {p['risk_gaps']} | {p['risk_sessions']} | {estimate} | {interval} |")
    lines += ['', '## Exploratory leave-one-session-out check','',
      'For each source session, fit on every other session and predict only the held-out session. At fixed landmarks t=0,1,5,10,30 seconds, score whether the next request arrives within H among gaps still at risk. No held-out durations, latency fields, outcomes or identifiers are training features. Unsupported training landmarks are skipped for every compared model.','',
      'Compare (1) training start-window empirical frequency reused at every age, (2) an exponential distribution fitted using the training mean, and (3) the training conditional frequency at each elapsed landmark. Empirical frequencies use Beta(1,1) smoothing. The mean-exponential baseline is a forecasting assumption, not an implementation of the mean-duration cache policy.','',
      'Brier score is squared probability error (lower is better). Training empirical rates are gap-weighted; macro Brier weights tested source sessions equally. Both macro and pooled scores are preserved because long sessions contribute unevenly. Repeated landmarks from one gap and overlapping training folds are not independent samples; no significance test is claimed.','',
      '| H (s) | Held-out sessions | Scored landmark examples | Constant frequency | Mean-exponential | Elapsed conditional |','|---:|---:|---:|---:|---:|---:|']
    for p in heldout['results']:
        vals=[p['metrics'][name]['macro_session_brier'] for name in ('constant_frequency','mean_exponential','elapsed_conditional')]
        lines.append(f"| {p['horizon_s']:g} | {p['heldout_sessions']} | {p['evaluation_examples']} | "+' | '.join(f'{v:.4f}' if v is not None else 'N/A' for v in vals)+' |')
    lines += ['', '## Limits and attribution','']+['- '+s for s in result['limitations']]
    lines += ['',result['attribution']+'. Dataset license: CC-BY-4.0.',
              '[Dataset](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace). Source hashes, audit counts, risk-set sizes, bootstrap configuration and all held-out predictions are preserved.','']
    (args.output/'README.md').write_text('\n'.join(lines))
    if not args.no_plots:figures(result,rows,args.output)
    print(json.dumps(dict(gaps=len(rows),sessions=len(counts),distribution=result['distribution'],heldout=heldout['results']),indent=2))


if __name__=='__main__':main()
