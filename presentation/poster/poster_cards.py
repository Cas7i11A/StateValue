"""Build the poster template from card snippets.

    python build.py measure   -> preview/measure.html: every card alone in one 770 px column
    python build.py poster    -> poster/template.html: cards flowed into four columns (COLUMNS)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = HERE.parent
# Repository root: the parent of presentation/ for the repo copy, else the known checkout.
REPO = next(r for r in (HERE.parents[1], Path.home() / "statevalue/StateValue") if (r / "experiments").is_dir())
TTL_RUNS = json.loads((REPO / "experiments/live_policy_adaptive_ttl/summary.json").read_text())
KR_OFF = " and ".join(f"+{TTL_RUNS[k]['policies']['statevalue_oracle_no_end']['saved_percent']:.1f}% on {d}" for k, d in
                      (("sep04_tier_off", "Sep 4"), ("sep05_tier_off", "Sep 5")))
KR_OFF = "tier off, known returns save " + KR_OFF
ON_SPREAD = f"{max(abs(d['saved_ms']) for d in TTL_RUNS['sep05_tier_on']['policies'].values()):.0f}"

TEAL, ORANGE, INK, BODY = "#0B7A7A", "#B5581A", "#14213D", "#3F4A5C"
NOTE = 'style="margin: 0; font-size: 29px; line-height: 1.35; color: #3F4A5C"'
P = 'style="margin: 0"'
R = 'style="text-align: right"'
TH = 'scope="row" style="font-weight: 600"'
TBD = '<span class="tbd">TBD</span>'


def card(title, body, tone="plain"):
    title, _, sub = title.partition("|")
    border = {"plain": "2px solid #E1E5E0", "key": f"3px solid {TEAL}", "tint": "none"}[tone]
    bg = "#E2EFEE" if tone == "tint" else "#FFFFFF"
    badge = (f'<div style="flex: 0 0 56px; height: 56px; border-radius: 28px; background: {TEAL}; color: #FFFFFF; '
             f'font-size: 28px; font-weight: 700; display: flex; align-items: center; justify-content: center">{{NUM}}</div>')
    return (f'<section style="background: {bg}; border: {border}; border-radius: 16px; padding: 30px 32px; '
            f'display: flex; flex-direction: column; gap: 16px">\n'
            f'<div style="display: flex; align-items: center; gap: 18px">{badge}<div>'
            f'<h2 style="margin: 0; font-size: 44px; line-height: 1.1; font-weight: 700">{title}</h2>'
            + (f'<p style="margin: 2px 0 0; font-size: 31px; line-height: 1.2; font-weight: 500; color: {BODY}">{sub}</p>' if sub else '')
            + '</div></div>\n'
            f'{body}\n</section>')


def table(head, rows, size=31, widths=None, right_from=1):
    widths = widths or [None] * len(head)
    ths = "".join(
        f'<th scope="col" style="{"width: " + w + ";" if w else ""}{" text-align: right" if i >= right_from else ""}">{h}</th>'
        for i, (h, w) in enumerate(zip(head, widths)))
    body = ""
    for row in rows:
        first, *rest = row
        tds = "".join(f'<td{" " + R if i + 1 >= right_from else ""}>{c}</td>' for i, c in enumerate(rest))
        body += f"<tr><th {first[1] if isinstance(first, tuple) else TH}>{first[0] if isinstance(first, tuple) else first}</th>{tds}</tr>\n"
    return (f'<table class="t" style="font-size: {size}px; line-height: 1.3">\n<thead><tr>{ths}</tr></thead>\n'
            f'<tbody>\n{body}</tbody>\n</table>')


def img(src, w, h, alt):
    return f'<img src="{src}" alt="{alt}" style="width: {w}px; height: {h}px; display: block">'


CARDS = {}

CARDS["motivation"] = card("Motivation", f"""<div style="display: flex; flex-direction: column; gap: 12px; padding: 6px 0; font-size: 28px; line-height: 1.2; font-weight: 600">
<div style="display: flex; height: 70px; border-radius: 10px; overflow: hidden">
<div style="flex: 0 0 150px; background: {INK}; color: #FFFFFF; display: flex; align-items: center; justify-content: center">LLM call</div>
<div style="flex: 1 1 0; background: #E2EFEE; color: {TEAL}; display: flex; align-items: center; justify-content: center; text-align: center">tool call: KV prefix idle</div>
<div style="flex: 0 0 150px; background: {INK}; color: #FFFFFF; display: flex; align-items: center; justify-content: center">LLM call</div>
</div>
<div style="display: flex; justify-content: center; gap: 10px; font-size: 27px">
<div style="border: 2px solid {INK}; border-radius: 22px; padding: 4px 12px">keep on GPU</div>
<div style="border: 2px solid {TEAL}; color: {TEAL}; border-radius: 22px; padding: 4px 12px">offload to CPU</div>
<div style="border: 2px solid {ORANGE}; color: {ORANGE}; border-radius: 22px; padding: 4px 12px">drop, recompute</div>
</div>
</div>
<p {P}>Agent sessions alternate LLM calls with tool calls (search, code, builds, user questions). While a tool runs, the session's KV prefix sits idle as other sessions compete for the same GPU KV budget. vLLM evicts idle blocks in LRU order and LMCache can keep a CPU copy, but neither knows when the agent will return or what a miss will cost.</p>
<p {P}><strong>Question.</strong> Which idle prefixes should keep GPU memory, live only on CPU, or be recomputed? How much of the benefit comes from return-time prediction, and how much from the storage tier?</p>
<p {P}><strong>Claim, stated so it can fail.</strong> With known return times, ranking idle prefixes by recovery value per byte beats LRU at the same budget, by an amount set by the cost gap. It fails if it cannot, or if the gain does not grow with the gap.</p>""")

CARDS["gaps"] = card("Challenge 1|Return times are uncertain", f"""{img("FIG_GAPS", 700, 420, "Share of tool gaps that end within the next 10 s against time already waited: about 55% from 0 to 2 s, 42% at 5 s, 48% at 10 s, 33% at 30 s, about 15% at 60 and 120 s with wide intervals.")}
<p {P}>1,224 tool gaps from 25 FreeInference sessions: median 8.1 s, P95 75 s, maximum 97 min. The chance of returning within 10 s falls from 56% to 33% after 30 s of waiting (band: 95% session bootstrap).</p>
{table(["Tool category", "Gaps", "P50 s", "P90 s"], [["Search", "42", "2.4", "9.1"], ["Interpreter", "86", "7.9", "50.3"], ["Wait/poll", "98", "22.4", "69.0"]], widths=["40%", "20%", "20%", "20%"])}""")

CARDS["costs"] = card("Challenge 2|Three ways back, three costs", f"""{table(["Path", "KV lives", "Pays with"], [[("Keep", TH), "GPU", "GPU memory"], [("Offload", f'scope="row" style="font-weight: 600; color: {TEAL}"'), "CPU only", "PCIe, CPU memory"], [("Recompute", f'scope="row" style="font-weight: 600; color: {ORANGE}"'), "nowhere", "prefill on return"]], widths=["28%", "24%", "48%"], right_from=9)}
{img("FIG_COSTS", 700, 440, "Return TTFT against idle prefix length for recompute (27 to 164 ms), restore from CPU (20 to 37 ms) and keep on GPU (16 to 23 ms). At 4,096 tokens recompute is 126 ms slower than a restore, and a restore is 14 ms slower than keeping.")}
<p {P}>Restoring beats recomputing at every length, by 6 ms at 512 tokens and 126 ms at 4,096; keeping on GPU saves only 4–14 ms more. Entering the restore path costs 12–22 ms even for 16–256 tokens, so a prefix is worth keeping whole.</p>
<p {NOTE}>Median of 10 runs per point; each return adds a 16-token suffix and generates 32 tokens.</p>""")

CARDS["score"] = card("Design|The StateValue score", f"""<div style="background: #F2F7F6; border-radius: 14px; padding: 24px; display: flex; align-items: center; justify-content: center; gap: 22px; font-family: 'IBM Plex Serif', Georgia, serif; font-style: italic; font-weight: 500; font-size: 54px; line-height: 1.1">
<span>S<sub style="font-size: 30px">i</sub>(t) =</span>
<span style="display: inline-flex; flex-direction: column; align-items: stretch; text-align: center">
<span style="padding: 0 12px 8px; border-bottom: 4px solid {INK}">p<sub style="font-size: 30px">i</sub>(t) · ΔC<sub style="font-size: 30px">i</sub></span>
<span style="padding: 8px 12px 0">M<sub style="font-size: 30px">i</sub></span>
</span>
</div>
<p {P}><strong style="color: {TEAL}">p</strong>: chance the session returns within H = 10 s, given its tool category and time already waited; fitted on Aug 30.</p>
<p {P}><strong style="color: {TEAL}">ΔC</strong>: profiled cost of the fallback (CPU restore if a confirmed copy exists, else recompute) minus GPU reuse.</p>
<p {P}><strong style="color: {TEAL}">M</strong>: KV bytes the prefix holds.</p>
<p style="margin: 0; color: {BODY}">Under pressure, vLLM evicts the idle blocks with the lowest score first; with LMCache write-through, StateValue only reorders GPU eviction. Scoring adds about 0.5 ms per request. Without size normalization, misses rise from 108 to 162 of 192 (synthetic workload).</p>""")

CARDS["setup"] = card("Experimental Setup", f"""<p {P}><strong>Serving.</strong> vLLM 0.30 with a 4 GiB LMCache 0.5 CPU tier or none; Qwen2.5-1.5B-Instruct FP16, pinned; one RTX A6000; 256 MiB GPU KV (512 MiB in one check).</p>
<p {P}><strong>Two gap distributions.</strong> Real: FreeInference agent traces (Nixon et al., Zenodo 2026); return model fitted on Aug 30, each later day (Sep 1–5) a held-out test day. Synthetic: lognormal search (median 2 s) and wait/poll (20 s) gaps, σ = 1. Prefixes of 512–4,096 tokens.</p>
<p {P}><strong>Replay.</strong> One replay runs 48 unseen sessions of a test day (two returns each) under every policy, in both orders: the same 192 returns for each. Tool gaps advance a logical clock; TTFT is real GPU time.</p>
<p {P}><strong>Metrics.</strong> A return is a session's next request after a tool call; it misses if its prefix is not fully on GPU. Measured: return TTFT (time to first token), completion time (32nd token), misses, mean GPU KV, restored or recomputed tokens. Requests run one at a time, so goodput is not measured.</p>""")

CARDS["baselines"] = card("Baselines", table(
    ["Policy", "Evicts first"],
    [["LRU", "least recently used (vLLM)"], ["Fixed TTL", "prefixes idle over 10 s"],
     ["Adaptive TTL", "prefixes idle past their tool's 84th-percentile gap: 3.7 s (Read) to 61 s (Wait/poll)"],
     ["Mean-duration", "lowest saving ÷ the tool's mean wait (cost-aware)"],
     [("StateValue", f'scope="row" style="font-weight: 600; color: {ORANGE}"'), "lowest p · ΔC ÷ M"],
     [("Known returns", f'scope="row" style="font-weight: 600; color: {TEAL}"'), "StateValue given the true return label: a ceiling for p"]],
    widths=["36%", "64%"], right_from=9))

def ttl_card():
    days = [("sep04_tier_off", "Sep 4"), ("sep05_tier_off", "Sep 5")]
    runs = [TTL_RUNS[k] for k, _ in days]
    minus = lambda text: text.replace("-", "−")
    def cell(d):
        text = minus(f"{d['saved_percent']:+.1f}%")
        return text
    arms = [("fixed_ttl", "Fixed TTL", TH), ("adaptive_ttl", "Adaptive TTL", TH), ("mean_duration", "Mean-duration", TH),
            ("statevalue", "StateValue", f'scope="row" style="font-weight: 600; color: {ORANGE}"'),
            ("statevalue_oracle_no_end", "Known returns", f'scope="row" style="font-weight: 600; color: {TEAL}"')]
    rows = [["LRU", *[f"{r['lru_ms']:.0f} ms" for r in runs], " / ".join(str(r["lru_misses"]) for r in runs)]]
    rows += [[(name, attr), *[cell(r["policies"][arm]) for r in runs], " / ".join(str(r["policies"][arm]["misses"]) for r in runs)]
             for arm, name, attr in arms]
    every = [r for r in TTL_RUNS.values()]
    ttl = [r["policies"][a] for r in every for a in ("fixed_ttl", "adaptive_ttl")]
    assert all(d["miss_to_hit"] == 0 for d in ttl), "a TTL arm avoided an LRU miss"
    held = [100 * (1 - r["policies"][a]["gpu_kv_mean_mib"] / r["lru"]["gpu_kv_mean_mib"]) for r in every for a in ("fixed_ttl", "adaptive_ttl")]
    fixed4, adapt4 = (TTL_RUNS["sep04_tier_off"]["policies"][a]["misses"] for a in ("fixed_ttl", "adaptive_ttl"))
    return card("Evaluation|All baselines, CPU tier off", f"""<p {P}>Six policies replay the same sessions; each column is one test day. Without the CPU tier every miss is a recompute, and identical work repeats within 2.5 ms.</p>
{table(["Saved vs. LRU", "Sep 4", "Sep 5", "Misses"], rows, widths=["40%", "18%", "18%", "24%"])}
<p {P}><strong>A timeout only evicts earlier.</strong> Neither TTL turned a single LRU miss into a hit, in any of four replays. Per-tool timeouts lose fewer returns than a fixed 10 s ({adapt4} vs. {fixed4} misses on Sep 4) but still trail LRU, for {min(held):.0f}–{max(held):.0f}% less GPU KV held.</p>""")


CARDS["heldout"] = ttl_card()

CARDS["replays"] = card("Evaluation|Every replay vs. LRU", f"""{img("FIG_POLICIES", 700, 600, "Mean return TTFT relative to LRU in the same replay, CPU tier on. Fixed TTL: 5 comparisons, median +2.1%. Adaptive TTL: 2, median +13.5% (+1.7% and +25%). Mean-duration: 6, median +1.4%. StateValue: 21, median +1.7%, from −8.4% to +10.7%. Known returns: 9, median −2.7%, from −12.4% to +0.5%.")}
<p {P}>43 paired comparisons: every 256 MiB replay that includes LRU and the CPU tier. Fitted StateValue sits at a median +1.7% and changes sign between replays; known return times are faster in 7 of 9, by a median 2.7%. The TTL outliers (+22%, +25%) are one replay of Sep 4 in which identical work varied by up to 46 ms between repeated measurements.</p>""")

CARDS["information"] = card("Analysis|Isolating return times", f"""<p {P}>Swap p for the true return label and flip a share ε of labels; nothing else changes. Known returns avoid 14 of LRU's 120 misses; the fitted p (AUC 0.72) avoids none.</p>
{img("FIG_INFORMATION", 700, 420, "Misses avoided versus LRU against return-prediction AUC: 4 at AUC 0.66, 14 at 0.77, 12 at 0.91, 14 at 1.00; the fitted p at AUC 0.72 has 2 more misses than LRU.")}
<p {NOTE}>Sep 5 test day, CPU tier on; AUC over 1,427 eviction decisions.</p>
<p {P}>With a CPU copy each prevented miss saves only 7–10 ms, so even perfect information is worth little.</p>""")

CARDS["tier"] = card("Analysis|Isolating the storage tier", f"""<p {P}>Turning the CPU tier off makes every miss a recompute; nothing else changes.</p>
{img("FIG_TIER", 700, 480, "Return TTFT saved versus LRU with 95% intervals, two replays pooled, CPU tier on versus off. Known returns: +0.3 ms on, +6.9 ms off. 20% labels flipped: +1.3 on, −2.0 off. 30% flipped: +0.2 on, −2.8 off. Fitted StateValue: −0.1 on, +0.6 off.")}
{table([ "Sep 5, two replays", f'<span style="color: {TEAL}">Tier on</span>', f'<span style="color: {ORANGE}">Tier off</span>'],
       [["LRU miss penalty", "10–12 ms", "62–73 ms"], ["Saved per miss turned hit", "7–10 ms", "51–61 ms"],
        ["Known returns vs. LRU", "+0.3 ms", "<strong>+6.9 ms</strong>"]], widths=["52%", "24%", "24%"])}
<p {P}><strong>Without the tier, known return times save 8.5% of LRU's mean (95% CI 4.0–9.8 ms)</strong>: 6.8 and 7.1 ms in two replays on different nodes, positive in all six cohorts. With 20–30% of labels flipped it falls 1.5–3.3 ms behind LRU.</p>
<p {P}><strong>Replicated with every baseline:</strong> {KR_OFF}. Tier on, every policy is within {ON_SPREAD} ms of LRU on Sep 5, while on Sep 4 identical work varied by up to 46 ms between repeated measurements.</p>""", tone="key")

CARDS["why"] = card("Design|What bounds the gain", f"""<p {P}>A policy changes the cache path of only 24–42 of 192 returns, so its saving is bounded by the gap on those few returns.</p>
<div style="background: #F2F7F6; border-radius: 14px; padding: 20px 24px; display: flex; flex-direction: column; gap: 8px">
<div style="font-size: 30px; font-weight: 600">saving ≈ misses avoided ÷ returns × gap</div>
<div style="font-size: 28px; line-height: 1.35; color: {BODY}">E.g. Sep 5 test day, CPU tier on: 14 ÷ 192 × 10–16 ms ≈ 0.7–1.2 ms; measured +0.5 to +0.8 ms.</div>
</div>
<p {P}>With a CPU copy, even removing every LRU miss would cut its mean by only 13–19%.</p>""")

CARDS["takeaways"] = card("Conclusion|What this means for serving", f"""<p {P}><strong>Copy to CPU first, predict second.</strong> A CPU copy turns a 164 ms recompute into a 37 ms restore at 4,096 tokens, leaving GPU retention worth a few ms.</p>
<p {P}><strong>Predict returns where misses are expensive.</strong> Known return times gain a median 2.7% with a CPU copy and 8.5% without one.</p>
<p {P}><strong>A timeout is not a value.</strong> Fixed or per-tool, a TTL only evicts earlier than LRU: it frees 3–6% of GPU KV but never avoided a single miss.</p>
<p {P}><strong>Rank per byte, keep prefixes whole.</strong> Without size normalization, misses rise by half, and even a 16-token restore costs 12–22 ms.</p>""")

CARDS["limits"] = card("Limitations|Where the principle stops applying", f"""<p {P}><strong>Ample memory.</strong> At 512 MiB GPU KV, LRU and StateValue miss on the same 70 of 192 returns.</p>
<p {P}><strong>Short prefixes.</strong> At 512 tokens a recompute costs only 6 ms more than a restore, so dropping them is nearly free.</p>
<p {P}><strong>Weak prediction.</strong> With a CPU tier, below AUC ≈ 0.77 exact costs do not beat recency. Without one, 20–30% flipped labels fall behind LRU in both replays.</p>
<p {P}><strong>Serial replay.</strong> One request at a time on one GPU: concurrent serving, goodput and CPU capacity pressure are untested.</p>
<p {P}><strong>Partial prefixes.</strong> Without a CPU tier, about half the known-return saving comes from returns that miss either way but recompute fewer tokens; a per-path view misses it.</p>""", tone="tint")

ORDER = ["motivation", "gaps", "costs", "score", "why", "setup", "baselines", "heldout", "replays",
         "information", "tier", "takeaways", "limits"]
assert set(ORDER) == set(CARDS)


def numbered(key):
    return CARDS[key].replace("{NUM}", str(ORDER.index(key) + 1), 1)

HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Value-Based KV Retention Across Agent Tool Gaps</title>
<script src="./support.js"></script>
</head>
<body>
<x-dc>
<helmet>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin="anonymous">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&amp;family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&amp;family=IBM+Plex+Serif:ital,wght@1,500&amp;display=swap" rel="stylesheet">
<style>
body{margin:0;background:#F7F7F4}
a{color:#0B7A7A}a:hover{color:#095F5F}
.t{border-collapse:separate;border-spacing:0;overflow:clip;width:100%}
.t th,.t td{padding:7px 8px;border-bottom:2px solid #E1E5E0;text-align:left;vertical-align:top}
.t thead th{border-bottom:3px solid #14213D;font-weight:600;color:#14213D}
.t tbody tr:last-child td,.t tbody tr:last-child th{border-bottom:none}
.tbd{background:#FCE8D9;color:#8A3B0E;font-weight:600;padding:0 8px;border-radius:6px}
</style>
</helmet>
"""
TAIL = """</x-dc>
<script type="text/x-dc" data-dc-script data-props='{"$preview":{"width":3456,"height":4608}}'>
class Component extends DCLogic {
renderVals() {
return {};
}
}
</script>
</body>
</html>
"""
FONT = "font-size: 35px; line-height: 1.4"

TOP = """<header style="display: flex; justify-content: space-between; align-items: flex-end; gap: 80px">
<div style="display: flex; flex-direction: column; gap: 14px">
<div style="font-family: 'IBM Plex Mono', monospace; font-size: 30px; font-weight: 600; letter-spacing: 0.08em; color: #0B7A7A">STATEVALUE · KV-CACHE MANAGEMENT FOR LLM AGENTS</div>
<h1 style="margin: 0; font-size: 84px; line-height: 1.1; font-weight: 500; font-family: 'IBM Plex Serif', Georgia, serif; width: 2659px">StateValue: Value-Based KV Retention Across Agent Tool Gaps</h1>
<p style="margin: 0; font-size: 42px; line-height: 1.3; color: #3F4A5C">While an agent waits for a tool, when is its idle KV state worth keeping on GPU, offloading to CPU, or recomputing later?</p>
</div>
<p style="margin: 0; flex: 0 0 auto; font-size: 32px; line-height: 1.5; color: #3F4A5C; text-align: right">Baichuan Xiang<br><a href="https://wan-research-group.github.io/coms6998-f26/index.html" style="color: inherit; text-decoration-line: none">COMS 6998 AI-Native Computing</a><br>bx2244@columbia.edu</p>
</header>

<section style="background: #E2EFEE; border-radius: 20px; padding: 36px 64px; display: flex; align-items: flex-start; gap: 56px">
<div style="flex: 0 0 auto; font-family: 'IBM Plex Mono', monospace; font-size: 30px; font-weight: 600; letter-spacing: 0.08em; color: #0B7A7A; padding-top: 12px">THE PRINCIPLE</div>
<p style="margin: 0; font-size: 46px; line-height: 1.28; font-weight: 600">A retention decision is worth at most the cost gap between the paths it chooses between, weighted by the chance the agent returns. With a CPU copy a miss costs only 10 ms, so GPU policies stay near LRU: even known return times gain a median 2.7%. Turn the CPU tier off and a miss costs 62–73 ms: the same known return times save 8.5%.</p>
</section>
"""

FOOT = """<footer style="border-top: 3px solid #14213D; padding-top: 20px; font-size: 28px; line-height: 1.4; color: #3F4A5C">Reproducibility: each replay stores hashes of its traces, return table, cost profile, frozen cohorts and serving code; READMEs give exact commands and presentation/poster/make_figures.py redraws every figure ([REPO URL]). One RTX A6000, 11–26 min per replay; no API calls. Traces: W. Nixon et al., From Requests to Sessions, Zenodo 2026, doi:10.5281/zenodo.23903440. Related: Continuum (arXiv:2511.02230); vLLM; LMCache.</footer>
"""

# Contiguous runs of ORDER, one per column, read top to bottom, left to right.
COLUMNS = [["motivation", "gaps", "costs"], ["score", "why", "setup", "baselines"],
           ["heldout", "replays", "information"], ["tier", "takeaways", "limits"]]


def measure():
    cards = "\n".join(f'<div data-card="{k}">{numbered(k)}</div>' for k in ORDER)
    page = (HEAD + f'<div style="width: 770px; padding: 40px 0; background: #F7F7F4; color: #14213D; '
            f"font-family: 'IBM Plex Sans', system-ui, sans-serif; display: flex; flex-direction: column; gap: 40px; {FONT}\">\n"
            + cards + "\n</div>\n" + TAIL)
    (S / "preview/measure_src.html").write_text(page)


def poster():
    assert [k for col in COLUMNS for k in col] == ORDER, "columns must keep reading order"
    cols = ""
    for col in COLUMNS:
        inner = "\n".join(numbered(k) for k in col)
        # The last card in each column takes up the slack so all columns end together.
        inner = inner[::-1].replace('<section style="'[::-1], '<section style="flex: 1 1 auto; '[::-1], 1)[::-1]
        cols += f'<div style="display: flex; flex-direction: column; gap: 44px; min-width: 0">\n{inner}\n</div>\n'
    page = (HEAD + '<div style="width: 3456px; height: 4608px; box-sizing: border-box; padding: 80px 104px; background: #F7F7F4; '
            "color: #14213D; font-family: 'IBM Plex Sans', system-ui, sans-serif; display: flex; flex-direction: column; gap: 44px; overflow: hidden\">\n\n"
            + TOP + f'\n<div style="flex: 1 1 auto; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); column-gap: 56px; align-items: stretch; {FONT}">\n'
            + cols + "</div>\n" + "</div>\n" + TAIL)
    (HERE / "template.html").write_text(page)


if __name__ == "__main__":
    {"measure": measure, "poster": poster}[sys.argv[1]]()
