"""Build matching editable PPTX and vector PDF from verified local experiment data."""
import json
from pathlib import Path
import re

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from architecture_diagram import draw_architecture
from build_architecture import add_link

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
W, H = 960, 540
BG, PANEL, LINE = '#F7F8FA', '#FFFFFF', '#D9E3E8'
WHITE, MUTED, TEAL, BLUE, AMBER = '#142536', '#142536', '#0A7E80', '#0A7E80', '#0A7E80'
pdfmetrics.registerFont(TTFont('Body', '/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('Bold', '/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf'))

data = json.loads((ROOT / 'experiments/three_action_demo.json').read_text())
assert data['passed'] and len(data['trials']) == 6
pressure = {}
for name in ('probe-no-cpu-01', 'probe-cpu-01', 'probe-large-01'):
    pressure[name] = json.loads((ROOT / 'runs/current-cu129' / name / 'summary.json').read_text())
    assert pressure[name]['acceptance']['passed']
profile_file = ROOT / 'experiments/recovery_cost_profile/results.json'
profile = json.loads(profile_file.read_text()) if profile_file.exists() else None
wait_file = ROOT / 'experiments/wait_gap_profile/results.json'
waiting = json.loads(wait_file.read_text()) if wait_file.exists() else None

notes = [
"""Consider a coding agent that calls a compiler or runs a test suite. While it waits, its KV cache is idle but may be useful for the next turn.

There are three options. Retaining the state on the GPU enables fast reuse but competes for cache capacity. Keeping a CPU copy allows GPU blocks to be reused, at the cost of transfer and restoration. Discarding the state requires recomputation later.

The challenge is uncertainty. We do not know exactly when the tool will finish. A policy should consider this uncertainty together with recovery cost, state size, and memory pressure.""",
"""Our proposed approach assigns a value to each idle state. Given that the agent has already waited for some time, we estimate its probability of returning within a future window. We multiply this probability by the recovery time that retention could save, then divide by cache size.

Under pressure, low-value states become release candidates. The savings depend on whether the alternative is CPU restoration or recomputation.

This is a proposed ranking rule, not an implemented three-action optimizer. We still need to define the horizon, estimate costs, and handle shared blocks safely.""",
"""We plan to compare four policies. Native LRU is our working baseline; fixed TTL, a mean-duration cost-aware policy, and StateValue remain planned.

The baseline uses vLLM's native block-level GPU prefix cache, with an explicit KV budget. An optional four-gigabyte CPU LRU cache is provided by LMCache. Disabling the CPU tier preserves GPU prefix caching.

We fix the model revision, input tokens, seed, and output length. The runner starts fresh services, collects metrics and logs, checks the run, and stops its own services. These controls make the baseline reproducible.""",
"""We now have three implemented components. First, a working GPU and CPU cache baseline on the current RTX A6000. Second, a runner that preserves inputs, metrics, logs, and source snapshots. Third, an explicit controller that can leave GPU caching intact, invalidate only the GPU cache, or invalidate both tiers.

The controller checks that requests, sessions, and CPU locks are idle before destructive operations. All three recovery paths passed engineering checks twice, and the full test suite has 36 passing tests. This establishes implementation readiness, not policy effectiveness.

The current controller operates globally in an isolated single-prefix experiment. Selective eviction, protection under pressure, and automatic policy decisions are still missing.""",
"""The research question is whether waiting-time information leads to better cache decisions than recency or a fixed threshold.

Our first hypothesis is that elapsed waiting time helps when the remaining return probability changes with time. We will test different waiting-time distributions with the same mean, so a mean-duration policy receives the same average information.

Our second hypothesis is that recovery cost per byte matters when context sizes and memory pressure differ.

We will compare all four policies with the same frozen inputs, model settings, and GPU and CPU budgets. We must measure both returning-agent latency and the latency of competing requests, together with recomputation and restoration. These are planned evaluations, not results we have established.""",
"""Our current baseline experiment asks whether CPU caching avoids recomputation after GPU capacity pressure.

We run A, B, C, D, then A again with a short suffix. The first four inputs have distinct 4,096-token prefixes. The 256-megabyte GPU pool holds 9,360 tokens, so the intervening requests exceed its capacity.

Without CPU caching, the run computes 20,496 prefill tokens. With CPU caching, it restores 4,096 tokens and computes 16,400. The large GPU control also avoids that recomputation, through a GPU hit.

This supports a specific conclusion: CPU storage preserves a recovery path under pressure. These functional runs do not establish consistent latency gains, exact LRU order, or StateValue superiority.""",
"""The next engineering step is selective control: associating idle states with blocks and protecting shared or active blocks. We can then connect fixed TTL, followed by the mean-duration and StateValue policies.

Evaluation will use controlled synthetic workloads and the frozen FreeInference-derived replay: 24 sessions and 106 requests. It preserves prefix relationships and tool gaps, but uses synthetic tokens. That trace has not yet been rerun on this machine.

Our final question is when return-time information improves decisions under matched cache budgets. At midterm, we have validated the baseline and execution paths needed to pursue that question."""
]
titles = [
    'Tool waits create a cache-placement decision',
    'StateValue ranks expected recovery savings',
    'Native LRU is our reproducible baseline',
    'What we have built',
    'Research hypotheses and evaluation design',
    'CPU caching avoids recomputation under pressure',
    'Next: selective control, then policy evaluation',
]
durations = [35, 40, 30, 45, 45, 65, 40]
DISPLAY_ORDER = [0, 1, 4, 2, 3, 5, 6]
sections = ['PROBLEM', 'PROPOSED APPROACH', 'BASELINE', 'IMPLEMENTED', 'PLANNED EVALUATION', 'BASELINE EXPERIMENT / CAPACITY', 'PLAN']
if profile:
    assert profile['passed'] and profile['measured_samples'] == 120
    def median_for(length, action):
        return next(r['ttft']['median_ms'] for r in profile['statistics'] if r['prefix_tokens'] == length and r['action'] == action)
    saving_4096 = next(r['cpu_restore_saved_ms']['median'] for r in profile['paired_effects'] if r['prefix_tokens'] == 4096)
    saving_512 = next(r['cpu_restore_saved_ms']['median'] for r in profile['paired_effects'] if r['prefix_tokens'] == 512)
    gpu_saving_4096 = next(r['gpu_over_cpu_saved_ms']['median'] for r in profile['paired_effects'] if r['prefix_tokens'] == 4096)
    titles[5] = 'Profiling: recovery cost across prefix lengths'
    sections[5] = 'PRELIMINARY RESULTS / PROFILING'
    notes[3] = notes[3].replace('36 passing tests', f"{profile.get('regression_tests_passed', 36)} passing tests")
    notes[6] = notes[6].replace('the baseline and execution paths needed to pursue that question',
                               'the baseline, execution paths, and first recovery-cost measurements')
    notes[5] = """Here, we measure how long it takes to resume a request through each cache path.

We use the same input and compare GPU reuse, restoration from an existing CPU copy, and full recomputation. We repeat this with different context lengths, keeping the rest of the setup fixed.

The graph shows that recomputation becomes much more expensive as the context grows. Restoring from CPU avoids much of that cost. GPU reuse is faster still, but the extra saving over CPU restoration is much smaller.

That distinction matters for StateValue. If a CPU copy is already available, the benefit of keeping GPU state should be measured against CPU restoration, rather than full recomputation.

So this experiment gives us the recovery-cost input to our score. We still need return probability and memory pressure to decide whether that saving is worth the GPU space."""
if waiting:
    titles[4] = 'Estimating return probability from waiting gaps'
    sections[4] = 'PRELIMINARY RESULTS / WAITING'
    wait_cv = next(r for r in waiting['heldout_check']['results'] if r['horizon_s'] == 10)
    constant_brier = wait_cv['metrics']['constant_frequency']['macro_session_brier']
    elapsed_brier = wait_cv['metrics']['elapsed_conditional']['macro_session_brier']
    wait_initial = next(r for r in waiting['conditional_rates'] if r['horizon_s'] == 10 and r['elapsed_s'] == 0)
    wait_30 = next(r for r in waiting['conditional_rates'] if r['horizon_s'] == 10 and r['elapsed_s'] == 30)
    prior_tests = (profile or {}).get('regression_tests_passed', 36)
    notes[3] = notes[3].replace(f'{prior_tests} passing tests', f"{waiting.get('regression_tests_passed', prior_tests)} passing tests")
    notes[3] = notes[3].replace('on the current RTX A6000', 'validated on an RTX A6000')
    notes[4] = f"""We analyzed all 25 sessions in our local FreeInference file, extracting 1,224 eligible tool-related request gaps without replay time scaling. The median was {waiting['distribution']['median_s']:.2f} seconds and the ninety-fifth percentile was {waiting['distribution']['p95_s']:.2f} seconds.

For a fixed ten-second horizon, the empirical return frequency was {wait_initial['estimate']*100:.1f} percent initially and {wait_30['estimate']*100:.1f} percent after waiting thirty seconds. However, the uncertainty is wide and the sessions remaining at risk change.

We also held each source session out of training. Session-average Brier score was {constant_brier:.4f} for a constant-frequency baseline and {elapsed_brier:.4f} for a simple elapsed-conditional estimator. Lower is better: there was no macro improvement in this local check.

These are completed request gaps, not independent tool runtimes or eventual non-return probabilities. The result motivates better modeling; it does not validate elapsed time alone or StateValue."""
    notes[6] = """The next engineering task is selective block control, respecting active and shared prefixes. Then we can connect fixed TTL and the cost-aware policies.

For return-time modeling, the local elapsed-only check did not improve session-average prediction, so we need more sessions and tool or context conditioning.

Final evaluation will combine controlled workloads and the frozen 24-session, 106-request synthetic replay under matched budgets. It must measure both returning-agent latency and the impact on competing requests.

At midterm, we have a reproducible baseline, verified execution paths, recovery-cost measurements, and waiting-time diagnostics."""
    notes[1] += "\n\nNext, I will show how we estimate the probability term from observed waiting gaps."
    notes[4] = """We use timestamps from real agent traces to estimate the probability in our score. We measure the gap between a model response and the next tool-triggered request.

The idea is simple. If an agent has already been waiting for a while, we look at past waits that were still going at that point. Then we ask: how often did the next request arrive shortly afterward?

The curve shows how this observed frequency changes with waiting time. For longer waits, fewer examples remain, so the estimate is less certain.

We also checked on separate sessions. This simple estimate wasn't more accurate than a fixed probability, so we still need a better return-time model. It also only covers waits where a return was recorded.

Next, I'll introduce the serving baseline and prototype."""
    notes[2] = """To evaluate cache policies, we use native LRU as our serving baseline. vLLM manages GPU prefix blocks with an explicit KV budget. LMCache provides an optional four-gigabyte CPU LRU tier. Disabling that tier preserves GPU prefix caching.

We plan to compare native LRU with fixed TTL, a mean-duration cost-aware policy, and StateValue. Only the native policy is currently validated.

For fair comparisons, we fix the model revision, input tokens, seed, and output length. The runner starts fresh services, saves metrics and logs, checks results, and stops its own services. Next are the implemented components."""
    notes[3] = """We built a Python experiment harness with two modules.

The replay runner starts vLLM and LMCache, sends fixed token-ID requests, replays tool gaps, and measures response time and cache activity. It saves the results and stops its services.

The cache-control adapter executes an action we specify: keep GPU caching, invalidate GPU caching while preserving the CPU copy, or clear both tiers. It waits for requests and transfers to finish and checks each operation's result.

vLLM and LMCache still handle inference, KV allocation, and data movement. Our code provides experiment orchestration and cache-control interfaces. Automatic policy decisions and selective block control are not implemented yet."""

titles[6] = 'Milestones: prototype to policy evaluation'
sections[6] = 'COURSE MILESTONES'
notes[6] = """We follow the course milestones.

For P2, our baseline, controlled prototype, and profiling results are ready. The two-page report will summarize the method, prototype, pilot comparison, and risks.

By P3, we aim to freeze the evaluation setup and show initial comparisons, starting with native LRU and fixed TTL.

For P4, we aim to finish the main comparisons, ablations, and a boundary case, with repeated measurements where appropriate.

The main policy risks are inaccurate probability or cost estimates, and overhead that cancels the savings. We need to test whether our decisions improve overall performance under contention."""

# Five-minute spoken script. Detailed numbers/methods remain on the slides and
# in the experimental reports; do not read every label aloud.
notes[0] = """When a coding agent calls a tool, its KV cache may sit idle until the tool returns. We can keep it on the GPU, keep a CPU copy, or discard it. These choices trade GPU capacity against recovery cost. The question is how to choose when return time is uncertain and other requests may need the same memory."""
notes[1] = """StateValue gives each idle state a score. We estimate its chance of returning soon, multiply by the recovery time that retention could save, and divide by its size. Under GPU memory pressure, lower-value states would be released first. The savings depend on the fallback: CPU restoration or recomputation. This is our proposed policy; it has not yet been evaluated."""
notes[4] = """We estimate return probability using timestamps from real agent traces. For an agent still waiting, we look at past waits that lasted that long and count how often a request arrived soon afterward. The curve shows that the observed frequency changes, but long waits have fewer examples. On held-out sessions, this simple estimate did not beat a constant probability. So the calculation is implemented, but a reliable return model remains open."""
notes[2] = """Our serving baseline is vLLM's native block LRU, with an optional LMCache CPU tier. We fix the model, workloads, cache budgets, and generation settings. This gives us a reproducible reference for comparing fixed TTL, mean-duration cost-aware, and StateValue policies."""
notes[3] = """We built the Python harness shown in the middle. The replay runner sends fixed requests, reproduces tool gaps, and collects timings and cache metrics. The cache-control adapter executes the actions we specify, after checking that operations are idle. vLLM and LMCache handle inference, allocation, and transfers. Our controller currently works globally on an isolated prefix; automatic policy decisions and selective block control are still missing."""
notes[5] = """Here we compare GPU reuse, CPU restoration, and recomputation across context lengths. The main finding is that recomputation becomes much more expensive for longer contexts, while CPU restoration avoids much of that cost. So if a CPU copy exists, GPU retention should be valued against CPU restoration, not full recomputation.

GPU reuse is fastest for the returning request, but it occupies capacity other requests could use. We have measured recovery savings; the remaining question is whether those savings justify the GPU space under contention."""
notes[6] = """For P2, our baseline, controlled prototype, and profiling results are ready. By P3, we aim to fix the evaluation setup and show initial policy comparisons. P4 targets the main results, ablations, and a boundary case. The main policy risk is that prediction errors or transfer and decision overhead could erase the expected savings."""

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W/72), Inches(H/72)
prs.core_properties.title = 'StateValue — Midterm'
prs.core_properties.subject = 'Idle KV cache placement: verified baseline and action paths'
pdf = canvas.Canvas(str(OUT / 'StateValue_Midterm.pdf'), pagesize=(W, H))
pdf.setTitle('StateValue — Midterm')
slide = None
page_text = []
all_text = []


def rect(x, y, w, h, fill=PANEL, border=None, radius=10, dashed=False):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                   Pt(x), Pt(y), Pt(w), Pt(h))
    if radius:
        shape.adjustments[0] = min(radius / min(w, h), .3)
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(fill.lstrip('#'))
    if border:
        shape.line.color.rgb = RGBColor.from_string(border.lstrip('#'))
        shape.line.width = Pt(.8)
        if dashed:
            shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    else:
        shape.line.fill.background()
    pdf.setFillColor(HexColor(fill))
    pdf.setStrokeColor(HexColor(border or fill))
    pdf.setLineWidth(.8)
    pdf.setDash([4,3] if dashed else [])
    pdf.roundRect(x, H-y-h, w, h, radius, fill=1, stroke=bool(border))
    pdf.setDash([])


def wrap(text, width, size, bold=False):
    result = []
    for paragraph in text.split('\n'):
        line = ''
        for word in paragraph.split(' '):
            trial = (line + ' ' + word).strip()
            if pdfmetrics.stringWidth(trial, 'Bold' if bold else 'Body', size) > width * .97 and line:
                result.append(line)
                line = word
            else:
                line = trial
        result.append(line)
    return result


def text(x, y, w, h, content, size=18, color=WHITE, bold=False):
    lines = wrap(str(content), w, size, bold)
    lead = size * 1.22
    assert len(lines) * lead <= h + 3, (titles[DISPLAY_ORDER[len(all_text)]], content, len(lines), h)
    assert x >= 0 and y >= 0 and x+w <= W+1 and y+h <= H+1
    box = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    frame = box.text_frame
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = False
    for i, line in enumerate(lines):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = line
        p.font.name = 'Arial'
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = RGBColor.from_string(color.lstrip('#'))
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = Pt(lead)
        pdf.setFont('Bold' if bold else 'Body', size)
        pdf.setFillColor(HexColor(color))
        pdf.drawString(x, H-y-size-i*lead, line)
    page_text.append(str(content))


def label(x, y, content, color=TEAL):
    text(x, y, 860-x+44, 20, content, 10, color, True)


def takeaway(y, heading, body, color=TEAL):
    rect(44, y, 872, 66, fill=PANEL, border=LINE)
    rect(44, y, 4, 66, fill=color, radius=0)
    text(61, y+10, 835, 20, heading, 12, color, True)
    text(61, y+32, 835, 28, body, 15)


def table(x, y, widths, headers, rows, row_h=43, sizes=None):
    total = sum(widths)
    rect(x, y, total, row_h*(len(rows)+1), fill=PANEL, border=LINE)
    for ri, row in enumerate([headers]+rows):
        xx = x
        for ci, cell in enumerate(row):
            text(xx+12, y+ri*row_h+10, widths[ci]-24, row_h-10,
                 cell, (sizes or [15]*len(widths))[ci] if ri else 11,
                 TEAL if ri == 0 else WHITE, ri == 0 or ci == 0)
            xx += widths[ci]
        if ri < len(rows):
            rect(x+8, y+(ri+1)*row_h, total-16, .6, fill=LINE, radius=0)


def picture(x, y, w, h, path):
    slide.shapes.add_picture(str(path), Pt(x), Pt(y), width=Pt(w), height=Pt(h))
    pdf.drawImage(ImageReader(str(path)), x, H-y-h, width=w, height=h, mask='auto')


def link(points, **kwargs):
    add_link(slide, pdf, points, **kwargs)


def begin(i):
    global slide, page_text
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor.from_string(BG[1:])
    pdf.setFillColor(HexColor(BG)); pdf.rect(0, 0, W, H, fill=1, stroke=0)
    page_text = []
    display_index = DISPLAY_ORDER.index(i)
    text(44, 20, 360, 18, 'STATEVALUE  /  MIDTERM', 10, MUTED, True)
    text(580, 20, 336, 18, sections[i], 10, TEAL, True)
    text(44, 62, 872, 80, titles[i], 30, WHITE, True)
    rect(44, 519, 872, 2, fill=LINE, radius=0)
    rect(44, 519, 872*(display_index+1)/7, 2, fill=TEAL, radius=0)
    text(44, 490, 820, 19, 'STATEVALUE  ·  CODING AGENTS / IDLE KV CACHE', 9, MUTED)
    text(876, 490, 40, 19, f'{display_index+1} / 7', 9, MUTED)
    slide.notes_slide.notes_text_frame.text = f'Budget: {durations[i]} seconds.\n\n' + notes[i]
    if waiting and i == 4:
        slide.notes_slide.notes_text_frame.text += '\n\nReference (not spoken): Nixon et al. (2026), From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads. CC-BY-4.0. https://github.com/HarvardMadSys/freeinference_agentic_trace#trace-format'


def end():
    all_text.append(page_text[:])
    pdf.showPage()


# 1 — problem and the three alternatives.
begin(0)
for x, tag, title, detail in [(44, '01', 'Generate tool call', 'Compiler / test suite'),
                              (344, '02', 'Wait for tool', 'KV state is idle'),
                              (644, '03', 'Agent returns', 'Prefix can be reused')]:
    rect(x, 150, 272, 90, border=LINE)
    text(x+16, 161, 35, 24, tag, 13, TEAL, True)
    text(x+16, 185, 245, 27, title, 17, bold=True)
    text(x+16, 213, 245, 22, detail, 12, MUTED)
for x in (319, 619): text(x, 183, 25, 35, '→', 20, TEAL)
cards = [(44, 'RETAIN ON GPU', 'Fast reuse', 'Consumes GPU cache capacity', TEAL),
         (344, 'OFFLOAD TO CPU', 'Recover without full prefill', 'Transfer + restoration cost', BLUE),
         (644, 'DISCARD', 'Stop retaining cached state', 'Recompute prefix on return', AMBER)]
for x, title, gain, cost, color in cards:
    rect(x, 264, 272, 121, border=LINE)
    text(x+16, 278, 243, 22, title, 12, color, True)
    text(x+16, 309, 243, 39, gain, 15, bold=True)
    text(x+16, 355, 243, 25, cost, 11, MUTED)
takeaway(407, 'THE RESEARCH PROBLEM', 'Tool return time is uncertain; memory and recovery costs differ.')
end()

# 2 — proposed ranking, explicitly not a tested policy.
begin(1)
label(44, 145, 'PROPOSED RANKING RULE  /  NOT YET IMPLEMENTED', AMBER)
rect(44, 176, 872, 95, border=LINE)
text(66, 196, 825, 40, 'Value = P(return within H | waited t) × recovery savings / cache bytes', 18, TEAL, True)
text(66, 243, 825, 22, 'Saved time is relative to CPU restoration or prefix recomputation.', 12, MUTED)
for x, title, detail in [(44, 'RETURN PROBABILITY', 'Condition on elapsed waiting time.'),
                        (344, 'RECOVERY SAVINGS', 'Estimate the cost of the alternative.'),
                        (644, 'STATE SIZE', 'Compare expected savings per byte.')]:
    rect(x, 296, 272, 90, border=LINE)
    text(x+15, 310, 242, 20, title, 11, BLUE, True)
    text(x+15, 341, 242, 42, detail, 14)
takeaway(407, 'INTENDED DECISION', 'Release low-value idle states first when GPU capacity is tight.')
end()

# 5 — research hypotheses, explicitly future evaluation rather than engineering checks.
begin(4)
if waiting:
    text(44, 142, 872, 24, 'PURPOSE  Estimate the conditional return-probability term in the score.', 14, TEAL, True)
    text(44, 166, 872, 20, 'Estimate = count(t < T ≤ t + H) / count(T > t)  |  T: observed gap  |  1,224 gaps / 25 sessions', 11, MUTED)
    picture(44, 190, 872, 244, ROOT / 'experiments/wait_gap_profile/conditional_return_slide.png')
    text(44, 442, 872, 35, f'HELD-OUT CHECK (H=10s)  Session-average Brier: constant {constant_brier:.4f}; elapsed {elapsed_brier:.4f} (lower is better).\nNo macro improvement in this local check; variable rates alone do not establish prediction or policy gains.', 12, WHITE)
else:
    text(44, 143, 872, 24, 'PLANNED TESTS  /  NO POLICY-EFFECTIVENESS RESULTS YET', 12, TEAL, True)
    for y, tag, title, detail in [
        (182, 'H1', 'Elapsed waiting time adds useful information',
         'Hold mean wait constant; vary the shape of the return-time distribution.'),
        (277, 'H2', 'Recovery savings per byte improve placement',
         'Vary prefix sizes and memory pressure; compare against recency and fixed TTL.')]:
        rect(44, y, 872, 81, border=LINE)
        text(60, y+14, 52, 32, tag, 22, TEAL, True)
        text(129, y+12, 766, 27, title, 17, bold=True)
        text(129, y+46, 766, 28, detail, 13)
    text(44, 381, 872, 30, 'FAIR COMPARISON  Same inputs, model settings, GPU budget and CPU budget.', 14, TEAL, True)
    takeaway(416, 'WHAT WOULD COUNT AS A BENEFIT?', 'Lower overall TTFT at matched budgets; report competing-request delays and recovery work.')
end()

# 3 — policy baseline and fairness controls.
begin(2)
table(44, 147, [250, 412, 210], ['POLICY', 'DECISION SIGNAL', 'STATUS'], [
    ['Native block LRU', 'Recency of GPU block use', 'Validated'],
    ['Fixed TTL', 'A fixed waiting threshold', 'Planned'],
    ['Mean-duration cost-aware', 'Mean wait + recovery cost', 'Planned'],
    ['StateValue', 'Conditional return probability + cost', 'Proposed'],
], row_h=42, sizes=[13, 14, 14])
text(44, 371, 872, 30, 'GPU prefix LRU  +  optional 4 GiB LMCache CPU LRU', 18, TEAL, True)
takeaway(411, 'CONTROLLED SETUP', 'Fixed model revision, frozen inputs, seed 42, 32 output tokens, cold caches.')
end()

# 4 — implementation status before experimental evidence.
titles[3] = 'What we have built: system architecture'
begin(3)
draw_architecture(rect, text, link)
text(44, 477, 872, 13, 'Navy: requests / data · Teal: cache commands · Dashed: planned policy · Current control is global and single-prefix', 8, MUTED)
end()

# 6 — measured native pressure experiment.
begin(5)
if profile:
    text(44, 142, 872, 24, 'PURPOSE  Measure the recovery-cost inputs needed by a retention policy.', 14, TEAL, True)
    text(44, 166, 872, 20, 'Median + IQR + all samples  |  n = 10 / condition  |  2 warmups excluded  |  fixed cache budgets', 11, MUTED)
    picture(44, 190, 872, 244, ROOT / 'experiments/recovery_cost_profile/recovery_ttft_slide.png')
    text(44, 442, 872, 35, f'RESULT  At 4,096 tokens: CPU saves {saving_4096:.1f} ms vs recompute; GPU saves {gpu_saving_4096:.1f} ms vs CPU (paired medians).\nTier-dependent costs inform the score; initial CPU storage and competing-request effects are not measured.', 12, WHITE)
else:
    # Historical functional pressure result, used before profiling data existed.
    text(44, 142, 872, 30, 'PURPOSE  Test whether a CPU copy avoids recomputation after GPU capacity pressure.', 14, TEAL, True)
    text(44, 179, 872, 28, 'A → B → C → D → A′    |    Four distinct 4,096-token prefixes; A′ = A + 16', 16, bold=True)
    rows = []
    for name, config, budget in [('probe-no-cpu-01', 'GPU only', '256 MiB'),
                                 ('probe-cpu-01', 'GPU + CPU', '256 MiB'),
                                 ('probe-large-01', 'Large GPU + CPU', '12 GiB')]:
        s = pressure[name]
        rows.append([config, budget, f"{int(s['prefix_hit_tokens_delta']):,}",
                     'N/A' if s['retrieved_tokens'] is None else f"{s['retrieved_tokens']:,}",
                     f"{int(s['prefill_kv_computed_tokens_delta']):,}"])
    table(44, 220, [232, 140, 150, 165, 185], ['CONFIGURATION', 'GPU KV', 'GPU HITS', 'CPU RETRIEVED', 'TOTAL PREFILL'], rows, row_h=40, sizes=[13,14,15,15,15])
    text(44, 392, 872, 27, 'RESULT  CPU caching avoided 4,096 prefill tokens in this pressure probe.', 15, BLUE, True)
    text(44, 429, 872, 50, 'CONCLUSION  CPU recovery remains available when GPU prefix reuse is lost.\nOne run per configuration; no claim of consistent latency gain, exact LRU order or policy superiority.', 12, MUTED)
end()

# 7 — course milestones, concrete project progress and remaining risks.
begin(6)
for y, number, title, detail in [
    (150, 'P2', 'PROTOTYPE & PILOT RESULTS · CURRENT STAGE',
     'Ready: baseline, global action prototype, recovery-cost and waiting-time profiling.\nDeliver: 2-page PDF (excl. references), pilot figure/table, findings, next steps and risk.'),
    (232, 'P3', 'NOV 23 · EVALUATION PLAN & INITIAL RESULTS',
     'Fix workloads, metrics, baselines and experiment budget; submit initial comparisons.\nStart with Native LRU vs Fixed TTL; plan cost/probability ablations.'),
    (314, 'P4', 'DEC 7 · MAIN RESULTS & ABLATIONS',
     'Submit main comparisons, an ablation, and a failure or boundary case.\nInclude repeated measurements or uncertainty where relevant.')]:
    rect(44, y, 872, 74, border=LINE)
    text(60, y+18, 55, 32, number, 23, TEAL, True)
    text(130, y+10, 770, 22, title, 12, BLUE, True)
    text(130, y+36, 770, 34, detail, 12)
rect(44, 407, 872, 68, border=LINE)
text(60, 417, 840, 20, 'MAIN POLICY RISKS', 12, TEAL, True)
text(60, 440, 840, 32, 'Prediction and cost errors may lead to poor cache-tier choices.\nTransfer/control overhead may outweigh savings under contention.', 13, WHITE)
end()

prs.save(OUT / 'StateValue_Midterm.pptx')
pdf.save()

def timestamp(seconds):
    return f'{seconds//60}:{seconds%60:02d}'

md = ['# StateValue midterm — 5-minute speaker notes', '',
      'Seven slides. Total time: 5:00. Slides and speaker notes are in English.', '',
      'The deck separates proposed policy, implemented mechanisms, and measured evidence.', '']
elapsed = 0
for display_index, i in enumerate(DISPLAY_ORDER):
    note = notes[i]
    md += [f'## {display_index+1}. {titles[i]}', '',
           f'Time: {timestamp(elapsed)}–{timestamp(elapsed+durations[i])} ({durations[i]} seconds)', '', note, '']
    elapsed += durations[i]
md += ['## Evidence sources', '',
       '- `experiments/three_action_demo.json`: final action run, six trials and twelve requests.',
       '- `runs/current-cu129/{probe-no-cpu-01,probe-cpu-01,probe-large-01}/summary.json`: native pressure probes.',
       '- `docs/cache-actions.md`: controller scope and execution semantics.',
       '- `runs/plans/native-lru-probe-v2.json`: frozen probe input.', '',
       'The three-path engineering checks are summarized on the implementation slide, not presented as a research experiment.',
       'Slide 5 contains hypotheses and planned evaluations, not measured policy outcomes.',
       'The baseline experiment on slide 6 uses the native A/B/C/D/A′ probe, not a StateValue policy.',
       'The 106-request trace is future work on the current machine.', '']
if profile:
    md = [line.replace('The baseline experiment on slide 6 uses the native A/B/C/D/A′ probe, not a StateValue policy.',
                       'Slide 6 reports repeated recovery-cost profiling; warmups are excluded, all measured samples are retained, and StateValue is not evaluated.') for line in md]
    md += ['Profiling source: `experiments/recovery_cost_profile/results.json`, `samples.csv`, and `README.md`.', '']
if waiting:
    md = [line.replace('Slide 5 contains hypotheses and planned evaluations, not measured policy outcomes.',
                       'Slide 3 estimates the probability term from observed gaps and reports a session-held-out forecast check; neither is a cache-policy evaluation.') for line in md]
    md += ['Waiting source: `experiments/wait_gap_profile/results.json`, `gaps.csv`, `heldout_predictions.csv`, `README.md`.',
           'Dataset attribution: Nixon et al. (2026), From Requests to Sessions: A Large-Scale Characterization of Human-Driven Agentic Workloads; doi:10.5281/zenodo.23903440; CC-BY-4.0.',
           'Field definition: https://github.com/HarvardMadSys/freeinference_agentic_trace#trace-format', '']
(OUT / 'Speaker_Notes_5min.md').write_text('\n'.join(md))
(OUT / 'slide_text.json').write_text(json.dumps(all_text, indent=2))
(OUT / 'validation_data.json').write_text(json.dumps({'action_result': str(ROOT/'experiments/three_action_demo.json'),
    'durations_seconds': [durations[i] for i in DISPLAY_ORDER], 'total_seconds': sum(durations),
    'slide_titles': [titles[i] for i in DISPLAY_ORDER],
    'speaker_word_count': len(re.findall(r"\b[\w’-]+\b", ' '.join(notes))),
    'action_trials': len(data['trials']), 'action_requests': data['successful_requests'],
    'profile_result': str(profile_file) if profile else None,
    'profile_samples': profile['measured_samples'] if profile else None,
    'wait_profile_result': str(wait_file) if waiting else None,
    'wait_gaps': waiting['audit']['eligible_gaps'] if waiting else None,
    'pressure_runs': {n: {k:s.get(k) for k in ('successful_requests','gpu_capacity_tokens','prefix_hit_tokens_delta',
                        'retrieved_tokens','prefill_kv_computed_tokens_delta')} for n,s in pressure.items()}}, indent=2))
print('Created PPTX, PDF and speaker notes. Speaking words:', len(' '.join(notes).split()))
