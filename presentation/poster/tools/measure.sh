#!/bin/bash
# Render every card alone in a 770 px column and print natural heights plus column sums.
S=/var/tmp/claude-564423/s/024648440368/scratchpad
cd $S/poster && $S/plot-venv/bin/python -I cards.py measure || exit 1
cd $S/preview && sed -e 's/FIG_GAPS/fig_gaps.svg/; s/FIG_COSTS/fig_costs.svg/; s/FIG_POLICIES/fig_policies.svg/; s/FIG_INFORMATION/fig_information.svg/; s/FIG_TIER/fig_tier.svg/' -e '/support.js/d' measure_src.html > measure.html
rm -f m.png; HOME=$S/ffhome timeout 150 firefox --headless --screenshot $S/preview/m.png --window-size=770,16000 file://$S/preview/measure.html >/dev/null 2>&1
cd $S/poster && $S/plot-venv/bin/python - <<'PY'
import importlib.util
from PIL import Image
S="/var/tmp/claude-564423/s/024648440368/scratchpad"
spec=importlib.util.spec_from_file_location("cards", f"{S}/poster/cards.py"); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
im=Image.open(f"{S}/preview/m.png").convert("RGB"); px=im.load(); w,h=im.size
bg=(0xF7,0xF7,0xF4); runs=[]; start=None
for y in range(h):
    inside=px[12,y]!=bg
    if inside and start is None: start=y
    if not inside and start is not None: runs.append(y-start); start=None
hs=dict(zip(m.ORDER, runs)); assert len(runs)==len(m.ORDER), (len(runs), len(m.ORDER))
for k in m.ORDER: print(f"{m.ORDER.index(k)+1:2d} {k:12s} {hs[k]}")
for col in m.COLUMNS: print("column", sum(hs[k] for k in col)+44*(len(col)-1), col)
PY
