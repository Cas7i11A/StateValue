#!/bin/bash
# Render the poster template locally and write a 1/3-scale preview.
S=/var/tmp/claude-564423/s/024648440368/scratchpad
cd $S/preview || exit 1
sed -e 's/FIG_GAPS/fig_gaps.svg/; s/FIG_COSTS/fig_costs.svg/; s/FIG_POLICIES/fig_policies.svg/; s/FIG_INFORMATION/fig_information.svg/; s/FIG_TIER/fig_tier.svg/' -e '/support.js/d' $S/poster/template.html > poster.html
rm -f shot.png
HOME=$S/ffhome timeout 150 firefox --headless --screenshot $S/preview/shot.png --window-size=3456,4608 file://$S/preview/poster.html >/dev/null 2>&1
$S/plot-venv/bin/python -c "
from PIL import Image
im=Image.open('$S/preview/shot.png'); im.resize((1152,1536),Image.LANCZOS).save('$S/preview/shot_small.png')"
ls -la --time-style=+%T shot.png
