import re, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for name in ["fig_gaps", "fig_costs", "fig_policies", "fig_information", "fig_tier"]:
    t = (src / f"{name}.svg").read_text()
    t = re.sub(r"<metadata>.*?</metadata>", "", t, flags=re.S)
    t = re.sub(r"<style[^>]*>.*?</style>", "", t, flags=re.S)
    t = t.replace('<g id="figure_1">', '<g id="figure_1" stroke-linejoin="round" stroke-linecap="butt">', 1)
    (dst / f"{name}.svg").write_text(t)
    print(name, len(t), "f7f7f4" in t.lower())
