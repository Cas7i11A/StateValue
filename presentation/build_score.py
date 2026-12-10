"""Minimal StateValue scoring diagram for the method section."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT=Path(__file__).resolve().parent
BG, NAVY, TEAL, BORDER='#F7F8FA','#142536','#0A7E80','#C5D5DC'
fig,ax=plt.subplots(figsize=(10,3.9))
fig.patch.set_facecolor(BG)
ax.set_xlim(0,10);ax.set_ylim(0,3.9);ax.axis('off')
ax.text(5,3.58,'How StateValue computes a retention score',ha='center',fontsize=17,fontweight='bold',color=NAVY)
inputs=[(.15,'Return probability',r'$p_i(t,H)$','Return within the next H seconds,\ngiven tool category and elapsed wait'),
        (3.52,'Recovery time saved',r'$\Delta C_i$','Fallback recovery time\nminus GPU reuse time'),
        (6.89,'KV cache size',r'$M_i$','GPU memory occupied\nby the prefix')]
for x,title,symbol,body in inputs:
 ax.add_patch(FancyBboxPatch((x,1.65),2.96,1.37,boxstyle='round,pad=.02,rounding_size=.08',facecolor='white',edgecolor=BORDER,linewidth=1.3))
 ax.text(x+1.48,2.78,title,ha='center',fontsize=12,fontweight='bold',color=TEAL)
 ax.text(x+1.48,2.38,symbol,ha='center',fontsize=20,color=NAVY)
 ax.text(x+1.48,1.88,body,ha='center',va='center',fontsize=9.3,color=NAVY,linespacing=1.4)
for a,b in [((1.63,1.63),(3.9,1.03)),((5,1.63),(5,1.03)),((8.37,1.63),(6.1,1.03))]:
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color=TEAL,linewidth=1.4))
ax.add_patch(FancyBboxPatch((2.95,.25),4.1,.75,boxstyle='round,pad=.02,rounding_size=.08',facecolor='white',edgecolor=TEAL,linewidth=1.6))
ax.text(5,.64,r'$S_i(t)=\frac{p_i(t,H)\;\times\;\Delta C_i}{M_i}$',ha='center',va='center',fontsize=23,color=NAVY)
ax.text(5,.045,'Higher score = higher priority to retain on GPU',ha='center',va='center',fontsize=10,color=TEAL)
fig.subplots_adjust(left=.01,right=.99,top=.99,bottom=.03)
for ext in ('pdf','svg','png'):
 fig.savefig(OUT/f'StateValue_Score.{ext}',dpi=200,facecolor=BG)
plt.close(fig)
