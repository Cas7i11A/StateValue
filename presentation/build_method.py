"""Export the current StateValue method as a report-ready vector diagram."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
BG, NAVY, TEAL, BORDER, MUTED = '#F7F8FA', '#142536', '#0A7E80', '#C5D5DC', '#627783'


def main():
    fig, ax = plt.subplots(figsize=(14,7.7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0,14); ax.set_ylim(0,7.7); ax.axis('off')
    def box(x,y,w,h,title,body='',dashed=False,accent=False):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.09',
                                   facecolor='white',edgecolor=TEAL if accent else BORDER,
                                   linewidth=1.6 if accent else 1.2,linestyle='--' if dashed else '-'))
        ax.text(x+w/2,y+h-.22,title,ha='center',va='top',fontsize=12,fontweight='bold',color=TEAL if accent else NAVY)
        if body:
            ax.text(x+w/2,y+h/2-.17,body,ha='center',va='center',fontsize=10.5,color=NAVY,linespacing=1.5)
    def arrow(a,b,label=None,dashed=False):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=13,linewidth=1.4,
                                    color=MUTED if dashed else TEAL,linestyle='--' if dashed else '-'))
        if label:
            ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.14,label,ha='center',va='bottom',fontsize=9,color=NAVY,
                    bbox=dict(facecolor=BG,edgecolor='none',pad=1))
    ax.text(.35,7.32,'StateValue: prioritizing idle KV retention',fontsize=20,fontweight='bold',color=NAVY)
    ax.text(.35,6.91,'Estimate near-term reuse, value GPU retention, then choose idle blocks to release.',fontsize=12,color=MUTED)
    for x,title in ((.4,'INPUTS'),(4.8,'RETENTION SCORE'),(9.3,'GPU CACHE CONTROL')):
        ax.text(x,6.45,title,fontsize=10,fontweight='bold',color=TEAL)
    box(.4,4.75,3.55,1.35,'Return-probability lookup',
        'Observed request gaps → offline tables\nOnline: tool category + elapsed wait\nProbability of return within next H seconds')
    box(.4,2.98,3.55,1.25,'Measured recovery costs',
        'GPU reuse / CPU restore / recompute\nProfiled across prefix lengths')
    box(.4,1.7,3.55,.9,'KV footprint','Prefix size in GPU memory: Mᵢ')
    box(.4,.3,3.55,1.0,'Future: contextual prediction',
        'Previous matching-call duration, metadata\nNot used by the current live policy',dashed=True)
    arrow((2.175,1.3),(2.175,1.7),dashed=True)
    # Future features feed probability estimation, not memory sizing.
    ax.patches[-1].remove()
    ax.add_patch(FancyArrowPatch((.4,.8),(.12,5.38),connectionstyle='arc3,rad=-.08',
                               arrowstyle='-|>',mutation_scale=12,color=MUTED,linestyle='--',linewidth=1.2))
    arrow((.12,5.38),(.4,5.38),dashed=True)
    box(4.8,3.4,3.8,2.15,'Expected saving per unit memory',accent=True)
    ax.text(6.7,4.64,r'$S_i(t)=\frac{p_i(t,H)\,[C_i^{\mathrm{fallback}}-C_i^{\mathrm{GPU}}]}{M_i}$',
            ha='center',va='center',fontsize=19,color=NAVY)
    ax.text(6.7,3.89,'Fallback = CPU if its copy is confirmed;\notherwise prefix recomputation.',
            ha='center',va='center',fontsize=10.5,color=NAVY,linespacing=1.6)
    arrow((3.95,5.38),(4.8,4.98))
    arrow((3.95,3.6),(4.8,4.38))
    arrow((3.95,2.15),(4.8,3.71))
    box(9.3,4.7,4.3,1.15,'When GPU space is needed',
        'Release lowest-score idle blocks first\nReorder only zero-reference free blocks',accent=True)
    arrow((8.6,4.48),(9.3,5.2))
    box(9.3,2.75,2.0,1.3,'CPU fallback',
        'Confirmed CPU copy:\nrelease GPU entry;\nrestore on return')
    box(11.6,2.75,2.0,1.3,'Discard fallback',
        'No CPU copy:\nrelease GPU entry;\nrecompute on return')
    arrow((10.25,4.7),(10.25,4.05),'CPU copy')
    arrow((12.6,4.7),(12.6,4.05),'No CPU copy')
    box(9.3,1.2,4.3,.93,'Retain on GPU','Blocks not selected remain reusable; no pinning')
    arrow((13.6,5.25),(13.83,5.25))
    ax.plot([13.83,13.83,13.6],[5.25,1.66,1.66],color=TEAL,linewidth=1.4)
    arrow((13.83,1.66),(13.6,1.66))
    ax.text(13.92,3.55,'Not selected',rotation=90,ha='center',va='center',fontsize=9,color=NAVY)
    ax.text(4.8,2.52,'Current scope',fontsize=11,fontweight='bold',color=TEAL)
    ax.text(4.8,2.1,'Independent prefixes; active blocks protected.\nCPU-enabled pilot uses existing write-through copies;\nfresh offload admission is not optimized.',
            fontsize=10.3,color=NAVY,va='top',linespacing=1.55)
    ax.text(4.8,.51,'Dashed: planned contextual inputs.  H = 10 s in the current estimator.',
            fontsize=9.7,color=MUTED)
    fig.subplots_adjust(left=.015,right=.985,bottom=.015,top=.985)
    for ext in ('pdf','svg','png'):
        fig.savefig(OUT/f'StateValue_Method.{ext}',dpi=200,facecolor=BG)
    plt.close(fig)

if __name__=='__main__':
    main()
