"""Compact report figure from existing measured live-policy data; no inference."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'experiments/live_policy_mixed'
rows=list(csv.DictReader((DATA/'metrics.csv').open()))
seeds=list(csv.DictReader((DATA/'seed_metrics.csv').open()))
BG,NAVY,TEAL,CPU='#F7F8FA','#142536','#0A7E80','#B8C7D2'
plt.rcParams.update({'font.size':11,'text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.9),gridspec_kw={'width_ratios':[1,1.05]})
fig.patch.set_facecolor(BG)
for ax in (a,b):
 ax.set_facecolor(BG)
 ax.set_axisbelow(True)
 ax.grid(axis='y',alpha=.16)
policies=['lru','statevalue']; mixes=['uniform','mixed']
for j,p in enumerate(policies):
 x=np.arange(2)+(j-.5)*.34
 values=[float(next(r for r in rows if r['scenario']==m and r['policy']==p)['return_ttft_mean_ms']) for m in mixes]
 bars=a.bar(x,values,.31,color=[NAVY,TEAL][j],label=['Native LRU + CPU','StateValue + CPU'][j],zorder=3)
 a.bar_label(bars,fmt='%.2f',padding=5,fontsize=10)
 for k,m in enumerate(mixes):
  points=[float(r['return_ttft_mean_ms']) for r in seeds if r['scenario']==m and r['policy']==p]
  a.scatter(x[k]+np.linspace(-.07,.07,len(points)),points,s=18,facecolors='white',edgecolors=[NAVY,TEAL][j],linewidths=.9,zorder=4)
a.set_xticks(range(2),['Uniform\n4096 tokens','Mixed\n512–4096 tokens'])
a.set_ylim(0,66);a.set_ylabel('Mean return TTFT (ms)');a.set_title('(a) Return latency · lower is better',loc='left',fontsize=12,pad=10)
a.legend(loc='upper right',fontsize=8.7,frameon=False)
selected=[next(r for r in rows if r['scenario']==m and r['policy']==p) for m in mixes for p in policies]
gpu=np.array([float(r['gpu_prefix_percent']) for r in selected]);cpu=np.array([float(r['cpu_prefix_percent']) for r in selected])
x=np.array([0,.8,2,2.8])
b.bar(x,gpu,.57,color=TEAL,label='GPU reuse',zorder=3)
b.bar(x,cpu,.57,bottom=gpu,color=CPU,label='CPU restoration',zorder=3)
for pos,value in zip(x,gpu):b.text(pos,value/2,f'{value:.1f}%',ha='center',va='center',fontsize=10,color='white',fontweight='bold')
b.set_xticks(x,['LRU','StateValue','LRU','StateValue']);b.tick_params(axis='x',labelsize=9)
b.set_ylim(0,118);b.set_yticks([0,25,50,75,100]);b.set_ylabel('Returning prefix tokens (%)')
b.set_title('(b) Recovery source · token-weighted',loc='left',fontsize=12,pad=10)
b.legend(loc='upper center',ncol=2,fontsize=8.7,frameon=False)
for center,label in ((.4,'Uniform'),(2.4,'Mixed')):
 b.text(center,-.19,label,transform=b.get_xaxis_transform(),ha='center',va='top',fontsize=11)
fig.subplots_adjust(left=.075,right=.985,top=.88,bottom=.24,wspace=.31)
for ext in ('pdf','svg','png'):
 fig.savefig(ROOT/'presentation'/f'StateValue_Pilot_Report.{ext}',dpi=200,facecolor=BG)
plt.close(fig)
