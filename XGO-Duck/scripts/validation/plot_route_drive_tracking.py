"""Keep m/s and rad/s in separate panels with independent y axes."""
from pathlib import Path
import csv,numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/route-drive-tracking'
def read(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
series,turn=read('seconds'),read('turn325')
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(10.1,5.75),layout='constrained',sharex=True)
for ax,(cmd,label,target) in zip(axes.flat,[('forward','Forward',.15),('strafe-left','Strafe left',.08),('strafe-right','Strafe right',.08),('turn-left','Left turn | case 325',.4)]):
    for arm,tag,c in zip(('reference','supply','lag'),('7.7 V, 4 ms','7.4 V, 4 ms','7.7 V, 8 ms'),('#36569d','#b34c18','#008471')):
        for role,ls in zip(('selected-first','selected-repeat'),('-','--')):
            rows=[x for x in (turn if cmd=='turn-left' else series) if x['group']==arm and x['role']==role and (cmd=='turn-left' or x['command']==cmd)]
            if not rows:continue
            if cmd=='turn-left':
                v=np.array([float(x['rate']) for x in rows]).reshape(20,50).mean(1)
            else:
                v=np.mean([[float(x['s'+str(i+1)]) for i in range(20)] for x in rows],0)
            ax.plot(range(1,21),v,color=c,ls=ls,marker='.',lw=1.35,label=tag if ls=='-' else None)
    ax.axhline(target,color='#242627',ls=':',lw=1.4)
    ax.axvspan(.5,5.5,color='#959fb3',alpha=.13)
    ax.set(xlim=(.5,20.5),title=label,ylabel='Yaw rate (rad/s)' if cmd=='turn-left' else 'Speed (m/s)',xticks=[1,5,10,15,20])
    ax.grid(axis='y',alpha=.23)
for ax in axes[-1]:ax.set_xlabel('Command time (s)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
fig.savefig(out/'tracking.png',dpi=128)
