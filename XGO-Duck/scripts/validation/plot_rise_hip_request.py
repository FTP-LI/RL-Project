import csv
from pathlib import Path
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-hip-request'
with (out/'request.csv').open() as f:rows=list(csv.DictReader(f))
with (out/'sensitivity.csv').open() as f:parts=list(csv.DictReader(f))
def v(name):return np.array([float(r[name]) for r in rows]).reshape(3,51)
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(10.4,6.0),layout='constrained')
t=np.arange(355,406)
for key,label,c in [('request','Policy','#aa451a'),('target','Command','#215697'),('angle','Measured','#008471')]:
    axes[0,0].plot(t,abs(v(key)[0]-v(key)[1]),lw=1.6,label=label,color=c)
axes[0,0].set(title='Left hip roll difference',ylabel='Absolute gap (rad)',xlim=(355,396))
axes[0,0].axhline(.04,ls=':',color='k',lw=1)
axes[0,0].legend(fontsize=8,frameon=False)
for i,(tag,c) in enumerate([('Tilt check','#aa451a'),('Earlier pass','#215697')]):
    axes[0,1].plot(t,v('request')[i],color=c,ls='--',lw=1.3,label=tag+' / policy')
    axes[0,1].plot(t,v('target')[i],color=c,lw=1.5,label=tag+' / sent')
    axes[1,0].plot(t,v('knee_rate')[i],color=c,lw=1.5,label=tag)
axes[0,1].set(title='Left hip roll at handoff',xlim=(365,378),ylabel='Angle (rad)',ylim=(-.3,.08))
axes[0,1].legend(fontsize=8,frameon=False,ncol=2,loc='upper center')
axes[1,0].set(title='Measured left knee speed',xlim=(355,392),ylabel='Speed (rad/s)')
axes[1,0].legend(fontsize=8,frameon=False)
data=[r for r in parts if r['k']=='372' and r['part']!='left_roll_only']
a=axes[1,1]
vals=[float(r['after']) for r in data]
a.barh(['Gyro','Gravity','Angles','Joint speeds','History','Left knee speed'],vals,color='#3a7797')
a.axvline(float(data[0]['gap']),ls=':',color='k')
a.set(title='Step 372 after replacing one input group',xlabel='Remaining request gap (rad)',xlim=(0,.061))
for i,vv in enumerate(vals):a.text(vv+.0006,i,f'{vv:.3f}',va='center',fontsize=8)
for a in [axes[0,0],axes[0,1],axes[1,0]]:
    a.grid(axis='y',alpha=.18);a.set_xlabel('Control step')
    a.axvspan(371,372,color='#c4a455',alpha=.16)
fig.savefig(out/'request.png',dpi=124)
