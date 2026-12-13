from pathlib import Path
import csv
from plot_roll_neck_ablation import plt,apply_figure_style
out=Path(__file__).resolve().parents[2]/'records/reports/route-drive-release'
with (out/'trace.csv').open() as f:rows=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
for arm,col,ls,label in zip(('reference','supply','lag'),('#315e9b','#c3481e','#087773'),('-','--','-.'),('7.7 V / 4 ms','7.4 V / 4 ms','7.7 V / 8 ms')):
    seq=[r for r in rows if r['arm']==arm]
    t=[int(x['offset_ms']) for x in seq]
    assert all(int(x['world'])==690 and x['joint']=='left_knee' for x in seq)
    if arm=='reference':axes[0].step(t,[float(r['command']) for r in seq],where='post',c='#555',ls=':',lw=2,label='Reference request')
    axes[0].step(t,[float(r['received']) for r in seq],where='post',c=col,ls=ls,lw=2,label=label)
    axes[1].plot(t,[float(r['voltage_median']) for r in seq],color=col,ls=ls,marker='.',label=label)
axes[0].set(xlim=(-5,30),xticks=[0,4,8,12,16,20,24,28],ylabel='Left knee target (rad)',title='690    Command arrival')
axes[1].set(xlim=(-20,76),ylim=(6.97,7.85),ylabel='Median voltage (V)',title='896 environments    Loaded supply')
axes[1].axhline(7.,color='#666',ls=':')
for ax in axes:
    ax.set_xlabel('Time from release command (ms)')
    ax.legend(loc='upper right',frameon=False,fontsize=8)
fig.savefig(out/'motor.png',dpi=128)
plt.close(fig)
