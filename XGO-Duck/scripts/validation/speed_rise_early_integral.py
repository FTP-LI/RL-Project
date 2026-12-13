"""Show the two different angular speed conditions for the 297 example."""
from pathlib import Path
from plot_roll_neck_ablation import plt,apply_figure_style
import csv
out=Path(__file__).resolve().parents[2]/'records/reports/rise-early-integral'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
wait=[r for r in read('wait.csv') if r['world']=='297' and r['role']=='early-integral']
seq=[r for r in read('terminal.csv') if r['world']=='297' and int(r['k'])<=422]
apply_figure_style(sizes=(11,10,9))
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
a.plot([int(x['k']) for x in wait],[float(x['speed_rad_s']) for x in wait],marker='o',ms=4,c='#165493')
a.axhline(.10,c='#b74718',ls='--')
a.set(title='297    Fastest joint before handoff',xlabel='Control step',ylabel='Joint speed (rad/s)',xticks=[321,323,325,327,329,331],ylim=(.085,.19))
ks=[int(x['k']) for x in seq]
for key,c,lab,sty in zip(('speed_rad_s','wx','wy','wz'),('#172e43','#006d62','#b74b19','#844881'),('Total','|x|','|y|','|z|'),('-','-.',':','--')):
    b.plot(ks,[abs(float(x[key])) for x in seq],color=c,label=lab,ls=sty,lw=1.7)
b.axhline(1.,c='#b74718',ls='--')
b.axvspan(402.5,409.5,color='#fdd795',alpha=.38)
b.set(title='297    Standing assessment',xlabel='Control step',ylabel='Body angular speed (rad/s)',xticks=[401,405,409,413,417,421],ylim=(0,1.97))
b.legend(loc='upper right',ncol=2,frameon=False)
fig.savefig(out/'speed.png',dpi=130)
plt.close(fig)
