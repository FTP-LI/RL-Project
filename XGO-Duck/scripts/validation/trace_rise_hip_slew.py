"""Distinguish the timing of local command edits from differences between independently integrated arms."""
import numpy as np,csv,json,sys
from pathlib import Path
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-hip-slew'
def read(f):
    with (out/f).open() as stream:return list(csv.DictReader(stream))
d=json.loads((out/'comparison.json').read_bytes())
arms=[r['role'] for r in d['arms']]
m={(r['role'],int(r['world']),int(r['k'])):r for r in read('motion.csv')}
a={(r['role'],int(r['world']),int(r['k'])):r for r in read('loads.csv')}
entries=read('entry_check.csv')
changes=read('slew.csv')
rows=[]
def first(values):return next(iter(values),'')
for w in sorted({int(r['world']) for r in entries}):
    eligible=[int(r['k']) for r in changes if int(r['world'])==w and int(r['effective'])]
    left,right=arms[-2:]
    row=dict(world=w,first_edit=first(eligible),n_edit=len(eligible))
    def gap(source,key,t):return abs(float(source[left,w,t][key])-float(source[right,w,t][key]))
    for col,key,threshold in [('target','hip_target',2e-5),('angle','hip_position',2e-5),('speed','body_speed',2e-5),('load','right_bw',.01)]:
        row[col]=first(k for k in range(330,431) if gap(a,key,k)>threshold)
    if (left,w,176) in m:
        row['speed176']=first(k for k in range(176,431) if gap(m,'speed_rad_s',k)>2e-5)
    else:row['speed176']=''
    if w in (167,297,439,677) or eligible:print(row)
    if eligible:
        t=eligible[0]
        for arm in (left,right):
            r=a[arm,w,t]
            print(arm,t,[round(float(r[z]),5) for z in ('hip_request','hip_target','hip_position','right_bw','body_speed')])
    rows.append(row)
f=out/'arm-gaps.csv'
if '--write' in sys.argv:
    with f.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
assert read(f.name)==[{k:str(v) for k,v in r.items()} for r in rows]
assert {r['world'] for r in rows if r['n_edit']}==set(d['limited'])
if '--plot' in sys.argv:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(12,7.4),layout='constrained',sharex=True)
    steps=range(330,431)
    cases=[167,439,677]
    for j,w in enumerate(cases):
        axes[0,j].set_title(f'World {w}',fontweight='bold')
        for ax,key,title in zip(axes[:,j],['hip_target','right_bw','body_speed'],['Left hip target (rad)','Right support (BW)','Trunk speed (rad/s)']):
            for idx,(role,color,label) in enumerate(zip(arms,['#446491','#BC731B','#00765D','#993596'],['Original A','Original B','Wait','Wait + slew'])):
                ax.plot(steps,[float(a[role,w,k][key]) for k in steps],lw=1.3,color=color,ls=['--',':','-','-'][idx],label=label)
            edits=[int(z['k']) for z in changes if int(z['world'])==w and z['effective']=='1']
            for x in edits:ax.axvspan(x-.5,x+.5,color='#FBC875',alpha=.4)
            ax.axvline(401,color='#4E6273',ls='--',lw=.85)
            if key=='body_speed':ax.axhline(1,color='#333943',ls=':',lw=1)
            ax.spines[['top','right']].set_visible(False)
            if j==0:ax.set_ylabel(title)
            ax.set_xlim(330,430);ax.grid(axis='y',alpha=.18)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
    fig.supxlabel('Control step    /    shaded = active target limit    /    vertical line = scoring begins',fontsize=10)
    fig.savefig(out/'comparison.png',dpi=125)
