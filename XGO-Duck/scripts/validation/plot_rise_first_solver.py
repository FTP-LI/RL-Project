"""Display the growth of angular-rate differences and the permutation of solver rows."""
import csv
from pathlib import Path
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-first-solver'
def read(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
table=read('worlds');rows=read('rows')
apply_figure_style(sizes=(11,10,9))
fig,(left,right)=plt.subplots(1,2,figsize=(9,3.65),layout='constrained')
for w,c,ls in zip(['297','677','439'],['#36569d','#b34c18','#008471'],['-','--','-.']):
    z=[float(x['delta']) for x in table if x['world']==w and x['field']=='body_rotation' and x['tag'].startswith('post')]
    print(w,z)
    left.plot([4,8,12,16,20],z,color=c,ls=ls,marker='o',ms=4,label=w)
left.axhline(.00002,color='#404040',ls=':')
left.set(yscale='log',xlabel='Time from restore (ms)',ylabel='Largest angular rate difference (rad/s)',xticks=[4,8,12,16,20])
left.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01),fontsize=8)
left.grid(axis='y',alpha=.25)
z=[x for x in rows if x['world']=='297']
a=[int(x['first_row']) for x in z];b=[int(x['repeat_row']) for x in z]
right.plot([0,82],[0,82],ls=':',color='#404040')
right.scatter(a,b,c=['#b34c18' if i!=j else '#008471' for i,j in zip(a,b)],s=14)
right.set(xlabel='Constraint index in A',ylabel='Constraint index in B',title='Case 297 | first solve')
fig.savefig(out/'solver.png',dpi=126)
