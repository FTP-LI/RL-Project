"""Keep each admission mask and each world's first-packet difference visible."""
import numpy as np
from analyze_walk_speed_tracking import ROOT,table,read
OUT=ROOT/'records/reports/roll-velocity-delay'
RAW=ROOT/'records/evaluations'/OUT.name
def main():
    tag='selected-first'
    data=read(ROOT/'records/evaluations/online-standing-transfer/protocol.json')
    names={i:n for n,ids in data['seven_command']['groups'].items() for i in ids}
    ready=[];sensed=[]
    for arm in ('baseline-a','baseline-b','extra'):
        src=RAW/arm/tag/'entry'
        ready.append(np.load(src/'boundary.npz')['ready'])
        sensed.append(np.load(src/'input-601.npz')['sensed'])
    a,b,x=ready
    db,dx=[np.max(abs(t-sensed[0]),axis=1) for t in sensed[1:]]
    table(OUT/'pairs.csv',[dict(world=i,command=names[i],baseline_a=int(a[i]),baseline_b=int(b[i]),extra=int(x[i]),
        input_b_max_delta601=db[i],input_extra_max_delta601=dx[i]) for i in range(896)])
    print(int((a^b).sum()),int((x&~(a|b)).sum()),int((~x&a&b).sum()),db.max(),dx.max())
if __name__=='__main__':main()
