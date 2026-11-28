"""Distinguish the first separated samples from a difference retained through each endpoint."""
import json,sys
import numpy as np
from analyze_getup_neck_order import OUT,read,first
def audit(tag):
    data=read(OUT/f'{tag}-series.json');result={}
    for role,g in data.items():
        result[role]={}
        for w,rows in g.items():
            times=np.array([x['ms'] for x in rows])
            vel=np.array([x['speed'][1]-x['speed'][0] for x in rows])
            left=np.array([x['outward_reduction'] for x in rows])
            loaded=np.all(np.array([x['left_moment'] for x in rows])<0,axis=1)
            def end_run(x,tol):
                sign=np.sign(x[-1])
                if abs(x[-1])<tol:return None
                broken=np.flatnonzero(sign*x<tol)
                i=broken[-1]+1 if len(broken) else 0
                return dict(start_ms=int(times[i]),end_ms=int(times[-1]),sign=int(sign),samples=len(times)-int(i))
            def onset(mask,frames):
                i=first(mask,frames)
                return int(times[i]) if i is not None else None
            result[role][w]=dict(neck_end_run=end_run(vel,.1),left_end_run=end_run(left,.005),
                left_first_both_outward_ms=onset((left>=.005)&loaded,3),
                neck_higher_after60_ms=onset((vel>=.1)&(times>60),3),
                first_left_reduction20ms=onset(left>=.005,10),
                end_neck_speed_gap=float(vel[-1]),end_left_outward_reduction=float(left[-1]),
                cumulative_left_reduction_Nms=float(left.sum()*.002))
    (OUT/f'{tag}-intervals.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    for tag in sys.argv[1:]:audit(tag)

