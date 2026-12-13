"""Compare the 801 yaw gate with the two unchanged controls; all original 1000 controls count."""
from analyze_walk_speed_tracking import ROOT,OUT,RAW,CFG,read,digest,table
import numpy as np
def main():
    rows=[];frames=[]
    for arm in ["original-a","original-b","forward-014","forward-0135"]:
        folder=RAW/"selected-repeat"/arm
        if not (folder/"result.json").is_file():continue
        rec=read(folder/"receipt.json")
        seen=[]
        for path in sorted(folder.glob("trace-*.npz")):
            assert digest(path)==rec["files"][path.name]
            with np.load(path) as z:
                seen.append(np.column_stack([z['actor_axes'][:,801,0],z['velocity'][:,801,0],z['angular_velocity'][:,801,2]]))
        x,v,w=np.concatenate(seen).astype(float).T;assert len(x)==1000
        epi,=[r for r in read(folder/"result.json")["commands"]["forward"]["original_command_score"]["episode_scores"] if r["world"]==801]
        assert abs(abs(w).mean()-epi["yaw_error"])<1e-7
        for start,end in [(0,200),(200,250),(250,1000),(0,1000)]:
            s=slice(start,end)
            rows.append(dict(arm=arm,world=801,from_s=start/50,to_s=end/50,mean_forward=v[s].mean(),mean_abs_yaw=abs(w[s]).mean(),
                mean_signed_yaw=w[s].mean(),yaw_pass=int(epi["yaw_error"]<=.2) if end-start==1000 else ""))
        for k in range(len(w)):frames.append(dict(arm=arm,world=801,action=k+1125,elapsed_s=(k+1)/50,actor_forward=x[k],forward=v[k],yaw=w[k]))
    table(OUT/"yaw-801.csv",rows);table(OUT/"yaw-801-trace.csv",frames)
if __name__=="__main__":main()
