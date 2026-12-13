"""Summarize one-step actuator sensitivity. Keep each snapshot and each time bin separate."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
stage="roll-pitch-response"
out=root/"records/reports"/stage
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,table):
    with p.open("w",encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]),lineterminator="\n")
        w.writeheader();w.writerows(table)
def main():
    result={};groups=[];cases=[]
    for role,world in [("selected-first",649),("selected-repeat",850)]:
        folder=root/'records/evaluations'/stage/'motor'/'original-b'/role/'entry'
        check=read(folder/"sample.json")
        assert sha(folder/"response.npz")==check["sha256"]
        src=read(folder/'start.json')
        assert src['source']==read(root/'configs/experiments/roll_boundary_77.json')['snapshots']['walk_speed_route/'+role]
        result[role]=dict(**check,snapshot=src['source'])
        with np.load(folder/'response.npz') as z:
            x=z['data'];m=z['entered']
        assert x.shape==(60,896,10) and m.sum()==892
        assert np.isfinite(x).all()
        for i in range(12):
            v=x[5*i:5*i+5,m]
            target,pos,vel,s,so,u,uo,t,to,lim=v.transpose(2,0,1)
            groups.append(dict(role=role,k=621+i,n=int(u.size),position_error=np.median(abs(target-pos)),smooth_changed=int(np.sum(so!=s)),voltage_changed=int(np.sum(u!=uo)),torque_changed=int(np.sum(t!=to)),at_max=int(np.sum(np.isclose(abs(u),lim,atol=1e-6))),max_change=float(abs(t-to).max()),mean_change=float(abs(t-to).mean())))
        for i,row in enumerate(x[:,world]):
            cases.append(dict(role=role,world=world,k=621+i//5,begin_ms=400+4*i,**dict(zip(check["columns"],row))))
        for a,b in [(621,623),(624,627),(628,632)]:
            rows=[v for v in groups if v["role"]==role and a<=v["k"]<=b]
            print(role,a,b,{k:sum(r[k] for r in rows) for k in ("n","smooth_changed","voltage_changed","torque_changed","at_max")})
    write(out/"response.csv",groups);write(out/"examples.csv",cases)
    (out/"sources.json").write_bytes((json.dumps(result,indent=2)+'\n').encode())
if __name__=="__main__":main()
