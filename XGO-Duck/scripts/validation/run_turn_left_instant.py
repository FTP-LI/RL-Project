"""Change only the dwell on the left-yaw feedback cap from 25 to 1. No changes to actor, frames or score."""
from pathlib import Path
import fcntl
from unittest.mock import patch
import torch,numpy as np
import run_walk_speed_tracking as engine
import score_walk_speed_tracking as scoring
from run_walk_speed_retest import passes
from analyze_walk_speed_tracking import ROOT,ROLES,NAMES,dump,digest,read

KEY="turn_left_instant"
spec=ROOT/"configs/experiments/turn_left_instant.json"
out=ROOT/"records/reports/turn-left-instant"
origin=out.parent/"walk-speed-retest"
old=engine.inputs

def limited(plan,settings):
    class Limited(old(plan,settings)):
        def advance(self,k,sensed):
            x,b=super().advance(k,sensed)
            if k<1175:return x,b
            # The existing gyro feedback is retained. Limit upon the first high sample after the unchanged opening second.
            ids=plan["seven_command"]["groups"]["turn-left"]
            if k==1175:self.high=torch.zeros(len(ids),device=x.device,dtype=torch.int32)
            left=x[ids,50]
            strong=(self.mode[ids]==engine.cmp.COMMAND)&(left>.8)
            self.high=torch.where(strong,self.high+1,0)
            mask=self.high>=1
            before=left.clone()
            x[ids,50]=torch.where(mask,.8,left)
            journal.append(torch.stack((before,x[ids,50]),dim=1))
            return x,b
    return Limited

journal=[]
def main():
    g=read(ROOT/'project.json')['goal_execution']
    assert digest(spec)==g[KEY]["protocol_sha256"]
    cfg=read(spec)
    assert cfg['code']==digest(Path(__file__)) and not cfg['hardware_io'] and not cfg['learning_updates']
    assert digest(origin/'decision.json')==cfg["reference"]
    previous=read(origin/"decision.json")
    a=g["walk_speed_route"]
    plan,ledger=[engine.route.read(ROOT/a[n],a[n+"_sha256"]) for n in ("protocol","collection")]
    standard,_=engine.sources()
    plan=dict(plan,forward_input_route=standard['forward_input_route']);plan.pop("speed_trial",None)
    release=ROOT/"records/evaluations/roll-stance-amplitude/candidate-a"
    totals={}
    with engine.setup(plan) as (env,actors),patch.object(engine,"RAW",release),patch.object(scoring,"RAW",release),patch.object(engine,"inputs",limited):
        for role in ROLES:
            ref=[]
            for arm in ("original-a","original-b","combined"):
                p=release/role/arm/"result.json"
                assert digest(p)==previous["results"][role][arm]["sha256"]
                ref.append(read(p))
            assert digest(release/role/"entry/command-entry.pt")==cfg['snapshots'][role]
            name='instant-cap';folder=release/role/name
            journal.clear()
            if not (folder/'receipt.json').exists():
                print("BEGIN",role,name,flush=True)
                engine.trial(env,actors,plan,ledger,cfg,role,name)
                data=torch.stack(journal).cpu().numpy()
                assert data.shape==(950,128,2)
                np.savez_compressed(folder/'turn.npz',request=data[:,:,0],actual=data[:,:,1])
            if not (folder/'result.json').exists():scoring.audit(plan,ledger,role,name)
            record=read(folder/'result.json')
            assert record['snapshot_sha256']==cfg['snapshots'][role]
            with np.load(folder/'turn.npz') as z:
                demand=z['request'];actual=z['actual']
            left=plan['seven_command']['groups']['turn-left']
            t=np.concatenate([np.load(p)['actor_axes'][:,left,2] for p in sorted(folder.glob("trace-*.npz"))])
            np.testing.assert_array_equal(t[50:],actual)
            duration=np.zeros(len(left),int)
            for before,after in zip(demand,actual):
                duration=np.where(before>.8,duration+1,0)
                np.testing.assert_array_equal(after,np.where(duration>=1,np.float32(.8),before))
            changed=np.flatnonzero((actual!=demand).any(0));affected=[left[i] for i in changed]
            ok=passes(ref[:2]+[record],NAMES)
            scores=record['commands']['turn-left']['original_command_score']['episode_scores']
            sample=next((v for v in scores if v['world']==325),None)
            if role==ROLES[0]:ok=ok and 325 in affected and sample['success']
            np.savez_compressed(out/(role+".npz"),ids=left,request=demand,actual=actual)
            totals[role]=dict(passed=bool(ok),affected=affected,world325=sample,complete=record["complete"],groups={n:v["complete"] for n,v in record["commands"].items()},sha256=digest(folder/'result.json'))
            dump(out/'cap-progress.json',totals)
            print("SCORED",role,totals[role],flush=True)
            if not ok:break
    dump(out/'cap-decision.json',dict(results=totals,passed=len(totals)==2 and all(t["passed"] for t in totals.values())))
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
