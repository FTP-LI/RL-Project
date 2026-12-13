"""Offline single-signal replacement. Use relative geometry only, no global height or contact in the estimate."""
from analyze_walk_speed_tracking import ROOT,ROLES,read,digest,table
from roll_stand_walk_sequence import Sequence,STATE_FIELDS,ROLL
from roll_landing_latch import RollLandingLatch
import mujoco as mj
import numpy as np
OUT=ROOT/'records/reports/roll-sole-gap'

class Soles:
    def __init__(self,cfg):
        path=ROOT/cfg['model']
        assert digest(path)==cfg['model_sha256']
        self.m=m=mj.MjModel.from_binary_path(str(path))
        self.data=mj.MjData(m)
        self.points=[]
        for side in ('left','right'):
            g=m.geom(f'robot/{side}_foot_collision')
            mesh=m.mesh(g.dataid[0])
            rot=np.empty(9);mj.mju_quat2Mat(rot,g.quat)
            idx=mesh.vertadr[0]
            x=m.mesh_vert[idx:idx+mesh.vertnum[0]].astype(float)
            self.points.append((g.bodyid[0],x@rot.reshape(3,3).T+g.pos,g.id,x))
        self.checked=0
    def measure(self,poses):
        d=self.data
        n=len(poses);z=np.empty((n,2))
        for j,q in enumerate(poses):
            d.qpos[3:]=q[3:]
            d.qpos[:3]=0
            mj.mj_normalizeQuat(self.m,d.qpos)
            mj.mj_kinematics(self.m,d)
            for i,(body,p,_,_) in enumerate(self.points):
                z[j,i]=d.xpos[body,2]+(p@d.xmat[body,6:]).min()
            if self.checked<20:
                mj.mj_fwdPosition(self.m,d)
                pair=[d.geom_xpos[g,2]+(x@d.geom_xmat[g,6:]).min() for _,_,g,x in self.points]
                np.testing.assert_allclose(pair,z[j],atol=1e-8,rtol=0)
                self.checked+=1
        return abs(z[:,0]-z[:,1])
def main():
    cfg=read(ROOT/'configs/experiments/roll_sole_gap.json')
    soles=Soles(cfg)
    node=read(ROOT/'project.json')['goal_execution'][cfg['source']]
    for key in ('protocol','collection'):
        assert digest(ROOT/node[key])==cfg[key+'_sha256']==node[key+'_sha256']
    plan=read(ROOT/node['protocol']);meta=read(ROOT/node['collection'])
    rules=plan['roll_route']
    cases=[];trace=[];counts=[]
    for role in ROLES:
        base=ROOT/plan['record']/role
        seq=Sequence(rules)
        probes={key:RollLandingLatch(rules['roll']['criteria'],896) for key in ('copy',*cfg['methods'])}
        stats=np.zeros((896,4),int)
        for chunk in meta['branches'][role]['chunks']:
            if chunk['last']<550 or chunk['first']>1050:continue
            path=base/chunk['file'];assert digest(path)==chunk['sha256']
            with np.load(path) as f:t={key:f[key] for key in (*STATE_FIELDS,'control','mode','roll_phase','qpos')}
            for i,k in enumerate(t['control']):
                if not 550<=k<=1050:continue
                state={key:t[key][i] for key in STATE_FIELDS}
                if k==600:entered=t['mode'][i]==1
                if k>=600:state['active']=state['active']&entered
                seq.update(k-550,state)
                np.testing.assert_array_equal(seq.phase,t['roll_phase'][i])
                if k<600:continue
                if k==600:np.testing.assert_array_equal(seq.phase==ROLL,entered)
                ref=seq.roll_latch;n=k-600
                visible=entered&((ref.first_ready<0)|(ref.first_ready>=n))
                query=visible&state['active']
                gaps=np.full(896,np.nan)
                gaps[query]=soles.measure(t['qpos'][i,query])
                guess=gaps<=cfg['gap_m']
                obs=state['foot_contact'].all(axis=1)
                stats[query,2*obs[query].astype(int)+guess[query].astype(int)]+=1
                for key,probe in probes.items():
                    frame=dict(state,active=query)
                    if key!='copy':frame['foot_contact']=np.stack([guess,guess],axis=1)
                    if key=='gap_ground':frame['ground_contact']=np.ones_like(state['ground_contact'])
                    probe.advance(frame)
                np.testing.assert_array_equal(ref.first_ready,probes['copy'].first_ready)
                if role==ROLES[0] and query[893]:
                    trace.append(dict(k=int(k),world=893,gap_mm=round(float(gaps[893])*1000,6),real=int(obs[893]),guess=int(guess[893]),
                        original=int(ref.dwell[893]),estimated=int(probes['gap'].dwell[893])))
            print(role,int(k),stats.sum(),flush=True)
        for w in np.flatnonzero(entered):
            tn,fp,fn,tp=stats[w]
            cases.append(dict(role=role,world=w,tn=tn,fp=fp,fn=fn,tp=tp,reference=int(ref.first_ready[w]),
                **{m:int(probes[m].first_ready[w]) for m in cfg['methods']}))
        for method in cfg['methods']:
            a=ref.first_ready[entered];b=probes[method].first_ready[entered]
            assert ((a<0)|(b<=a)).all()
            counts.append(dict(role=role,method=method,same=int(((a==b)&(a>=0)).sum()),early=int(((b>=0)&(b<a)).sum()),
                extra=int(((a<0)&(b>=0)).sum()),absent=int(((a>=0)&(b<0)).sum()),neither=int(((a<0)&(b<0)).sum())))
            print(counts[-1])
    table(OUT/'worlds.csv',cases);table(OUT/'summary.csv',counts);table(OUT/'example.csv',trace)
if __name__=='__main__':main()
