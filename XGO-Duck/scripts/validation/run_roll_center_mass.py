"""Check an ideal point mass at the trunk center of mass in the accepted simulated roll."""
import fcntl, time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch,numpy as np
from run_roll_boundary_77 import ROOT,read,dump,digest,base

from mjlab.managers.event_manager import RecomputeLevel,_DERIVED_FIELDS
from run_nominal_roll_support_transfer import layout
replay=base.replay
cmp=base.cmp
STAGE='roll-center-mass'
SPEC=ROOT/'configs/experiments/roll_center_mass.json'
OUT=ROOT/'records/evaluations'/STAGE
class ForkReached(Exception):pass
def main():
    goals=read(ROOT/'project.json')['goal_execution']
    assert digest(SPEC)==goals['roll_center_mass']['protocol_sha256']
    cfg=read(SPEC)
    for p,h in cfg['files'].items():assert digest(ROOT/p)==h,p
    node=goals[cfg['source']]
    plan,ledger=[base.route.read(ROOT/node[n],node[n+'_sha256']) for n in ('protocol','collection')]
    role='selected-first'
    assert ledger['branches'][role]['full_snapshot_sha256']==cfg['snapshot']
    assert cfg['arms'][:2]==['original-a','original-b']
    assert not cfg['learning_updates'] and not cfg['hardware_io']
    assert plan['neck_test']['first']==627
    assert plan['walking']['joint_names'][7]=='head_yaw'
    OUT.mkdir(parents=True,exist_ok=False)
    with base.setup(plan) as (env,actors):
        hold={};prefix=[]
        orig=cmp.Composition.observe_roll
        class Clock(replay.SolverClock):
            def __init__(self,*args):
                super().__init__(*args);hold['clock']=self
        def stop(self,k,f):
            orig(self,k,f)
            if 601<=k<=608:
                prefix.append(tuple(f[n].copy() for n in ('qpos','head_contact')))
            if k==608:
                hold['ctl']=self;hold['f']=f
                raise ForkReached()
        try:
            with patch.object(base,'RAW',OUT/'prefix'),patch.object(replay,'SolverClock',Clock),patch.object(cmp.Composition,'observe_roll',stop):
                base.trial(env,actors,plan,ledger,cfg,role,'entry')
        except ForkReached:hold['clock'].select(1)
        ctl=hold['ctl'];begin=hold['f']
        assert len(prefix)==8 and env.common_step_counter==608 and ctl.roll_route.roll_latch.step==8
        chunk=next(v for v in ledger['branches'][role]['chunks'] if v['last']==600)
        path=ROOT/plan['record']/role/chunk['file']
        assert digest(path)==chunk['sha256']
        with np.load(path) as log:
            heading=log['qpos'][-1,:,3:7].copy();start_head=log['head_contact'][-1].copy()
        # Materialize the broadcast model tensors before changing mass or recalculating derived fields.
        needed=('body_mass',)+_DERIVED_FIELDS[RecomputeLevel.set_const]
        env.sim.expand_model_fields(tuple(x for x in needed if x not in env.sim.expanded_fields))
        assert env.sim.model.body_mass.stride(0)>0
        fork=base.make_fork(env,ctl,actors,plan)
        record=dict(physical=fork.plant.verify(),controller_sha256=fork.expected)
        dump(OUT/'fork.json',record)
        print('FORK',record,flush=True)
        robot=env.scene['robot']
        joints,_=robot.find_joints(plan['walking']['joint_names'],preserve_order=True)
        feet,_=robot.find_sites(('left_foot','right_foot'),preserve_order=True)
        head=robot.find_bodies('jaw_soft')[0][0]
        bounds=np.array(plan['environment']['joint_limits'])
        tol=np.deg2rad(plan['roll_route']['roll']['actual_joint_limit_tolerance_deg'])
        term=env.action_manager.get_term('joint_pos')
        process=term.process_actions
        actuator,_=layout(env,plan['walking']['joint_names'])
        active=ctl.roll_entry.copy()
        mask=active & begin['active'] & (ctl.roll_route.phase==cmp.ROLL) & ~np.any([x[1] for x in prefix],axis=0) & ~start_head
        assert mask.sum()>=812 and mask.sum()>=.95*active.sum()
        friction=env.sim.model.geom_friction
        saved_mu=friction.clone()
        np.testing.assert_allclose(base.cpu(saved_mu[:,[12,30],0]),.8,atol=1e-6)
        vin=actuator.vin_tensor;voltage=vin.clone()
        np.testing.assert_allclose(base.cpu(vin),7.7,atol=1e-6)
        rule=plan['neck_test'];neck=plan['walking']['joint_names'].index('neck_pitch')
        np.savez(OUT/'prefix.npz',eligible=mask,entry=active,heading=heading,qpos=begin['qpos'],qvel=begin['qvel'])
        mid=env.sim.mj_model.body('robot/trunk_base').id
        mm=env.sim.model
        mass=mm.body_mass
        prior_mass=mass.clone()
        ideal=float(env.sim.mj_model.body_mass.sum())
        assert mid==2 and abs(ideal-.79778867)<1e-5
        assert abs(float(mass.reshape(-1,17)[0].sum())-ideal)<1e-5
        for arm in cfg['arms']:
            out=OUT/arm;out.mkdir()
            # Place a point mass at the trunk COM. No lever arm, so no additional rotational inertia there.
            add=ideal*cfg['fraction'] if arm=='payload' else 0.
            # Refresh model constants on the same scene, then discard the workspace left by set_const.
            # The snapshot also contains model values. Reapply only the derived fields plus the one mass.
            assert fork.restore()==record
            assert torch.equal(mass,prior_mass)
            mass.reshape(-1,17)[:,mid]+=add
            env.sim.recompute_constants(RecomputeLevel.set_const)
            derived={field:getattr(mm,field).clone() for field in needed if getattr(mm,field) is not None}
            assert fork.restore()==record
            for field,val in derived.items():
                if not torch.equal(getattr(mm,field),val):getattr(mm,field).copy_(val)
                assert torch.equal(getattr(mm,field),val)

            expected=prior_mass.clone().reshape(-1,17)
            expected[:,mid]+=add
            assert torch.equal(expected,mass.reshape(-1,17))
            total=base.cpu(mm.body_subtreemass).reshape(-1,17)[:,mid]
            np.testing.assert_allclose(total,ideal+add,atol=2e-6,rtol=0.)
            np.savez(out/'mass.npz',initial=base.cpu(prior_mass),measured=base.cpu(mass),total=total,
                inertia=base.cpu(mm.body_inertia),inverse=base.cpu(mm.dof_invweight0),added=add)
            print('MASS',arm,ideal,add,float(total[0]),flush=True)
            np.testing.assert_array_equal(base.cpu(env.sim.data.qpos),begin['qpos'])
            np.testing.assert_array_equal(base.cpu(env.sim.data.qvel),begin['qvel'])
            assert torch.equal(vin,voltage) and torch.equal(friction,saved_mu)
            assert torch.equal(friction,saved_mu)
            print('RESTORED',arm,int(active.sum()),flush=True)
            endpoint=replay.EndpointReadback(env,out);endpoint.rows=[None]*609
            clock=replay.SolverClock(env,out,plan);clock.select(4)
            alive=begin['active'].copy();trace=[];tic=time.monotonic()
            def apply(raw):
                process(raw);ctl.apply(term,previous,k,action)
                if rule['first']<=k<rule['stop']:
                    m=torch.as_tensor(action.mode==cmp.ROLLING,device=env.device)
                    dest=(term._processed_actions[m,neck]+rule['offset_rad']).clamp(*bounds[neck])
                    for name in ('requested_target','projected_destination','previous_target','_processed_actions'):
                        getattr(term,name)[m,neck]=dest
            def reset(*a,**kw):raise RuntimeError('unexpected reset')
            status='complete'
            try:
                with patch.object(term,'process_actions',apply),patch.object(env.sim,'step',clock.step),patch.object(cmp,'check_state',replay.recording_guard(out/'protected')),patch.object(env,'_reset_idx',reset):
                    for k in range(608,815):
                        if k==660:clock.select(2)
                        previous=term.previous_target.clone()
                        action=ctl.action(k,env.obs_buf['actor'].clone(),previous)
                        if k==608:
                            np.savez(out/'first.npz',actor=action.actor_input,raw=base.cpu(action.raw),prior=base.cpu(previous),velocity=base.cpu(env.sim.data.qvel))
                        _,_,done,timeout,_=env.step(action.raw)
                        assert not timeout.any() and env.common_step_counter==k+1 and env._sim_step_counter==5*(k+1)
                        alive &= ~base.cpu(done)
                        endpoint.capture();assert not endpoint.first_mismatches
                        f=replay.capture(env,endpoint,alive,joints,head,feet,bounds,tol)
                        assert np.isfinite(f['qpos']).all() and np.isfinite(f['qvel']).all()
                        try:ctl.observe_roll(k+1,f)
                        except AssertionError:
                            if not list((out/'protected').glob('head-protection-*.npz')):raise
                            status='guarded';break
                        ctl.observe_base_stand(k+1,f)
                        latch=ctl.roll_route.roll_latch
                        supply=base.cpu(actuator._bam_model.actuator.vin)
                        trace.append((k+1,f['qpos'],f['foot_contact'],f['head_penetration_m'],latch.dwell.copy(),latch.finished.copy(),ctl.roll_route.stand_at.copy(),supply.reshape(896,-1).mean(1)))
                        if k in (624,645,699,754,814):
                            print('PAYLOAD',arm,k+1,int(latch.finished.sum()),int((ctl.roll_route.stand_at>=0).sum()),round(time.monotonic()-tic,2),flush=True)
                        assert time.monotonic()-tic<plan['composition']['observer']['sampling_wall_seconds']
            finally:
                clock.select(1);vin.copy_(voltage);friction.copy_(saved_mu)
            np.savez_compressed(out/'response.npz',**dict(zip(('k','qpos','feet','depth','dwell','early','landing','supply'),map(np.stack,zip(*trace)))))
            dump(out/'receipt.json',dict(snapshot=record,status=status,solver=clock.executed,files={f.name:digest(f) for f in out.rglob('*.npz')}))
            print('VERIFIED',arm,status,clock.executed,flush=True)
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
