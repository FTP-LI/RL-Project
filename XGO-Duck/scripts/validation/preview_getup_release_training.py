"""Measure the approved intervention in a fresh on-policy 3,072-world PPO sampler before optimization."""
import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from run_nominal_low_friction_support_ppo import config,ROOT
from getup_early_support_ppo_interface import SupportCriticObservations
from selective_friction_guard import resolve_foot_geometry_ids
from standup_metrics import classify_release,projected_gravity
from check_getup_35_transfer import checked

OUT=ROOT/'records/experiments/getup-release-training-preview'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['getup-paired-route','getup-planted-pivot','getup-pivot-stand-entry'],required=True)
    stage=parser.parse_args().stage
    reports=ROOT/'records/reports'/stage
    gate=json.loads((reports/'verification.json').read_bytes())
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][stage.replace('-','_')]
    scored=json.loads(checked(ROOT/node['result'],node['result_sha256']).read_bytes())
    assert scored['eligible'] and gate['collection']==node['collection_sha256'] and len(gate['recovered'])>=2 and gate['maintained']
    assert gate['eligible'], 'Full recovery gate must pass before the stochastic training preview.'
    cfg=json.loads((ROOT/'configs/experiments/nominal_low_friction_supine_transfer_pair.json').read_bytes())
    decision=json.loads((reports/'decision.json').read_bytes())['setting']
    entry=json.loads((ROOT/'records/reports/getup-release-velocity/training-parent.json').read_bytes())
    parent=checked(ROOT/'records/experiments'/entry['run']/'model-final.pt',entry['checkpoint_sha256'])
    seed=7409;cfg['environment']['seed']=seed
    exp,_=config(cfg);assert exp.env.scene.num_envs==3072
    out=OUT/stage if stage=='getup-pivot-stand-entry' else OUT
    out.mkdir(exist_ok=True,parents=True);start=perf_counter()
    env=ManagerBasedRlEnv(cfg=exp.env,device='cuda:0',render_mode=None)
    try:
        state=torch.load(parent,weights_only=True,map_location='cpu')
        from rsl_rl.models import MLPModel
        from getup_value_bootstrap import td
        model=MLPModel(td('actor',torch.zeros(1,61)),{'actor':['actor']},'actor',14,
            hidden_dims=(512,256,128),activation='elu',obs_normalization=True,
            distribution_cfg=dict(class_name='GaussianDistribution',init_std=.1,std_type='scalar'))
        model.load_state_dict(state['actor_state_dict'],strict=True);model.to(env.device).eval()
        foot=list(resolve_foot_geometry_ids(env.sim.mj_model))
        obs,_=env.reset(seed=seed);torch.manual_seed(seed)
        features=SupportCriticObservations(env,cfg['release_age'],cfg['alignment'])
        obs=features.before_action(obs);env.step=features.step_wrapper(env.step)
        friction=env.sim.model.geom_friction[:,foot,0]
        torch.testing.assert_close(friction,torch.full_like(friction,.8),rtol=0,atol=0)
        with torch.no_grad():
            for k in range(104):
                assert env.common_step_counter==k
                if k==100:
                    q=env.sim.data.qpos[:,3:7].cpu().numpy()
                    poses=np.array(classify_release(projected_gravity(q),cfg['alignment']))
                action=model(obs,stochastic_output=True)
                if k==103:
                    x=obs['actor'].cpu().numpy();mean=model.output_mean.cpu().numpy()
                    target=np.array(decision['target_raw']);velocity=np.array(decision['velocity_center'])
                    select=(poses=='supine')&(np.linalg.norm(mean-target,axis=1)>decision['threshold'])
                    select &= np.linalg.norm(x[:,20:34]-velocity,axis=1)>decision['velocity_threshold']
                    sampled=action.cpu().numpy()
                    np.savez_compressed(out/'training-inputs.npz',observations=x,mean=mean,actions=sampled,actual_pose=poses,eligible=select)
                obs,_,done,truncated,_=env.step(action)
                assert not (done|truncated).any()
                if k%25==0:print('Training sampler',k,'/ 104',flush=True)
        result=dict(admitted_stage=stage,admission_collection=gate['collection'],seed=seed,worlds=env.num_envs,controls=104,actual_supine=int(sum(poses=='supine')),
            eligible=int(select.sum()),target_rms_rad=float(np.sqrt(np.mean((mean[select]-target)**2))) if select.any() else None,
            stochastic_rms_rad=float(np.sqrt(np.mean((sampled-mean)**2))),seconds=perf_counter()-start,
            checkpoint_sha256=entry['checkpoint_sha256'],updates=0,hardware_io=False)
        result.update(gate_stage=stage,gate_collection_sha256=node['collection_sha256'],scope='supine release intervention exposure only')
        (out/'exposure.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
    finally:env.close()


if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
