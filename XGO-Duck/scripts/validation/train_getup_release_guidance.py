"""Matched PPO continuation of the retained supine checkpoint, with one measured release target."""
import argparse
import fcntl
import hashlib
import json
import sys
import subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from run_nominal_low_friction_support_ppo import ROOT,config
import run_nominal_supine_upright_band as native
import run_getup_supine_training as rollout
from getup_first_transfer_reward import FirstTransferSampler,first_transfer_rate
from check_getup_35_transfer import checked

REPORT=ROOT/'records/reports/getup-release-guidance'
STAGE='getup-pivot-stand-entry'
PREVIEW=ROOT/'records/experiments/getup-release-training-preview'/STAGE


def read(path):
    return json.loads(path.read_bytes())


def put(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False))


def train(role):
    spec=read(REPORT/'protocol.json');seed=spec['seed']
    gate=read(ROOT/'records/reports'/STAGE/'verification.json')
    evidence=read(PREVIEW/'exposure.json')
    assert gate['eligible'] and gate['collection']==spec['collection']==evidence['admission_collection']
    assert evidence['eligible']>0
    plan=read(ROOT/'configs/experiments/nominal_low_friction_supine_transfer_pair.json')
    decision=read(ROOT/'records/reports'/STAGE/'decision.json')['setting']
    parent=read(ROOT/'records/reports/getup-release-velocity/training-parent.json')
    warm_file=checked(ROOT/'records/experiments'/parent['run']/'model-final.pt',parent['checkpoint_sha256'])
    run_id=spec['runs'][role];record=ROOT/'records/experiments'/run_id
    p=dict(plan['environment'],seed=seed,arm=role,run_id=run_id,training_updates=spec['updates'])
    cfg,display=config(dict(plan,environment=p))
    _,_,metadata=native.prepare(p)
    cfg.env.rewards['continued_first_transfer']=RewardTermCfg(func=first_transfer_rate,weight=1.,params={'enabled':True})
    with np.load(checked(PREVIEW/'training-inputs.npz',spec['inputs_sha256'])) as z:
        demonstrations=z['observations'][z['eligible']].copy()
    assert len(demonstrations)==evidence['eligible']
    def ready(_p,out,_scene):
        env=ManagerBasedRlEnv(cfg=cfg.env,device='cuda:0',render_mode=None)
        try:
            obs,_=env.reset(seed=seed)
            features=native.SupportCriticObservations(env,plan['release_age'],plan['alignment'])
            actor,critic=native.networks(76,p,env.device)
            warm=torch.load(warm_file,map_location='cpu',weights_only=True)
            actor.load_state_dict(warm['actor_state_dict'],strict=True);critic.load_state_dict(warm['critic_state_dict'],strict=True)
            with np.load(ROOT/plan['replay']) as z:
                anchors=z['anchors'].copy();replay=z['retention'].copy()
            def parent_action(x):
                with torch.no_grad():return actor(native.td('actor',torch.from_numpy(x).to(env.device))).cpu().numpy()
            learner=native.AdaptiveGetupPPO(actor,critic,warm['critic_optimizer_state_dict'],p['learner'],
                anchor_inputs=anchors,anchor_targets=parent_action(anchors),anchor_cells=read(ROOT/p['anchor_cells']),
                anchor_weight=p['anchor_weight'],anchor_seed=p['anchor_seed'],focus_weight=p['focus_weight'],
                retention_replay=(replay,parent_action(replay),read(ROOT/p['retention_cells'])),
                retention_weight=p['retention_weight'],retention_seed=p['retention_seed'],
                retention_samples_per_cell=p['retention_samples_per_cell'],adaptive_settings=plan['adaptive_settings'],
                reward_scale=p['reward_scale'],check_active=check,replay_limits=plan['limits_rad'],step_scales=plan['step_scales'])
            learner.actor_optimizer.load_state_dict(warm['actor_optimizer_state_dict'])
            native.exact(warm['critic_optimizer_state_dict'],learner.critic_optimizer.state_dict())
            native.exact(warm['actor_optimizer_state_dict'],learner.actor_optimizer.state_dict())
            layer,legs=native.restrict_actor_to_leg_output(actor,plan['joint_order'])
            for parameter in (layer.weight,layer.bias):
                for key in ('exp_avg','exp_avg_sq'):assert not learner.actor_optimizer.state[parameter][key][~legs].any()
            samples=torch.from_numpy(demonstrations).to(env.device)
            target=torch.tensor(decision['target_raw'],device=env.device,dtype=samples.dtype)
            original_loss=learner.adaptive_loss
            def guided_loss(sigma):
                loss=original_loss(sigma)
                if role=='candidate':
                    # Supervise only the ten leg outputs on previously exposed supine observations.
                    errors=actor(native.td('actor',samples))[:,legs]-target[legs]
                    loss=loss+spec['guidance_multiplier']*errors.square().mean()/(2*sigma*sigma)
                return loss
            learner.adaptive_loss=guided_loss
            state=features.before_action(obs);env.step=features.step_wrapper(env.step)
            env._first_transfer_sampler=FirstTransferSampler(env,**plan['term'])
            with torch.no_grad():receipt=native.initial_signature(env,state,learner,critic(state))
            put(out/'matched-state.json',receipt)
            native.save_checkpoint(out/'model-init.pt',learner,env,0)
            put(out/'display.json',display)
            return env,state,learner,metadata
        except BaseException:
            env.close();raise
    def matched(out,_):
        current=read(out/'matched-state.json')
        if role=='candidate':
            reference=read(ROOT/'records/experiments'/spec['runs']['control']/'matched-state.json')
            assert current==reference,[k for k in current if current[k]!=reference[k]]
    def check():
        assert torch.cuda.is_available() and not (REPORT/'STOP').exists()
    limit=plan['limit']
    assert p['training_updates']*limit['rollout_controls']==limit['controls']
    torch.set_num_threads(4);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    with patch.object(rollout,'initialize',ready),patch.object(rollout,'check_matched_start',matched):
        receipt=rollout.train(p,record,ROOT/plan['cpu_scene'],None,hashlib.sha256((REPORT/'protocol.json').read_bytes()).hexdigest(),limit,check)
    assert receipt['completed_updates']==spec['updates'] and receipt['status']=='collected-review-required'
    put(REPORT/(role+'.json'),dict(run_id=run_id,updates=receipt['completed_updates'],controls=receipt['controls'],
        record=str(record.relative_to(ROOT)),checkpoint_sha256=native.sha(record/'model-final.pt'),
        onnx_sha256=native.sha(ROOT/'artifacts'/run_id/'policy.onnx')))
    print(role,'completed',receipt['completed_updates'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('roles',nargs='+',choices=['control','candidate'])
    arms=parser.parse_args().roles
    if len(arms)>1:
        for role in arms:subprocess.run([sys.executable,'-u',__file__,role],check=True)
    else:
        with (Path.home()/'XGO-Duck/training.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);train(arms[0])
