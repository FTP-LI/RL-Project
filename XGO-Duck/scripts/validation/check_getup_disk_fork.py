"""Compare CPU/GPU state readback in two separate processes at the real reset of the same task."""
import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
import check_nominal_pre_roll_standing_snapshot as base
from getup_disk_fork import save_fork,load_fork

def main(mode):
    root=base.ROOT
    out=root/'records/experiments/getup-disk-fork';out.mkdir(exist_ok=True)
    stage='configs/experiments/getup_planted_ankle_feedback.json'
    plan=base.parent.read(root/stage)
    local=Path.home()/'XGO-Duck/getup-disk-fork';local.mkdir(exist_ok=True)
    path=local/'reset.pt.gz'
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),patch.object(base.feedback,'components',base.isolated_components):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=base.parent.cuda_env(plan)
        try:
            obs,_=env.reset(seed=1257)
            actors=base.parent.load_actors(plan,env.device,lambda:plan['composition']['release_control'])
            actor=actors['getup']
            actor(base.parent.base.shared.td('actor',obs['actor'].clone()))
            ctl=base.Composition(plan,actors,env.device)
            gpu=base.gpu_sample()
            cap=int((gpu['total_mib']*plan['composition']['observer']['gpu_memory_fraction_limit']-gpu['used_mib'])*1024**2)
            fork=base.StandingFork(env,ctl,actor,cap)
            if mode=='save':
                proof=fork.restore()
                digest=save_fork(fork,path)
                base.write(out/'capture.json',dict(proof=proof,sha256=digest,bytes=path.stat().st_size,protocol_sha256=base.sha(root/stage)))
            else:
                receipt=base.read(out/'capture.json')
                assert receipt['protocol_sha256']==base.sha(root/stage)
                env.sim.data.qpos[0,0].add_(.03125)
                ctl.commands.history[0,0,0].add_(.125)
                proof=load_fork(fork,path,receipt['sha256']);assert proof==receipt['proof']
                assert proof['physical']['counters']==[0,0]
                base.write(out/'restored.json',dict(proof=proof,archive_sha256=receipt['sha256'],scope='new process; reset state, prior to trajectory integration'))
            print(mode,proof,flush=True)
        finally:env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['save','restore']);main(p.parse_args().mode)
