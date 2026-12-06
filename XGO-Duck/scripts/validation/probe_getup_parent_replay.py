"""Repeat only the unchanged controller. Keep solver contact ordering and 2 ms state for right-side failures."""
import sys
from unittest.mock import patch
import numpy as np
import torch
import warp as wp
import run_getup_support_moment as driver
from analyze_getup_release_turn import ROOT,sha

WORLDS=[562,836,297,677]
OUT=ROOT/'records/reports/getup-right-replay'
base=driver.wrench


def hook(env,folder,storage,window):
    ids=torch.tensor(WORLDS,device=env.device)
    def sample(role,k,meter,dt):
        if k not in range(*window):return
        assert abs(dt-.002)<1e-7
        d=env.sim.wp_data;c=d.contact
        n=int(wp.to_torch(d.nacon)[0])
        wid=wp.to_torch(c.worldid)[:n]
        idx=torch.where(torch.isin(wid,ids))[0]
        def contact(field):return wp.to_torch(field)[idx].cpu().numpy()
        storage.setdefault(role,[]).append(dict(control=k,world=contact(c.worldid),pair=contact(c.geom),pos=contact(c.pos),
            address=contact(c.efc_address),qvel=env.sim.data.qvel[ids].clone().cpu().numpy(),
            qpos=env.sim.data.qpos[ids].clone().cpu().numpy(),motor=env.sim.data.ctrl[ids].clone().cpu().numpy()))
    return sample


def save(folder,storage,ledger,window):
    for role,rows in storage.items():
        np.testing.assert_array_equal([r['control'] for r in rows],np.repeat(np.arange(*window),10))
        data={k:np.stack([r[k] for r in rows]) for k in ('qpos','qvel','motor')}
        data.update({k:np.concatenate([r[k] for r in rows]) for k in ('world','pair','pos','address')})
        path=folder/role/'solver-order.npz'
        np.savez_compressed(path,**data,ends=np.cumsum([len(r['world']) for r in rows]),world_ids=WORLDS)
        ledger['branches'][role]['solver_order_sha256']=sha(path)


if __name__=='__main__':
    with patch.multiple(base,hook=hook,save=save):
        for action in sys.argv[1:]:
            driver.main('probe',action,family='getup_right_replay',out=OUT,probe_end=121,wrench_window=(100,121))
