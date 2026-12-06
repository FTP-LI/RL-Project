"""Branch the real evaluator after control 69, restoring physical and policy state."""
import copy
import json
from pathlib import Path
import numpy as np
from PIL import Image
from common_walk_forward_phase_snapshot import WalkingSnapshot


class PitchFork:
    def __init__(self,env,output):
        self.env=env
        self.folder=Path(output)/'pitch-fork'
        self.folder.mkdir()
        self.state=None
        self.hashes={}

    def clock(self,horizon):
        for step in range(1,70):
            yield None,step
        for name in ('original-a','original-b','pitch','resume'):
            for step in range(70,horizon+1 if name=='resume' else 90):
                yield name,step

    def begin(self,branch,obs,previous,filtered,stats,trace):
        if self.state is None:
            self.state=WalkingSnapshot(self.env,1024**3)
            self.external=(copy.deepcopy(obs),previous.copy(),filtered.copy(),copy.deepcopy(stats))
            self.lengths={k:len(v) for k,v in trace.items()}
            np.savez_compressed(self.folder/'entry.npz',actor=obs['actor'].detach().cpu().numpy(),
                                previous=previous,filtered=filtered,
                                qpos=self.env.sim.wp_data.qpos.numpy(),qvel=self.env.sim.wp_data.qvel.numpy())
        self.hashes[branch]=self.state.restore()
        for k,v in trace.items():
            del v[self.lengths[k]:]
        (self.folder/'entries.json').write_text(json.dumps(self.hashes,indent=2))
        self.rows={}
        self.frames=[]
        return copy.deepcopy(self.external)

    def record(self,branch,step,trace):
        for k in ('contact','foot_force_world','foot_positions','requested_joint_targets','policy_joint_targets',
                  'joint_positions','joint_velocities','root_quaternion','actions','fell_over','velocity'):
            self.rows.setdefault(k,[]).append(trace[k][-1].copy())
        if step%2==0:
            self.frames.append(np.asarray(Image.fromarray(self.env.render()).resize((400,300))))
        if step==89:
            np.savez_compressed(self.folder/(branch+'.npz'),steps=np.arange(70,90),**self.rows)
            np.savez_compressed(self.folder/(branch+'-frames.npz'),frames=self.frames)
