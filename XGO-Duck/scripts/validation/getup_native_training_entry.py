"""Persist the native physics, observation memory and generated joint path before its first packet."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from getup_disk_fork import load_fork,save_fork
from getup_release_scene_state import SceneReleaseSnapshot
from getup_release_fork_state import digest,signature
from getup_measured_route_control import MeasuredRise

class Packet:
    def __init__(self,env,previous,fields):
        self.memory=SimpleNamespace(previous=previous.clone())
        self.plant=SceneReleaseSnapshot(env,self.memory,2*1024**3)
        self.fields=fields
        self.expected=digest(signature(fields))
    def restore(self):
        return self.plant.restore()

class TrainingEntry:
    def __init__(self,seed,world,source,protocol):
        self.folder=Path.home()/"XGO-Duck/front-edge-native-entries"/f"{seed}-{world}-{source[:10]}-{protocol[:10]}"
        self.folder.mkdir(parents=True,exist_ok=True)
        self.binary=self.folder/"entry.pt.gz"
        self.note=self.folder/"entry.json"
        self.binding=dict(seed=seed,world=world,source=source,protocol=protocol)
        self.saved=json.loads(self.note.read_bytes()) if self.note.exists() else None
        if self.saved:assert self.saved["binding"]==self.binding

    def capture(self,k,env,state,previous,loads):
        assert self.saved is None and state.advance==0 and state.replay.entry is None
        fields=dict(path=state.path.copy(),preload=state.preload.copy(),loads=loads.copy(),clock=k)
        packet=Packet(env,previous,fields)
        proof=packet.plant.verify()
        h=save_fork(packet,self.binary)
        assert load_fork(packet,self.binary,h)==proof
        for key in fields:np.testing.assert_array_equal(packet.fields[key],fields[key])
        self.saved=dict(binding=self.binding,control=k,sha256=h,physical=proof,controller=packet.expected)
        tmp=self.note.with_suffix(".tmp");tmp.write_text(json.dumps(self.saved,indent=2));tmp.replace(self.note)
        return self.saved

    def restore(self,k,env,config,previous):
        assert self.saved["control"]==k
        packet=Packet(env,previous,{})
        proof=load_fork(packet,self.binary,self.saved["sha256"])
        assert proof==self.saved["physical"] and packet.expected==self.saved["controller"]
        fields=packet.fields;assert fields["clock"]==k
        previous.copy_(packet.memory.previous)
        prev=previous[0].cpu().numpy().copy()
        pose=env.sim.data.qpos[0].cpu().numpy().copy()
        path=np.repeat(pose[None],len(fields["path"]),axis=0)
        path[:,config["addr"]]=fields["path"]
        law=MeasuredRise(config,path,prev);np.testing.assert_array_equal(law.preload,fields["preload"])
        return law,fields["loads"].copy()
