"""Check both actual route clips, each selected online path, and the indexed motor targets."""
import csv
import json
import numpy as np
from unittest.mock import patch
import archive_neck_contact_full_route as archive
import run_measured_rise_full_route as stage

def main():
    with patch.multiple(archive,trial=stage,REPORT=stage.REPORT):archive.main()
    dev=stage.dev;node=dev.read(dev.PROJECT)["goal_execution"][stage.KEY]
    cfg=dev.read(stage.PLAN,node["protocol_sha256"]);source=dev.ROOT/cfg["record"]
    raw=dev.read(dev.ROOT/node["collection"],node["collection_sha256"])
    commands={w:c for c,worlds in cfg["seven_command"]["groups"].items() for w in worlds}
    rows=[]
    admissions=[]
    for role,branch in raw["branches"].items():
        folder=source/role;src=folder/"pivot-journal"
        for n in ("measured-entry.npz","measured-selection.json","measured-targets.npz"):
            assert dev.sha(src/n)==branch[n]
        selected=dev.read(src/"measured-selection.json")
        with np.load(src/"measured-entry.npz") as z:
            worlds=z["worlds"];poses=z["qpos"];loads=z["loads"]
        assert set(worlds)=={r["world"] for r in selected}
        with np.load(src/"measured-targets.npz") as z:
            k,w,targets=z["control"],z["world"],z["target"]
        with np.load(folder/"pre-roll-standing.npz") as z:
            actual=z["actual_target"][k-100,w]
        np.testing.assert_allclose(targets,actual,rtol=0,atol=2e-5)
        with np.load(folder/"trace-0501-0600.npz") as z:
            roll=(z["mode"][-1]==1)&(z["roll_phase"][-1]==1)
        admitted=set(branch["command_entry_worlds"])
        roll_worlds=set(np.flatnonzero(roll).tolist())
        assert admitted <= roll_worlds
        for name,group in cfg["seven_command"]["groups"].items():
            assigned=set(group)
            before=len(assigned-roll_worlds)
            after=len((assigned & roll_worlds)-admitted)
            count=len(assigned & admitted)
            assert before+after+count==128 and count==branch["command_admission"][name]
            admissions.append(dict(role=role,command=name,assigned=128,missed_before_roll=before,
                rolled_without_command_entry=after,entered_command=count,needed_at_entry=max(0,122-count)))
        for case in sorted(selected,key=lambda r:r["world"]):
            world=case["world"];i=np.flatnonzero(worlds==world).item()
            if case["status"]=="planned":
                p=src/f"measured-path-{world}.npz";assert dev.sha(p)==case["path_sha256"]
                with np.load(p) as z:np.testing.assert_allclose(z["planned_qpos"][0],poses[i],atol=1e-7,rtol=0)
            assert np.any(w==world)==(case["status"]=="planned")
            rows.append(dict(role=role,world=world,command=commands[world],status=case["status"],
                head_bw=loads[i,0],left_bw=loads[i,1],right_bw=loads[i,2],sent_controls=int((w==world).sum()),
                entered_roll_at_600=int(roll[world]),admitted_at_1125=int(world in admitted)))
    archive.csv_table(stage.REPORT/"live-entry-outcomes.csv",rows)
    archive.csv_table(stage.REPORT/"admission-losses.csv",admissions)
    print("Verified measured entry cases",len(rows),flush=True)

if __name__=="__main__":main()
