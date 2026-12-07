from pathlib import Path
import csv, json, hashlib, shutil
import numpy as np

root=Path.cwd()
stage="measured-rise-live-planning-route"
raw=root/"records/evaluations"/stage
out=root/"records/reports"/stage
def read(p):
    return json.loads(p.read_bytes())
def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()
ledger=read(raw/"collection.json")
cfg=read(raw/"protocol.json")
assert digest(raw/"protocol.json")==ledger["protocol_sha256"]
assert not ledger["hardware_io"] and not ledger["learning_updates"] and not ledger["reserved_seed_used"]
first=ledger["branches"]["selected-first"]
repeat=ledger["branches"]["selected-repeat"]
assert first["controls"]==1125 and not repeat.get("command_admission")
chunk=next(c for c in first["chunks"] if c["last"]==600)
p=raw/"selected-first"/chunk["file"]
assert digest(p)==chunk["sha256"]
with np.load(p) as z:
    entered_roll=set(np.flatnonzero((z["mode"][-1]==1)&(z["roll_phase"][-1]==1)))
admitted=set(first["command_entry_worlds"])
assert admitted<=entered_roll
rows=[]
for command,ids in cfg["seven_command"]["groups"].items():
    assigned=set(ids)
    n=len(assigned & admitted)
    missed=len(assigned-entered_roll)
    after=len((assigned & entered_roll)-admitted)
    assert n==first["command_admission"][command] and n+missed+after==128
    rows.append(dict(command=command,entered_command=n,missed_before_roll=missed,rolled_without_command=after,short_by=max(0,122-n)))
with (out/"first-release-admission.csv").open("w",newline="") as stream:
    w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
clip=raw/"selected-first"/first["video"]["file"];assert digest(clip)==first["video"]["sha256"]
shutil.copyfile(clip,out/"selected-first.mp4")
info=dict(status=ledger["status"],reason=ledger["reason"],collection_sha256=digest(raw/"collection.json"),
    seed=cfg["environment"]["seed"],hardware_io=ledger["hardware_io"],learning_updates=ledger["learning_updates"],
    reserved_seed_used=ledger["reserved_seed_used"],first_control=first["controls"],second_last_recorded_control=repeat["controls"],
    first_entered_roll=len(entered_roll),first_admitted_command=len(admitted),first_video_sha256=digest(clip),
    first_video_frames=first["video"]["frames"])
(out/"interruption.json").write_text(json.dumps(info,indent=2))
print(info)
print([r for r in rows if r["short_by"]])
