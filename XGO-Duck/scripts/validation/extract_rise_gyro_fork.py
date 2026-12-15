"""Extract eight simulated sensor rotations from our checksummed, locally created fork."""
from pathlib import Path
import gzip,hashlib,io,json
import torch
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-gyro-fork'
cfg=json.loads((base/'configs/experiments/rise_tilt_direction.json').read_bytes())
workspace=Path.home()/'XGO-Duck'
src=workspace/'workspace/xgoduck_rl/src/mjlab_microduck/tasks/mdp.py'
archive=workspace/'rise-pitch-fork'/cfg['attempt']/'physical.pt.gz'
def sha(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(src)==cfg['mdp_sha256'] and sha(archive)==cfg['physical_sha256']
with gzip.open(archive,'rb') as f:
    saved=torch.load(io.BytesIO(f.read()),map_location='cpu',weights_only=False)
proof=json.loads((out.parent/'rise-gyro-trial/receipt.json').read_bytes())['snapshot']['proof']['physical']
assert set(saved['labels'])|{'rng'}==set(saved['physical'])
assert len(saved['physical'])==proof['fields']
payload=json.dumps(saved['physical'],sort_keys=True,separators=(',',':')).encode()
assert hashlib.sha256(payload).hexdigest()==proof['state_sha256']
q=saved['values'][saved['labels'].index('env._imu_misalign_quat')]
assert q.shape==(896,4)
record={w:q[w].tolist() for w in [167,223,297,346,352,439,465,677]}
(out/'mount.json').write_text(json.dumps(record,indent=2)+chr(10),encoding='utf8')
print('Read simulated IMU rotations for',sorted(record))
