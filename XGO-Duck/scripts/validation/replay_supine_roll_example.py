"""Replay the first roll action using the two distributed ONNX files and a few real observations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world',type=int,help='One of the archived scene numbers; omit to show every example')
    opt=parser.parse_args()
    report=ROOT/'records/reports/supine-release-roll-actor'
    cfg=json.loads((ROOT/'configs/experiments/supine_release_roll_actor.json').read_bytes())
    sessions={}
    options=ort.SessionOptions();options.intra_op_num_threads=1
    for slot in ('trained-solved-load-roll','official-forward-roll'):
        entry=cfg['models'][slot];file=ROOT/entry['model']
        with file.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==entry['model_sha256']
        sessions[slot]=ort.InferenceSession(str(file),sess_options=options,providers=['CPUExecutionProvider'])
    with np.load(report/'first-roll-inputs.npz') as z:
        worlds=z['world'].tolist()
        if opt.world is not None and opt.world not in worlds:parser.error(f'Available scenes: {worlds}')
        for i,w in enumerate(worlds):
            if opt.world is not None and w!=opt.world:continue
            x=z['observation'][i:i+1];assert x.shape==(1,61)
            outputs={slot:net.run(None,{net.get_inputs()[0].name:x})[0].reshape(14) for slot,net in sessions.items()}
            slot='official-forward-roll' if z['pose'][i]=='supine' else 'trained-solved-load-roll'
            err_ref=np.max(abs(outputs['trained-solved-load-roll']-z['reference_raw'][i]))
            err_candidate=np.max(abs(outputs[slot]-z['candidate_raw'][i]))
            assert max(err_ref,err_candidate)<1e-4
            target=z['candidate_target'][i]-z['reference_target'][i]
            idx=int(np.argmax(abs(target)))
            print(f"Scene {w} | {z['pose'][i]} | {slot} | max raw error {err_candidate:.7g}"
                  f" | largest sent-target change {cfg['walking']['joint_names'][idx]} {target[idx]:+.5f} rad")

if __name__=='__main__':main()
