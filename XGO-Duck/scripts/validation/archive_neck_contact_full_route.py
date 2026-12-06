"""Export the two full-route attempts with original scoring and verified actual clip lengths."""
import csv
from pathlib import Path
import shutil
import numpy as np
import run_neck_contact_full_route as trial

dev=trial.dev
REPORT=trial.REPORT


def csv_table(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def main():
    project=dev.read(dev.PROJECT);node=project['goal_execution'][trial.KEY]
    outcome=dev.read(dev.ROOT/node['result'],node['result_sha256'])
    verdict=dev.read(dev.ROOT/node['decision'],node['decision_sha256'])
    raw=dev.read(dev.ROOT/node['collection'],node['collection_sha256'])
    cfg=dev.read(trial.PLAN,node['protocol_sha256']);folder=dev.ROOT/cfg['record']
    command=[];poses=[];changes=[];video=[]
    import imageio_ffmpeg
    for role,row in outcome['results'].items():
        branch=raw['branches'][role]
        p=folder/role/'neck-application.npz'
        assert dev.sha(p)==branch['neck_application_sha256']
        with np.load(p) as f:
            for step,mask,delta in zip(f['controls'],f['active'],f['delta_rad']):
                changes.append(dict(role=role,control=int(step),rolling=int(mask.sum()),touched=int((delta>0).sum()),
                                    max_rad=float(delta.max()),min_rolling_rad=float(delta[mask].min())))
        for name,n in row['command_admission'].items():
            command.append(dict(role=role,command=name,assigned=128,admitted=n,
                    complete=row['commands'][name]['complete'] if row['commands'] else '',minimum=122))
        for basis in ('requested','actual'):
            for pose,values in row['getup'][basis].items():
                poses.append(dict(role=role,basis=basis,pose=pose,**values))
        src=folder/role/branch['video']['file']
        assert dev.sha(src)==branch['video']['sha256']
        dest=REPORT/(role+'.mp4');shutil.copyfile(src,dest)
        frames=imageio_ffmpeg.read_frames(str(dest));meta=next(frames);count=sum(1 for _ in frames)
        assert count==row['video']['frames'] and row['controls']==branch['controls']
        video.append(dict(role=role,control_steps=row['controls'],simulation_seconds=row['controls']*.02,
                   recorded_frames=count,fps=meta['fps'],sha256=dev.sha(dest),complete=row['complete'],landed=row['roll_complete'],
                   passed=row['passed_development_gate']))
    csv_table(REPORT/'commands.csv',command);csv_table(REPORT/'postures.csv',poses);csv_table(REPORT/'pulse.csv',changes)
    dev.write(REPORT/'clip-check.json',video)
    assert verdict['both_passed']==all(v['passed'] and v['control_steps']==2125 for v in video)
    print('Verified full-route clips and scoring',video,flush=True)


if __name__=='__main__':main()
