"""Verify the restored state, then independently measure how the next real control steps compare."""
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows

def main():
    out=ROOT/'records/experiments/getup-disk-fork'
    signals={}
    for m in ('save','restore'):
        key='getup_disk_entry_native_'+m
        n=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
        f=checked(ROOT/n['collection'],n['collection_sha256']);col=json.loads(f.read_bytes())
        record=json.loads((out/f'control-175-{m}.json').read_bytes())
        assert col['disk_entry']==record
        br=col['branches']['selected-first'];folder=f.parent/'selected-first'
        s={}
        for part in br['chunks']:
            with np.load(checked(folder/part['file'],part['sha256'])) as z:
                for i,k in enumerate(z['control']):
                    if 176<=k<=201:s[int(k)]=[z['qpos'][i],z['original_feet'][i],z['head_contact'][i]]
        with np.load(checked(folder/'pre-roll-standing.npz',br['standing_sha256'])) as z:
            targets=z['actual_target']
        for k in s:s[k].append(targets[k-1-100])
        signals[m]=s
    a,b=[json.loads((out/f'control-175-{m}.json').read_bytes()) for m in ('save','restore')]
    assert a['loaded']==b['loaded'] and a['loaded']['physical']['counters']==[175,875]
    assert sorted(signals['save'])==sorted(signals['restore'])==list(range(176,202))
    rows=[]
    for k in signals['save']:
        (qa,fa,ha,ta),(qb,fb,hb,tb)=[s[k] for s in signals.values()]
        diff=np.abs(ta-tb).max(axis=1)
        xyz=1000*np.linalg.norm(qa[:,:3]-qb[:,:3],axis=1)
        x=qa[:,3:7].astype(float);y=qb[:,3:7].astype(float)
        ang=np.rad2deg(2*np.arccos(np.clip(abs((x*y).sum(1))/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)),-1,1)))
        contact=(fa!=fb).any(axis=1)|(ha!=hb)
        rows.append(dict(state=k,controls_with_different_target=int((diff>3e-5).sum()),worst_command_delta_rad=float(diff.max()),
            median_translation_mm=float(np.median(xyz)),max_translation_mm=float(xyz.max()),contact_disagreement_worlds=int(contact.sum()),
            w428_translation_mm=float(xyz[428]),w428_rotation_deg=float(ang[428]),w428_command_delta_rad=float(diff[428]),w428_contact_disagrees=int(contact[428])))
    write_rows(out/'after-reload.csv',rows)
    print('Same entry:',a['loaded'],'first:',rows[0],'last:',rows[-1])
if __name__=='__main__':main()
