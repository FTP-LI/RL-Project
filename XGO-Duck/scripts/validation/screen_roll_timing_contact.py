"""Partition the existing pulse-timing comparison by contact observed before the first changed command."""
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows

def main():
    nodes=json.loads((ROOT/'project.json').read_bytes())['goal_execution'];n=nodes['roll_neck_pulse_timing']
    f=checked(ROOT/n['collection'],n['collection_sha256']);c=json.loads(f.read_bytes());roles=list(c['branches'])
    assert roles==['selected-first','selected-repeat','neck-40ms-earlier']
    def read(role,k):
        part=next(x for x in c['branches'][role]['chunks'] if x['first']<=k<=x['last'])
        with np.load(checked(f.parent/role/part['file'],part['sha256'])) as z:
            return {name:z[name][k-part['first']] for name in ('head_contact','ground_contact','original_feet','roll_phase')}
    masks=[read(role,625) for role in roles]
    data=[]
    success=[set(c['branches'][role]['command_entry_worlds']) for role in roles]
    for w in range(896):
        if not all(m['roll_phase'][w]==1 for m in masks):continue
        def label(m):
            if m['head_contact'][w]:return 'head'
            if m['original_feet'][w].any():return 'foot'
            if m['ground_contact'][w]:return 'other-ground'
            return 'air'
        orders=[label(m) for m in masks];s=[w in passed for passed in success]
        data.append(dict(world=w,contact_500ms=orders[0] if len(set(orders))==1 else 'disagree',
                         common_gain=int(s[2] and not(s[0] or s[1])),common_loss=int(not s[2] and s[0] and s[1]),
                         old_first=int(s[0]),old_repeat=int(s[1]),early=int(s[2])))
    out=ROOT/'records/reports/full-route-admission-review'
    groups=[]
    for name in sorted(set(r['contact_500ms'] for r in data)):
        group=[r for r in data if r['contact_500ms']==name]
        groups.append(dict(contact_500ms=name,samples=len(group),**{k:sum(r[k] for r in group) for k in ('old_first','old_repeat','early','common_gain','common_loss')}))
    write_rows(out/'timing-contact-groups.csv',groups);write_rows(out/'timing-contact-scenes.csv',data)
if __name__=='__main__':main()
