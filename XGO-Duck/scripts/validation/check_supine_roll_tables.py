"""Recompute roll landing, command entry, gains/losses and the full-route decision without a simulator."""
from pathlib import Path
import csv
import json

ROOT=Path(__file__).resolve().parents[2]

def main():
    out=ROOT/'records/reports/supine-release-roll-actor'
    d=json.loads((out/'decision.json').read_bytes())
    cfg=json.loads((ROOT/'configs/experiments/supine_release_roll_actor.json').read_bytes())
    roles=cfg['standing_pair']['roles']
    with (out/'world-results.csv').open() as f:rows=list(csv.DictReader(f))
    gains=[];losses=[];landings=[];pose=None
    for role in roles:
        group=sorted((r for r in rows if r['role']==role),key=lambda r:int(r['world']))
        assert [int(r['world']) for r in group]==list(range(896))
        current=[r['actual_pose'] for r in group]
        if pose is None:pose=current
        else:assert current==pose
        entered={int(r['world']) for r in group if int(r['entered'])}
        landed={int(r['world']) for r in group if int(r['landed'])}
        assert landed<=entered
        stats=d['roles'][role]
        assert len(entered)==stats['entered'] and len(landed)==stats['landed']
        assert stats['official_entry']==(sum(pose[w]=='supine' for w in entered) if role==roles[-1] else 0)
        if stats['admission'] is not None:
            admitted={int(r['world']) for r in group if int(r['admitted'])}
            assert admitted<=landed and len(admitted)==stats['total_admission']
            for name,worlds in cfg['seven_command']['groups'].items():
                assert len(admitted.intersection(worlds))==stats['admission'][name]
        else:assert all(r['admitted']=='' for r in group)
        landings.append(landed)
        print(role,stats['landed'],stats['admission'])
    a,b,c=landings;gains=c-(a|b);losses=(a&b)-c
    assert sorted(gains)==d['gains'] and sorted(losses)==d['losses']
    supine={w for w,p in enumerate(pose) if p=='supine'}
    assert sorted(gains&supine)==d['supine_gains'] and sorted(losses&supine)==d['supine_losses']
    s=d['roles'][roles[-1]];seven=cfg['seven_command']
    possible=(s['admission'] is not None and s['landed']>=cfg['roll_route']['minimum_roll_completion'] and
              s['total_admission']>=seven['minimum_overall'] and
              all(s['admission'][n]>=m for n,m in seven['minimum_by_command'].items()))
    assert possible==d['route_reachable']
    assert (possible and len(c&supine)>=max(len(a&supine),len(b&supine)))==d['confirm_full_route']
    print('Full route confirmation:',d['confirm_full_route'])

if __name__=='__main__':main()
