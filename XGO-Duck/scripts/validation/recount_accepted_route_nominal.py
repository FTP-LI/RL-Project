"""Cross-check every public row and the terminal conditions without a simulator."""
from pathlib import Path
import hashlib,csv,json,math
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/accepted-route-nominal'
def rows(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def load(name):return json.loads((OUT/(name+'.json')).read_bytes())
def main():
    initial=load('initial')
    assert initial['reset_equal'] and initial['differences']=={'expanded_geom_friction':1792}
    assert initial['geom_ids']==[12,30]
    table={name:rows(name) for name in ('summary','worlds','postures','commands','roll','angles','planning')}
    assert len(table['worlds'])==len(table['roll'])==3584
    assert len(table['summary'])==4 and len(table['commands'])==28 and len(table['postures'])==32
    branches={}
    for s in table['summary']:
        key=(s['friction'],s['role'])
        assert key not in branches
        take=lambda name:[x for x in table[name] if (x['friction'],x['role'])==key]
        group=take('worlds')
        world={int(x['world']):x for x in group}
        roll={int(x['world']):x for x in take('roll')}
        assert set(roll)==set(world)==set(range(896))
        full=int(s['controls'])==2125
        assert full or int(s['controls']) in (1050,1125)
        for w,z in world.items():
            y=roll[w]
            assert y['command']==z['command'] and y['entry']==z['roll_entry']
            assert int(z['terminal'])==(int(z['stable_frames'])==150)
            assert int(z['rise'])==(int(z['terminal']) and int(z['timely']))
            if z['post_roll_stand']!='':assert z['post_roll_stand']==y['ready']
            if y['entry']=='0':assert y['stage']=='rise'
            if y['stage']=='angle':assert float(y['peak_deg'])<330
            if y['landed']=='1':assert int(y['hold_max'])>=100 and float(y['peak_deg'])>=330
            if z['eligible']=='1':assert all(z[k]=='1' for k in ['rise','pre_roll','admitted','post_roll_stand'])
            if full:assert int(z['complete'])==(z['eligible']=='1' and z['command_ok']=='1')
            else:assert z['complete']==z['command_ok']==''
        for name in ('timely','terminal','rise','pre_roll','roll_entry','admitted','eligible','complete'):
            if s[name]!='':assert sum(int(w[name]) for w in group)==int(s[name])
        assert int(s['roll'])==sum(int(w['landed']) for w in roll.values())
        for a in take('planning'):
            z=world[int(a['world'])]
            assert all(z[k]==a[k] for k in ('timely','terminal','rise','pre_roll','roll_entry'))
            if a['status'] in ('planned','path-check-incomplete'):
                good=(float(a['max_joint_step_rad'])<=.040001 and a['static_and_supported_tail']==a['tail_controls'])
                assert good==(a['status']=='planned')
        poses=take('postures')
        assert len(poses)==8
        for b in ['requested','actual']:
            assert {r['pose'] for r in poses if r['basis']==b}=={'prone','supine','left-side','right-side'}
        for a in poses:
            z=[x for x in group if x[a['basis']]==a['pose']]
            assert len(z)==int(a['total']) and sum(int(x['rise']) for x in z)==int(a['timely'])
        actions=take('commands')
        assert len(actions)==7
        for a in actions:
            z=[x for x in group if x['command']==a['command']]
            assert len(z)==int(a['assigned'])==128
            if a['admitted']!='':assert sum(int(x['admitted']) for x in z)==int(a['admitted'])
            if full:assert sum(int(x['complete']) for x in z)==int(a['complete'])
            else:assert a['complete']==a['functional']==''
        if int(s['controls'])==1125:assert min(int(a['admitted']) for a in actions)<122 or int(s['admitted'])<852
        if int(s['controls'])==1050:assert int(s['roll'])<812
        ok=full and int(s['roll'])>=812 and all(int(r['timely'])>=.95*int(r['total']) for r in poses) and int(s['complete'])>=852 and all(int(r['complete'])>=122 and r['functional']=='1' for r in actions) and s['functional_gate']=='1'
        branches[key]=ok
        for w in (85,140,450,649):
            a=[x for x in take('angles') if int(x['world'])==w]
            z=roll[w]
            if z['entry']=='0':assert not a;continue
            assert [int(x['k']) for x in a]==list(range(600,int(z['peak_k'])+1))
            skipped=0.
            for x in a:
                skipped+=float(x['no_contact'])+float(x['side'])
                assert abs(float(x['angle'])-skipped-float(x['effective']))<1e-4
            assert abs(float(a[-1]['effective'])-float(z['peak_deg']))<2e-5
        print(*key,'controls',s['controls'],'roll',s['roll'],'complete',s['complete'] or 'not run','pass',ok)
    decision=load('decision')
    assert {role:v for (f,role),v in branches.items() if float(f)==1}==decision['roles']
    assert all(decision['roles'].values())==decision['passed']
    for role in ('selected-first','selected-repeat'):
        for w in [297,316,439,677]:
            path=[a for a in rows('holds') if a['role']==role and int(a['world'])==w]
            assert [int(z['k']) for z in path]==list(range(401,601))
            outcome,=[z for z in table['worlds'] if z['role']==role and float(z['friction'])==1 and int(z['world'])==w]
            assert sum(int(z['stable']) for z in path[:150])==int(outcome['stable_frames'])
            assert all(z['pre_roll']=='1' for z in path[-25:])==bool(int(outcome['pre_roll']))
            if role=='selected-repeat' and w==297:
                assert [int(z['k']) for z in path[:150] if float(z['speed'])>1]==[404,405,406]
    clip=load('rise')
    assert clip['frames']==len(clip['steps'])==442 and clip['fps']==25
    assert clip['steps']==[k for k in range(175,551) for _ in range(3 if 390<=k<=490 else int(k%2 or k==550))]
    for name,col in [('rise.mp4','sha256'),('focus.npz','source_sha256')]:
        assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==clip[col]
    for w,count in [(316,0),(297,21),(439,150)]:
        seq=[v for v in rows('focus') if int(v['world'])==w and int(v['k'])>=401]
        assert len(seq)==150 and sum(int(z['stable']) for z in seq)==count
        assert all((z['stable']=='1')==(abs(float(z['height'])-.139158)<=.02 and float(z['speed'])<=1 and float(z['tilt'])<=15 and z['left']==z['right']=='1') for z in seq)
    print('PASS | 3584 records | 32 pose rows | 28 command rows | 442 video frames')
if __name__=='__main__':main()
