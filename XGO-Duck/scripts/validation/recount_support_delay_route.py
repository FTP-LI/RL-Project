"""Cross-check every public row and the terminal conditions without a simulator."""
from pathlib import Path
import hashlib,csv,json,math
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/support-delay-route'
def rows(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def load(name):return json.loads((OUT/(name+'.json')).read_bytes())
LIMITS={'min_foot_bw': 0.1, 'min_height_m': 0.11916, 'speed_rad_s': 1.0}
def main():
    table={name:rows(name) for name in ('summary','worlds','postures','commands','roll','angles','planning')}
    assert len(table['worlds'])==len(table['roll'])==1792
    assert len(table['summary'])==2 and len(table['commands'])==14 and len(table['postures'])==16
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
        targets={85,140,450,649,774,885}|{int(r['world']) for r in table['roll'] if r['stage']=='angle' and r['command']=='turn-left'}
        for w in targets:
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
        for w in [297,346,439,677]:
            path=[a for a in rows('holds') if a['role']==role and int(a['world'])==w]
            assert [int(z['k']) for z in path]==list(range(401,601))
            outcome,=[z for z in table['worlds'] if z['role']==role and float(z['friction'])==1 and int(z['world'])==w]
            assert sum(int(z['stable']) for z in path[:150])==int(outcome['stable_frames'])
            assert all(z['pre_roll']=='1' for z in path[-25:])==bool(int(outcome['pre_roll']))
    assert set(branches)=={('1.0','selected-first'),('1.0','selected-repeat')}
    for rec in rows('entry_check'):
        seq=[r for r in rows('loads') if (r['role'],r['world'])==(rec['role'],rec['world'])]
        assert len(seq)==int(rec['n'])==101
        assert [int(x['k']) for x in seq]==list(range(330,431))
        for z in seq:
            ready=z['head_contact']=='0' and min(float(z['left_bw']),float(z['right_bw']))>=LIMITS['min_foot_bw'] and float(z['height_m'])>=LIMITS['min_height_m'] and float(z['observed_tilt'])<=19 and float(z['observed_speed'])<=LIMITS['speed_rad_s']
            assert int(z['ready'])==ready
        if not rec['first']:
            assert not rec['entry'] and not any(int(x['active']) for x in seq)
            continue
        first=int(rec['first'])
        ahead=[x for x in seq if first-4<=int(x['k'])<=first]
        assert len(ahead)==5 and ahead[-1]['ready']=='1'
        small=min(min(float(x['left_bw']),float(x['right_bw'])) for x in ahead)
        delay=4 if small>=.40 else 1
        assert int(rec['delay'])==delay and abs(float(rec['minimum'])-small)<1e-6
        first_legal=next((x['k'] for x in seq if int(x['k'])>=first+delay and x['ready']=='1'),'')
        assert rec['entry']==rec['earliest']==first_legal
        assert all(int(x['active'])==bool(first_legal and int(x['k'])>=int(first_legal)) for x in seq)
    print('Verified both releases, 1792 world records, 16 posture rows, 14 command rows and handoff clocks')
if __name__=='__main__':main()
