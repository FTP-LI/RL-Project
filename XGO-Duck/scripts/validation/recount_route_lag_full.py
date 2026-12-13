"""Cross-check every public row and the terminal conditions without a simulator."""
from pathlib import Path
import hashlib,csv,json,math
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/route-lag-full'
def rows(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def load(name):return json.loads((OUT/(name+'.json')).read_bytes())
def main():
    table={name:rows(name) for name in ('summary','worlds','postures','commands','roll','planning')}
    assert len(table['worlds'])==len(table['roll'])==3584
    assert len(table['summary'])==4 and len(table['commands'])==28 and len(table['postures'])==32
    branches={}
    for s in table['summary']:
        key=(s['condition'],s['role'])
        assert key not in branches
        take=lambda name:[x for x in table[name] if (x['condition'],x['role'])==key]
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

        print(s['condition'],s['role'],'controls',s['controls'],'rise',s['rise'],'landed',s['roll'],'admitted',s['admitted'],'complete',s['complete'] or 'not executed','pass',ok)
    live=rows('live')
    for sample in live:
        assert int(sample['intervals'])==5 and float(sample['max_residual'])<=1e-6 and int(sample['delay_ms'])==8
        assert 7<=float(sample['minimum'])<=float(sample['median'])<=float(sample['maximum'])<=7.700001
    print('Verified',len(table['worlds']),'worlds',len(live),'motor windows','full pass',all(branches.values()))
    controls={a['role']:int(a['controls']) for a in table['summary'] if a['condition']=='lag'}
    each=[100,101,102,103,310,320,400,549,600,601,650,700,810,1100,1125,1126,1500,2124]
    expect={('shared',99)}|{(role,k) for role,n in controls.items() for k in each if k<n}
    assert len(live)==len(expect) and {(x['role'],int(x['k'])) for x in live}==expect
    cond='lag'
    def successes(group,stage):
        return [{int(z['world']) for z in table['worlds'] if z['condition']==group and z['role']==a and z[stage]=='1'} for a in ('selected-first','selected-repeat')]
    for name in ['rise','roll_entry']+(['complete'] if min(controls.values())==2125 else []):
        a,b=successes('reference',name)
        c,d=successes(cond,name)
        print(name,'pass both',len(a&b),len(c&d),'lost twice',sorted((a&b)-(c|d)),'gained twice',sorted((c&d)-(a|b)))
    clip=load('clip')
    assert clip['sha256']==hashlib.sha256((OUT/'comparison.mp4').read_bytes()).hexdigest()
    print('Case',clip['world'],'video',len(clip['frames']),'frames')
if __name__=='__main__':main()
