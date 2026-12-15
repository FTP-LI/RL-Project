"""Audit the CPU geometry reuse and archive the visible progress without machine-specific paths."""
from screen_rise_sagittal_return import *
raw=root/'records/evaluations'/out.name
exp=root/'records/experiments'/out.name
packet=read(out/'packet.json')
cache=read(out/'geometry.json')
stopped=read(out/'interrupted.json')
if '--export' in sys.argv:
    ledger=read(checked(raw/'collection.json',packet['collection']))
    assert ledger['learning_updates']==0 and ledger['hardware_io']==False and not ledger['reserved_seed_used']
    assert ledger['controls']==2100 and ledger['physics_substeps']==10500
    roles=list(ledger['branches'])
    assert roles==['selected-first','selected-repeat','phase-a','phase-b']
    speed=read(raw/'state.json')['updates']
    (out/'throughput.json').write_bytes((json.dumps(speed,indent=2)+'\n').encode())
    saved=read(out/'restores.json')
    data={}
    for role in roles:
        d=raw/role/'pivot-journal'
        data[role]={str(w):sha(d/f'pivot-path-{w}.npz') for w in (235,352,836,863)}
        assert saved['physical']==ledger['early_restore'][role]['physical']['physical']['state_sha256']
        assert saved['controller']==ledger['early_restore'][role]['physical']['controller_sha256']
        assert saved['memory']==ledger['early_restore'][role]['planner']
    t=(exp/'run.log').read_text(encoding='utf8',errors='replace')
    keep=('PRE_ROLL_STAND ','RESTORED_HANDOFF ','PIVOT ','LIVE_RISE ','SAMPLING_EXIT_CODE=','MATCHED_HANDOFF_RECEIPTS')
    (exp/'progress.log').write_bytes(('\n'.join(line for line in t.splitlines() if line.startswith(keep))+'\n').encode())
    (out/'paths.json').write_bytes((json.dumps(data,indent=2)+'\n').encode())
clock=read(out/'throughput.json')
assert all(0<u['transitions_per_second'] and u['control']>prev for u,prev in zip(clock,[0]+[v['control'] for v in clock[:-1]]))
assert clock[-1]['control']==2100
segments={u['control']:u['transitions_per_second'] for u in clock}
print('Seconds in each 144-192 window',*[round(48*896/segments[192+500*i],2) for i in range(4)])
log=(exp/'progress.log').read_text().splitlines()
assert log[-1]=='SAMPLING_EXIT_CODE=0' and 'MATCHED_HANDOFF_RECEIPTS' in log
assert cache['misses']==13 and cache['hits']==39
paths=read(out/'paths.json')
assert len(paths)==4 and all(d==stopped['paths'] for d in paths.values())
assert stopped['controls']==676 and stopped['physics_substeps']==3380
for i,role in enumerate(['selected-first','selected-repeat','phase-a','phase-b']):
    assert sum(x.startswith('RESTORED_HANDOFF '+role+' ') for x in log)==1
    assert any(x.startswith(f'PRE_ROLL_STAND {role} 600 {600+500*i} 2100 ') for x in log)
print('Verified four exact restores, 16 matching geometry files and 39 cache hits')
