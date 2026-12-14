"""Validate the unmodified step-2 target with the stored path and original actor memory, then compare against the irreversible output record."""
from pathlib import Path
import csv,sys,io,json
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-guard'
def read(f):return json.loads(f.read_bytes())
def rows(f):return list(csv.DictReader((out/f).read_text(encoding='utf8').splitlines()))
def emit(name,data):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader();w.writerows(data)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
with np.load(base/'records/reports/rise-pitch-delivery/inputs.npz') as z:stored=z['plan']
traces=list(csv.DictReader((base/'records/reports/rise-after-transfer/traces.csv').read_text(encoding='utf8').splitlines()))
path={int(rec['world']):stored[int(rec['id'])] for rec in traces}
for i,rec in enumerate(traces):np.testing.assert_array_equal(path[int(rec['world'])],stored[i])
events=rows('handoff.csv')
channels=rows('loads.csv')
audit=[]
film=out/'excerpt.npz'
file=out/'pitch-inputs.npz'
if '--export' in sys.argv:
    from review_standing_transfer_repeatability import verified,window,motor
    node=read(base/'project.json')['goal_execution']['rise_pitch_guard']
    src=verified(base/node['collection'],node['collection_sha256'])
    meta=read(src)
    packet=[]
    for role in ('selected-first','selected-repeat','pitch-guard'):
        b=meta['branches'][role]
        folder=src.parent/role
        q=window(folder,b,300,406)['qpos']
        sent,_=motor(folder,b)
        journal=folder/'pivot-journal'
        moves=read(verified(journal/'dwell-events.json',b['dwell-events.json']))
        selection=read(verified(journal/'measured-selection.json',b['measured-selection.json']))
        for w in [297,439,677]:
            row,=[r for r in selection if r['world']==w]
            with np.load(verified(journal/f'measured-path-{w}.npz',row['path_sha256'])) as z:
                np.testing.assert_array_equal(z['planned_qpos'][:,9].astype(np.float32),path[w])
            second,=[r for r in moves[str(w)] if r['skip']]
            packet.append(dict(role=role,world=w,second=second['control'],jump=second['skip'],
                               pose=q[:,w],sent=sent[199:307,w,2]))
    np.savez_compressed(file,**{k:np.stack([x[k] for x in packet]) for k in packet[0]})
with np.load(file) as z:packet=dict(z)
for i,(role,w) in enumerate(zip(packet['role'],packet['world'])):
    event,=[v for v in events if v['role']==role and int(v['world'])==w]
    first=int(event['entry'])
    seq={int(r['k']):r for r in channels if r['role']==role and int(r['world'])==w}
    second=int(packet['second'][i]);jump=int(packet['jump'][i]);advance=375-jump-second
    integral=np.float32(0.)
    errors=[]
    for k in range(335-advance,first+25):
        t=k-first
        q=packet['pose'][i,k-300]
        aim=path[w][min(k+advance+jump*(k>=second)-175,315)]
        if (k<330 or min(float(seq[k]['left_bw']),float(seq[k]['right_bw']))>=.01) and q[2]>=.110 and 1-2*(q[4]**2+q[5]**2)>=np.cos(np.deg2rad(25)):
            integral=np.float32(np.clip(integral+np.float32(.1)*(aim-q[9]),-.12,.12))
        prev,sent=packet['sent'][i,k-300:k-298]
        def limit(x):return prev+np.clip(np.clip(float(x),-np.pi/2,np.pi/2)-prev,-.04,.04)
        natural=limit(aim+integral)
        if t>=0:
            natural=limit(natural+(t+1)/25*(float(seq[k]['pitch_request'])-natural))
            assert abs(float(seq[k]['pitch_sent'])-sent)<2e-5
        expected=natural
        if t==2:
            assert abs(natural-float(event['normal']))<2e-5
            older=packet['sent'][i,k-301]
            if role=='pitch-guard' and prev<older and natural>prev+2e-5:expected=limit(prev+prev-older)
        errors.append(abs(expected-sent))
        if t>=0:
            audit.append(dict(role=role,world=w,k=k,t=t,nominal=natural,expected=expected,sent=sent,
                      measured=q[9],residual=sent-q[9],delta=sent-natural,body_speed=seq[k]['body_speed']))
    assert max(errors)<2e-5,(role,w,max(errors))
assert len(audit)==225
emit('response.csv',audit)
print('Verified',len(audit),'left hip commands, including the unmodified reference under the candidate state')
