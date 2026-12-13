"""Rebuild command averages from the published per-world series without simulation."""
from pathlib import Path
import csv,statistics as stat
out=Path(__file__).resolve().parents[2]/'records/reports/route-drive-tracking'
def read(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
runs,table,series,turn=[read(name) for name in ['runs','summary','seconds','turn325']]
groups=['reference','supply','lag']
roles=['selected-first','selected-repeat']
assert len(runs)==6 and {(r['group'],r['role']) for r in runs}=={(g,k) for g in groups for k in roles}
arms=[(r['group'],r['role']) for r in runs if r['controls']=='2125']
commands={'forward':.15,'strafe-left':.08,'strafe-right':.08,'turn-left':.4}
assert len(table)==len(arms)*len(commands)
def key(r):return (r['group'],r['role'])
def close(a,b):assert abs(float(a)-float(b))<2e-6,(a,b)
def one(rows):assert len(rows)==1;return rows[0]
for name,goal in commands.items():
    common=None
    for arm in arms:
        z=one([x for x in table if key(x)==arm and x['command']==name])
        seq=[x for x in series if key(x)==arm and x['command']==name]
        worlds={x['world'] for x in seq}
        assert len(seq)==len(worlds)==int(z['common'])<=int(z['full'])<=128
        if common is None:common=worlds
        assert common==worlds
        speeds=[];errors=[]
        for row in seq:
            assert float(row['target'])==goal==float(z['target'])
            speed=[float(row['s'+str(i+1)]) for i in range(20)]
            close(row['reported'],stat.fmean(speed))
            speeds+=speed
            errors.append([abs(v-goal) for v in speed])
        close(stat.fmean(speeds),z['speed'])
        for col,lo,hi in [('first5',0,5),('last15',5,20),('all20',0,20)]:
            close(stat.fmean(v for e in errors for v in e[lo:hi]),z[col])
    print(name,'common episodes',len(common))
for arm in arms:
    seq=[x for x in turn if key(x)==arm]
    if not seq:continue
    assert [int(x['k']) for x in seq]==list(range(1126,2126))
    v=[float(x['rate']) for x in seq]
    avg=stat.fmean(v)
    yaw=stat.fmean(abs(x-.4) for x in v)
    assert all(float(x['goal'])==.4 for x in seq)
    close(avg,seq[0]['reported_speed']);close(yaw,seq[0]['reported_yaw_error'])
    assert (avg<.28)==('signed_speed' in seq[0]['failed'])
    assert (yaw>.2)==('yaw_error' in seq[0]['failed'])
    print(*arm,'325 speed, yaw error, seconds 1..5, 6..20',*(round(r,5) for r in [avg,yaw,stat.fmean(v[:250]),stat.fmean(v[250:])]))
print(len(series),'paired rows checked')
import hashlib,json
contacts=read('contact325')
clip=json.loads((out/'clip.json').read_bytes())
assert hashlib.sha256((out/'turn325.mp4').read_bytes()).hexdigest()==clip['sha256']
assert clip['frames']==sorted(set(clip['frames'])) and clip['frames'][0]==1126 and clip['frames'][-1]==2125
assert len(contacts)==80
for arm in [(g,k) for g in groups[:2] for k in roles]:
    subset=[x for x in contacts if key(x)==arm]
    seq=[float(x['rate']) for x in turn if key(x)==arm]
    assert [int(x['second']) for x in subset]==list(range(1,21))
    for i,x in enumerate(subset):
        close(x['yaw'],stat.fmean(seq[i*50:(i+1)*50]))
        assert int(x['both'])==50-int(x['left_free'])-int(x['right_free'])+int(x['neither'])
    print(*arm,'325 second 2, both feet',subset[1]['both'],'/ 50')
print(len(clip['frames']),'frames verified')
