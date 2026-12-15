"""Read only verified in-project controller snapshots. Export no physics states."""
from pathlib import Path
import hashlib,json
import torch
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-neck-hold'
spec=json.loads((root/'configs/experiments/rise_neck_hold.json').read_bytes())
source=json.loads((out.parent/'rise-neck-tick/receipt.json').read_bytes())
data={}
for tag,snap in source['snapshots'].items():
    f=Path.home()/'XGO-Duck/rise-wait-pair'/spec['attempt']/(tag+'.pt')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==snap['memory_sha256']
    obj=torch.load(f,map_location='cpu',weights_only=False)
    state=obj['robots'][snap['world']]
    clock=snap['clock']+int(state['advance'])
    assert clock>=400 and state['entry'] is None and state['integral'][5]==0
    data[tag]=dict(source=snap['memory_sha256'],step=snap['clock'],clock=clock,
        first_lift=state['first_lift'],advance=int(state['advance']),
        neck_path=[float(state['path'][min(clock-175+i,len(state['path'])-1),5]) for i in range(9)])
    print(tag,clock,state['first_lift'],data[tag]['neck_path'][:3])
(out/'clocks.json').write_text(json.dumps(data,indent=2)+'\n')
