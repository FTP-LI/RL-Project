"""Check the seven stage numbers and local evidence paths in either distribution. Does not certify task completion."""
import json,re
from pathlib import Path
root=Path(__file__).resolve().parents[2]
record=json.loads((root/'project.json').read_bytes())
if 'global_plan' in record and 'goal_execution' not in record:
    stages=record['global_plan']
else:
    stages=record['goal_execution']['remaining_goals_review']['stages']
assert [v['order'] for v in stages]==list(range(1,8)), 'Seven consecutive numeric stage identifiers required'
page=(root/'docs/current_goal.md').read_text(encoding='utf-8')
block=page.split('### 七阶段进度',1)[1].split('###',1)[0]
assert re.findall(r'^\|(\d+)．',block,re.M)==list('1234567')
n=0
for stage in stages:
    assert stage['status'] and stage['goal']
    evidence=[s for s in stage.values() if isinstance(s,str) and s.startswith(('docs/','records/','configs/','scripts/'))]
    for ref in evidence:
        target=(root/ref).resolve()
        assert root in target.parents and target.is_file(),ref
        n+=1
    print(stage['order'],stage['status'],len(evidence))
print('Verified 7 stage numbers and',n,'evidence paths')
