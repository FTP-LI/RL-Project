"""Render an on-demand VS Code Markdown view from the actual route's frame and protocol."""
import datetime,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
stage='accepted-route-nominal'
exp=ROOT/'records/experiments'/stage
state=ROOT/'records/training-archive/evaluations'/(stage+'-native-state.json')
def refresh():
    z=json.loads(state.read_bytes())
    p=json.loads((ROOT/'configs/experiments/accepted_route_nominal.json').read_bytes())
    assert p['stage']==z['run_id']==stage and p['composition']['foot_friction']==1 and z['learning_updates']==0
    f=ROOT/'records/evaluations'/z['frame']
    assert f.is_file() and f.parent==ROOT/'records/evaluations'/stage/'frames'
    at=datetime.datetime.fromisoformat(z['updated_at']).astimezone(datetime.timezone(datetime.timedelta(hours=8)))
    step=z['sequence_control']
    activity=next(text for bound,text in [(100,'跌倒释放'),(550,'起身与持稳'),(600,'滚翻前站立'),(1050,'滚翻与落地'),(1125,'转入末段指令'),(2125,'站立和六种运动指令')] if step<=bound)
    if '在线规划' in z['purpose']:activity=z['purpose']
    phase={'selected-first':'首遍','selected-repeat':'复遍','shared':'两遍共享的前100拍'}.get(z['phase'],z['phase'])
    note=f"""# 标称摩擦下的九动作仿真

**{phase} · {activity}**　最近记录时间为{at:%m月%d日%H时%M分%S秒}。只读记录，状态为{z['status']}。

当前画面第{step}步，仿真时间{step*.02:.2f}秒。累计执行{z['controls']}/{z['maximum_controls']}个控制步，学习更新{z['learning_updates']}次。

![当前仿真画面](../../evaluations/{z['frame']})

模型为已验收方案，摩擦系数1.0，种子1257。每遍896例，画面只跟踪其中一例。第175步计算在线路径时保留上次画面。控制步进度和动作通过率分别统计。

[运行日志](run.log) · [评分条件](protocol.md) · [原始状态](../../training-archive/evaluations/{stage}-native-state.json)
"""
    dest=exp/'watch.md'
    if not dest.exists() or dest.read_text(encoding='utf8')!=note:
        tmp=dest.with_suffix('.writing');tmp.write_bytes(note.encode());os.replace(tmp,dest)
        print(at.strftime('%H:%M:%S'),z['phase'],step,z['controls'],activity,flush=True)
    return z['status']
if __name__=='__main__':
    while True:
        if refresh()!='running' or '--follow' not in sys.argv:break
        time.sleep(12)
