"""Show a local progress table in VS Code. Read committed chunks only. Never edit the sampler state."""
from pathlib import Path
import json, time, sys, zipfile, os
import numpy as np
root=Path(__file__).resolve().parents[2]
stage="rise-wait-floor"
src=root/'records/evaluations'/stage
exp=root/'records/experiments'/stage
cfg=json.loads((root/'configs/experiments/rise_wait_floor.json').read_bytes())
ids=[152,176,223,297,404,428,439,677]
names={'shared':'共同前段','selected-first':'原控制甲','selected-repeat':'原控制乙','support-a':'支撑甲','support-b':'支撑乙','floor-a':'倾角甲','floor-b':'倾角乙'}
def progress():
    state=json.loads((src.parent/(stage+'-native-state.json')).read_bytes())
    assert state['run_id']==stage and cfg['composition']['foot_friction']==1. and cfg['support_delay']['minimum_steps']==[1,4]
    info=(exp/'run.log').read_text(errors='replace').splitlines()
    exit_code=next((r.split('=')[-1] for r in reversed(info) if r.startswith('SAMPLING_EXIT_CODE=')),None)
    phase=state.get('phase')
    recent=next((r.split() for r in reversed(info) if r.startswith('PRE_ROLL_STAND ')),None)
    if not recent:return False
    role=recent[1]
    text=['# 站立交接仿真观察','',f"标称摩擦1.0，种子1257，每组896例。{names[role]}已记录至第{recent[2]}步，总进度{recent[3]}/{recent[4]}。学习更新为0。",'',
          '运行中可在VS Code打开Markdown预览。每100步写完一个轨迹文件后更新下表。分子是已记录评分窗口内全项合格的步数，分母是已记录的步数。最终结果以完整复算为准。','',
          '|场景|原控制甲|原控制乙|支撑甲|倾角甲|倾角乙|支撑乙|','|---|---|---|---|---|---|---|']
    counts=[]
    for arm in cfg['standing_pair']['roles']:
        pieces=[]
        for k in (401,501):
            f=src/arm/f'trace-{k:04d}-{k+99:04d}.npz'
            if not f.exists():break
            try:
                with np.load(f) as z:
                    np.testing.assert_array_equal(z['control'],np.arange(k,k+100))
                    q=z['qpos'][:,ids,4:6].astype(float)
                    tilt=np.degrees(np.arccos(np.clip(1-2*(q**2).sum(2),-1,1)))
                    ok=(tilt<=15)&(np.linalg.norm(z['angular_velocity'][:,ids],axis=2)<=1)&(abs(z['height'][:,ids]-.139158)<=.02)
                    ok&=z['original_feet'][:,ids].all(-1)&z['active'][:,ids]&z['joint_envelope_ok'][:,ids]
                    pieces.append(ok[:min(100,551-k)])
            except (OSError,ValueError,zipfile.BadZipFile,EOFError):break
        if not pieces:counts.append(['待记录']*len(ids))
        else:
            a=np.concatenate(pieces)
            counts.append([f'{u}/{len(a)}' for u in a.sum(0)])
    for w,row in zip(ids,zip(*counts)):
        text.append(f'|{w}号|'+'|'.join(row)+'|')
    text+=['','[运行记录](run.log) · [试验条件](protocol.md)','']
    frame=src.parent/state.get('frame','')
    if frame.is_file() and frame.resolve().is_relative_to(src.resolve()):
        text+=['默认环境画面仅帮助查看进度。固定8例另按编号复查。','',f'![仿真画面]({os.path.relpath(frame,exp).replace(chr(92),"/")})','']
    if exit_code is not None:text+=['采样退出码为'+exit_code+'。']
    page=exp/'monitor.md';data=('\n'.join(text)+'\n').encode()
    if not page.exists() or page.read_bytes()!=data:
        page.write_bytes(data)
        print(role,recent[2],recent[3],exit_code,flush=True)
    return exit_code is not None
if __name__=='__main__':
    while True:
        try:
            if progress() or '--watch' not in sys.argv:break
        except (OSError,json.JSONDecodeError):
            if '--watch' not in sys.argv:raise
        time.sleep(6)
