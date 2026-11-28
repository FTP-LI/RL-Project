"""Refresh the compact checkpoint experiment index when the development report is rendered."""
from pathlib import Path
import json
import os

START='<!-- saved-getup-forks -->'
END='<!-- end-saved-getup-forks -->'

def refresh(root):
    project=json.loads((root/'project.json').read_text(encoding='utf-8-sig'))
    target=root/'records/training-current.md'
    rows=[]
    for node in project['goal_execution'].values():
        if not isinstance(node,dict) or not all(node.get(k) for k in ('stage_report','protocol','result')):continue
        plan=json.loads((root/node['protocol']).read_text(encoding='utf-8-sig'))
        release_trial=plan.get('stage') in ('getup-release-turn','getup-support-moment','getup-neck-order')
        if not (release_trial or plan.get('saved_contact_fork') or plan.get('stage')=='getup-contact-knee'):continue
        report=root/node['stage_report'];score_file=root/node['result']
        score=json.loads(score_file.read_text(encoding='utf-8-sig'))
        fork_control=(score['fork']['counters'][0] if release_trial else score.get('fork',{}).get('control'))
        if fork_control is None:continue
        name=report.read_text(encoding='utf8').splitlines()[0].removeprefix('# ')
        link=lambda path:Path(os.path.relpath(path,target.parent)).as_posix()
        kept=score['maintained'] if release_trial else all(all(group.values()) for group in score['maintained'].values())
        rows.append(f"| {fork_control} | [{name}]({link(report)}) | {len(score['recovered'])}/{len(node['worlds'])} | {'保持' if kept else '有分项下降'} | [原始评分]({link(score_file)}) |")
    old=target.read_text(encoding='utf8');a=old.find(START)
    if a>=0:
        b=old.index(END,a)+len(END);old=old[:a]+old[b:].lstrip('\n')
    header,rest=old.split('\n',1)
    section='\n'.join([START,'## 起身快照的连续对照记录','','| 快照控制步 | 实验与慢放 | 固定案例共同恢复 | 请求与实际四姿态 | 数据 |','| ---: | --- | --- | --- | --- |',*rows,END])
    text=header+'\n\n'+section+'\n\n'+rest.lstrip('\n')
    if target.read_text(encoding='utf8')!=text:
        temp=target.with_suffix('.md.tmp');temp.write_text(text,encoding='utf8');temp.replace(target)
if __name__=='__main__':refresh(Path(__file__).resolve().parents[2])

