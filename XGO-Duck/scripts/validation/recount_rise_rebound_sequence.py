"""Align five observed trajectories on the first blend control; separate force from contact."""
import csv,sys,json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-rebound-sequence'
def read(folder,file):
    with (out.parent/folder/file).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def save(name,rows):
    f=out/name
    if '--write' in sys.argv:
        with f.open('w',newline='',encoding='utf-8') as stream:
            w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    with f.open(encoding='utf-8') as stream:
        data=list(csv.DictReader(stream))
    assert len(data)==len(rows)
    for r,e in zip(data,rows):
        for k,v in e.items():
            if isinstance(v,str):assert r[k]==v
            else:assert abs(float(r[k])-v)<2e-6
p=read('rise-hip-request','request.csv')
b={(r['tag'],r['k']):r for r in read('rise-late-rebound','motion.csv')}
a=read('rise-entry-wait','loads.csv')
with np.load(out.parent/'rise-hip-request/inputs.npz') as z:
    x=z['observations'];home=z['stand'][1]
groups={};events=[];records=[]
for idx,label in enumerate(['guard677','prior677','guard439','wait677','wait439']):
    rows=[]
    for t in range(51):
        if idx<3:
            r=p[51*idx+t];assert r['tag']==label and int(r['offset'])==t
            k=int(r['k']);v=b[label,r['k']]
            req,cmd,pos,knee,speed=map(float,(r['request'],r['target'],r['angle'],r['knee_rate'],v['speed']))
            left=right=''
            o=x[idx,t].astype(float)
            sensed=np.linalg.norm(o[:3])
            tilt=np.degrees(np.arccos(np.clip(-o[5]/np.linalg.norm(o[3:6]),-1,1)))
            if t:assert abs(o[35]+home-rows[-1]['request'])<2e-6
        else:
            r,=[i for i in a if i['role']=='entry-wait' and i['world']==label[-3:] and int(i['k'])-int(i['entry'])==t]
            k=int(r['k'])
            req,cmd,pos,knee,speed,left,right,sensed,tilt=[float(r[n]) for n in
                ('hip_request','hip_target','hip_position','knee_speed','body_speed','left_bw','right_bw','observed_speed','observed_tilt')]
        if t:assert k==rows[-1]['k']+1
        rows.append(dict(tag=label,k=k,t=t,request=req,target=cmd,position=pos,knee=knee,speed=speed,
                      sensed_speed=sensed,tilt_deg=tilt,left_bw=left,right_bw=right,
                      previous_request=rows[-1]['request'] if t else '',previous_sent=rows[-1]['target'] if t else ''))
    groups[label]=rows;records.extend(rows)
    def intervals(key,threshold):
        blocks=[]
        for t in range(24,51):
            if rows[t][key]>threshold:
                if not blocks or blocks[-1][-1]!=t-1:blocks.append([])
                blocks[-1].append(t)
        return ' '.join(f'{a[0]}-{a[-1]}' for a in blocks)
    def peak(key):return max(r[key] for r in rows[24:41])
    events.append(dict(tag=label,entry=rows[0]['k'],positive=intervals('request',0),over=intervals('speed',1),
          observed_over=intervals('sensed_speed',1),knee_max_24_40=peak('knee'),hip_max_24_40=peak('request')))
    print(label,*list(events[-1].values())[1:])
save('events.csv',events);save('aligned.csv',records)
print('Verified 255 aligned rows, 150 previous policy inputs and 102 paired load readings')
if '--plot' in sys.argv:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,aa=plt.subplots(5,1,figsize=(10,10),layout='constrained',sharex=True)
    colors=['#BB471B','#00765C','#5B7890','#7D3299','#0877B3']
    names=['Tilt 677','Earlier pass 677','Tilt 439','Wait 677','Wait 439']
    for i,(key,unit) in enumerate([('request','Left hip request (rad)'),('target','Sent target (rad)'),('knee','Left knee (rad/s)'),('left_bw','Left minus right (BW)'),('speed','Trunk speed (rad/s)')]):
        ax=aa[i]
        for j,(label,rows) in enumerate(groups.items()):
            if i==3 and j<3:continue
            rows=rows[22:47]
            y=[r[key] if i!=3 else r[key]-r['right_bw'] for r in rows]
            ax.plot(range(22,47),y,'-' if j in (0,3) else '--',color=colors[j],lw=1.9,marker='.',ms=4,label=names[j])
        ax.set_ylabel(unit,fontsize=9)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='#eaeef0')
        ax.axhline(1 if i==4 else 0,color='#364451',ls=':',lw=1)
        ax.axvspan(30,34,color='#FBE2B9',alpha=.39)
        ax.axvline(24,color='#526270',ls='--',lw=1)
    aa[0].legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=5,frameon=False,fontsize=9)
    aa[-1].set_xticks(range(22,47,2))
    aa[-1].set_xlabel('Controls since handoff (20 ms per control)')
    fig.savefig(out/'aligned.png',dpi=145)
