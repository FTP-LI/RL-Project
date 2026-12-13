"""Draw the two paired cohorts without external packages."""
from pathlib import Path
import csv
base=Path(__file__).resolve().parents[2]/'records/reports/route-prefix-audit'
with (base/'tracking.csv').open() as f:data=list(csv.DictReader(f))
doc=['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="460" viewBox="0 0 980 460"><rect width="100%" height="100%" fill="#f6f9fb"/>']
def label(x,y,t,sz=16,color='#163049'):
    doc.append(f'<text x="{x}" y="{y}" font-family="Microsoft YaHei, sans-serif" fill="{color}" font-size="{sz}">{t}</text>')
label(30,39,'同一次运行中，两条路线都能进入末段的场景',22)
label(30,72,'20秒逐秒平均绝对误差，单位mm/s。条形越短，实际速度越接近指令。')
colors=['#24486d','#00775c']
for i,t in enumerate(('已验收方案','调速候选')):label(715+120*i,39,t,16,colors[i])
for i,x in enumerate(a for a in data if a['start']=='1' and a['end']=='20'):
    col=i//3;left=30+col*480;y=150+i%3*98
    if i%3==0:label(left,119,['首遍','复遍'][col],19)
    name={'forward':'前进','strafe-left':'左平移','strafe-right':'右平移'}[x['command']]
    label(left,y+12,name);label(left,y+39,x['n']+'例',14)
    for j,k in enumerate(('accepted','candidate')):
        v=1000*float(x[k]);w=v*12;top=y+j*26
        doc.append(f'<rect x="{left+74}" y="{top}" width="{w:.2f}" height="16" rx="3" fill="{colors[j]}"/>')
        label(left+82+w,top+14,f'{v:.2f}',15,colors[j])
label(30,437,'开发种子1257，足底摩擦系数0.8。各方向按同遍同编号匹配，完整路线按全部场景独立验收。',14)
(base/'comparison.svg').write_text('\n'.join(doc+['</svg>','']),encoding='utf8')
