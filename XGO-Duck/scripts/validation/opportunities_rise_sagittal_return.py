"""Separate the loss of two-foot support from the loss of positive ankle increments."""
from screen_rise_sagittal_return import *
commands=rows(out/'commands.csv')
table=[]
for t in rows(out/'response.csv'):
    if not t['warning']:continue
    k=int(t['warning'])
    sequence=[x for x in commands if x['role']==t['role'] and x['world']==t['world'] and x['active']=='1']
    before=[x for x in sequence if int(x['k'])<=k]
    after=[x for x in sequence if k<=int(x['k'])<min(401,k+5)]
    def supported(r):
        return r['head']=='0' and min(float(r['left']),float(r['right']))>=.1
    def positive(r):return float(r['normal'])-float(r['previous'])>2e-5
    def last(seq):return max((int(x['k']) for x in seq),default=None)
    s=last(x for x in before if supported(x))
    u=last(x for x in before if supported(x) and positive(x))
    first=before[-1]
    assert int(first['k'])==k
    table.append(dict(role=t['role'],world=t['world'],warning=k,support=s or '',support_gap_ms=20*(k-s) if s else '',
       support_and_positive=u or '',opportunity_gap_ms=20*(k-u) if u else '',
       left=first['left'],right=first['right'],normal_increment=float(first['normal'])-float(first['previous']),
       angle=first['angle'],command=first['received'],risk_samples=sum(int(x['risk']) for x in after),
       allowed_samples=sum(int(x['eligible']) for x in after),positive_samples=sum(positive(x) for x in after),edited=t['changed']))
common.emit('opportunities',table)
print('Reviewed',len(table),'alerts and checked last pre-alert joint opportunities')
