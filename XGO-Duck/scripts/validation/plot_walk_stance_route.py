"""Portable line plots from per-second means, in the commanded direction."""
from recount_roll_boundary_77 import root,rows
from html import escape
p=root/'walk-stance-route'
colors={'original-a':'#77899B','original-b':'#374e68','forward-0135':'#087f85','lateral-028':'#087f85','combined':'#d06534'}
def main():
    raw=[dict(r,arm="original-a") for r in rows(root/'walk-speed-tracking/seconds.csv')]+[dict(r,arm="combined",mean=r["speed"]) for r in rows(p/'seconds.csv')]
    indexes={(r['role'],r['arm'],r['command'],int(r['second'])):float(r['mean']) for r in raw}
    svg=['<svg width="1160" height="845" viewBox="0 0 1160 845" xmlns="http://www.w3.org/2000/svg">','<rect width="1160" height="845" fill="#fafcfd"/>','<g font-family="Microsoft YaHei,Noto Sans CJK SC,sans-serif" fill="#18394b">']
    def label(x,y,t,size=14,anchor="start",weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{escape(t)}</text>')
    def line(x,y,u,v,color,stroke=1,dash=""):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{stroke}" stroke-dasharray="{dash or "none"}"/>')
    label(32,38,"九动作路线的末段速度",24,weight=700)
    label(32,65,"按指令方向取正，逐秒计算准入场景的平均速度（m/s）",15)
    for i,(arm,title) in enumerate([('original-a','原方案'),('combined','整段复验'),('target','目标速度')]):
        if arm=="combined" and not any(z['arm']==arm for z in raw):continue
        x=510+i*120
        line(x,42,x+26,42,colors.get(arm,'#875793'),3,"5 4" if arm in ('target','original-b') else '')
        label(x+34,47,title,14)
    for col,role in enumerate(('selected-first','selected-repeat')):
        x=88+col*565
        label(x+212,105,('首遍','复遍')[col],19,"middle",700)
        for i,(name,title) in enumerate(zip(('forward','strafe-left','strafe-right'),('前进','左平移','右平移'))):
            y=151+i*227
            label(x,y-14,title,16,weight=700)
            maximum=.20 if i==0 else .10
            target=.15 if i==0 else .08
            def pos(sec,speed):return x+(sec-1)*24,y+154-154*speed/maximum
            svg.append(f'<rect x="{x+4*24-12}" y="{y}" width="24" height="154" fill="#f6ebd5"/>')
            for j in range(6):
                val=maximum*j/5
                _,v=pos(1,val)
                label(x-12,v+5,f'{val:.2f}',13,'end')
                line(x,v,x+456,v,"#d7e0e6")
            for j in (1,5,10,15,20):label(pos(j,0)[0],y+174,str(j),13,'middle')
            line(x,pos(1,target)[1],x+456,pos(1,target)[1],"#875793",2,"6 4")
            for arm in ("original-a","original-b","forward-0135" if i==0 else "lateral-028","combined"):
                if (role,arm,name,1) not in indexes:continue
                pts=" ".join("%.2f,%.2f"%pos(sec,indexes[role,arm,name,sec]) for sec in range(1,21))
                dash="4 4" if arm=="original-b" else "none"
                svg.append(f'<polyline fill="none" points="{pts}" stroke="{colors[arm]}" stroke-width="2.7" stroke-dasharray="{dash}"/>')
    label(32,825,"横轴为指令发出后的秒数。浅黄色标出第5秒。第6至20秒用于比较稳态误差。两方案各按当遍实际准入场景计算。",15)
    svg.append('</g></svg>')
    (p/'tracking.svg').write_bytes(('\n'.join(svg)+'\n').encode())
if __name__=="__main__":main()
