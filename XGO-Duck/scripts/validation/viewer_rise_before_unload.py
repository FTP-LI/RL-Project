"""Self-contained read-only timeline. Requires no server and never accesses hardware."""
from extract_rise_before_unload import *
roles=['selected-first','selected-repeat','phase-a','phase-b']
data=rows(out/'commands.csv')
subjects=sorted({int(r['world']) for r in data})
table={}
for w in subjects:
    table[w]=[]
    for role in roles:
        seq=[r for r in data if r['role']==role and int(r['world'])==w]
        assert [int(r['k']) for r in seq]==list(range(330,431))
        table[w].append([[round(float(r[key]),6) for key in ('pitch','side','left','right','normal','received','angle','risk')]+
            [int(abs(float(r['received'])-float(r['normal']))>2e-5)] for r in seq])
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>左髋俯仰改令逐拍复查</title>
<style>body{font:16px/1.6 system-ui,sans-serif;background:#edf3f5;color:#183654;max-width:1040px;margin:auto;padding:20px}
header{color:#046c72;letter-spacing:.12em}h1{margin:.1em 0;font-size:28px}
section{background:white;border-radius:14px;margin:16px 0;padding:20px;overflow-x:auto}
button,select{font:inherit;border-radius:8px;padding:7px 14px;border:1px solid #b9cdd4;background:white;color:#173e61;margin-right:5px;cursor:pointer}
button:hover{background:#d9eeee}input{width:95%;accent-color:#087688}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:8px;border-bottom:1px solid #dfe8eb}td:first-child,th:first-child{text-align:left}
tr.changed{background:#ffe9cc;color:#873521}svg{width:100%;min-width:540px}
strong{color:#9a4117}p{margin:.55em 0}</style>
<header>XGO-Duck　/　起身与站立</header><h1>看清左髋俯仰哪一拍改变了</h1>
<p>先选择编号，再跳到改令时刻。橙色行表示实际目标发生变化。改变目标后，到下一拍才可能看到姿态响应。</p>
<section><select id="world" aria-label="场景编号"></select><button id="back">上一拍</button><button id="next">下一拍</button><button id="jump">下一次改令</button><button id="score">评分起点</button>
<p><b id="now"></b>　<span id="note"></span></p>
<input type="range" min="330" max="430" value="395" id="tick" aria-label="控制步">
<table><thead><tr><th>组别</th><th>前后°</th><th>左右°</th><th>左脚</th><th>右脚</th><th>原始目标</th><th>实发目标</th><th>实测角</th><th>提示</th></tr></thead><tbody id="result"></tbody></table>
<p>脚载荷取体重百分比。左髋俯仰角度单位为rad。原始目标是这一遍在当前状态给出的值。原控制两行只演示预警。</p></section>
<section><b>前后投影角</b>　<span id="legend"></span><svg viewBox="0 0 960 270" id="plot" role="img" aria-label="各组前后投影角"></svg>
<p>竖线是所选时刻，深色虚线标记5°。交接后第12至33拍内，左髋俯仰目标首次由增加转为减小时，若已到第30拍且前倾达到5°，则显示提示。头部未接触且双脚各承担至少10%体重时，候选仅在这一拍保持前值。</p></section>
<p>用左右方向键逐拍比较。<a href="trial.mp4">同步慢放</a>　<a href="commands.csv">逐拍数据</a></p>
<script>
const data=DATASET, labels=['原控制甲','原控制乙','左髋俯仰对照甲','左髋俯仰对照乙'],colors=['#1853a0','#047563','#c5430c','#7052b2'];
const el=id=>document.getElementById(id), w=el('world'), t=el('tick');
for(let id in data)w.add(new Option(id+'号',id));
el('legend').innerHTML=labels.map((s,i)=>'<span style="color:'+colors[i]+'">━ '+s+'</span>').join('　');
function show(step){
 t.value=Math.max(330,Math.min(430,step));let k=+t.value,n=k-330,arr=data[w.value];
 el('now').textContent='第'+k+'步　距评分起点'+((k-401)*20)+'ms';
 el('note').textContent=arr.some(a=>a[n][8])?'本拍已改令':arr.some(a=>a.some(b=>b[8]))?'可跳至实际改令':'该编号没有实际改令';
 el('result').innerHTML=arr.map((a,i)=>{
 let v=a[n];let cols=[labels[i],...v.slice(0,2).map(x=>x.toFixed(1)),...v.slice(2,4).map(x=>(100*x).toFixed(1)+'%'),...v.slice(4,7).map(x=>x.toFixed(3)),v[7]?'是':'否'];
 return '<tr class="'+(v[8]?'changed':'')+'"><td>'+cols.join('</td><td>')+'</td></tr>'}).join('');
 let all=arr.flat().map(v=>v[0]),lo=Math.floor(Math.min(-10,...all)/10)*10,hi=Math.ceil(Math.max(20,...all)/10)*10;
 const x=j=>54+j*8.7,y=v=>225-200*(v-lo)/(hi-lo);
 let s='';
 for(let v=lo;v<=hi;v+=5)s+='<path d="M54 '+y(v)+'h870" stroke="'+(v==5?'#935410':'#d4e0e7')+'" stroke-dasharray="5 4"/><text x="5" y="'+(y(v)+5)+'">'+v+'°</text>';
 for(let j=0;j<=100;j+=10)s+='<text x="'+(x(j)-12)+'" y="250">'+(330+j)+'</text>';
 for(let i=0;i<4;i++)s+='<polyline fill="none" stroke="'+colors[i]+'" stroke-width="2.5" points="'+arr[i].map((v,j)=>x(j)+','+y(v[0])).join(' ')+'"/>';
 el('plot').innerHTML=s+'<path d="M'+x(n)+' 17v212" stroke="#152939" stroke-width="2"/>';
}
function jump(){
 const a=data[w.value],hits=a[0].map((v,j)=>330+j).filter(k=>a.some(b=>b[k-330][8]));
 show(hits.find(k=>k>+t.value)??hits[0]??+t.value)
}
w.onchange=()=>show(395);t.oninput=()=>show(+t.value);
el('back').onclick=()=>show(+t.value-1);el('next').onclick=()=>show(+t.value+1);
el('jump').onclick=jump;el('score').onclick=()=>show(401);
document.onkeydown=e=>{if(e.target===t||e.target===w)return;if(e.key==='ArrowLeft')show(+t.value-1);if(e.key==='ArrowRight')show(+t.value+1)};
w.value='297';show(395);jump()
</script></html>""".replace("DATASET",json.dumps(table,separators=(',',':'),allow_nan=False))
f=out/'review.html'
if '--write' in sys.argv:f.write_bytes(html.encode())
assert f.read_text(encoding='utf8')==html
print('Verified 4040 controller rows in the offline viewer')
