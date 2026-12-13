"""Read archived sources only. No imports from the device application."""
from pathlib import Path
import ast,hashlib,io,json,struct,tarfile,zipfile,re
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/board-support-audit'
RANGES={'sketch/protocol.h':[(5,5),(59,67)],'sketch/sketch.ino':[(86,91),(700,734),(763,767)],
    'sketch/scs_bus.h':[(222,239)],'python/wire.py':[(6,6),(58,75),(93,103)],'python/controller.py':[(21,27),(365,390),(759,765),(1436,1436)],
    'python/proc.py':[(49,82)],'python/rl_core.py':[(12,16),(27,31),(46,56),(112,122),(163,184)],'python/policy.py':[(89,103)]}
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    cfg=json.loads((ROOT/'configs/experiments/board_support_audit.json').read_bytes())
    file=ROOT/cfg['package']
    with file.open('rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==cfg['sha256']
    src={};evidence={}
    with zipfile.ZipFile(file) as z:
        member,=[p for p in z.namelist() if p.endswith('.ard')]
        with tarfile.open(fileobj=io.BytesIO(z.read(member))) as t:
            for path,intervals in RANGES.items():
                name,=[n for n in t.getnames() if n.endswith('/src/'+path)]
                raw=t.extractfile(name).read()
                src[path]=raw.decode('utf-8-sig')
                evidence[path]=dict(sha256=sha(raw),source=name,lines=intervals)
    def constant(tree,key):
        n,=[s.value for s in tree.body if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name) and s.targets[0].id==key]
        return ast.literal_eval(n)
    core=ast.parse(src['python/rl_core.py']);wire=ast.parse(src['python/wire.py'])
    fn,=[s for s in core.body if isinstance(s,ast.FunctionDef) and s.name=='build_obs']
    slots=[]
    for stmt in fn.body:
        if isinstance(stmt,ast.Assign):
            for n in ast.walk(stmt.targets[0]):
                if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=='obs':
                    slots.append([n.slice.lower.value,n.slice.upper.value,ast.unparse(stmt.value)])
    assert [i for a,b,_ in slots for i in range(a,b)]==list(range(61))
    h=src['sketch/protocol.h']
    packet=h.split(' StatePacket {')[1].split('};')[0]
    fields=[];fmt='<'
    for row in packet.strip().splitlines():
        typ,items=row.strip().rstrip(';').split(maxsplit=1)
        for item in items.split(','):
            key,qty=re.fullmatch(r'(\w+)(?:\[(\d+)\])?',item.strip()).groups()
            count=int(qty or 1);fields.append([key,typ,count,struct.calcsize(fmt)])
            fmt+=str(count)+dict(char='s',uint8_t='B',uint16_t='H',uint32_t='I',int16_t='h',float='f')[typ]
    abi,=[ast.literal_eval(s.value.args[0]) for s in wire.body if isinstance(s,ast.Assign) and getattr(s.targets[0],'id',None)=='STATE']
    assert abi=='<4sBBH10I6h45f' and struct.calcsize(abi)==struct.calcsize(fmt)==240
    sample=[b'DQS1',1,1,32767,*range(10),*range(6),*range(45)]
    assert struct.pack(abi,*sample)==struct.pack(fmt,*sample)
    rx,=[s for s in wire.body if isinstance(s,ast.ClassDef) and s.name=='Feedback']
    feedback=[a.target.id for a in rx.body if isinstance(a,ast.AnnAssign)]
    assert len(feedback)==len(fields)-2
    assert 'CONTROL_PERIOD = 1.0 / 50.0' in src['python/controller.py'] and 'TICK_US = 10000;' in h
    for path,terms in {'sketch/sketch.ino':['readAllState();','s.imuUs = sampledImu.sampleUs','s.velocity[i] = motors[i].fbVelDeg'],
        'python/proc.py':['imu_now > self._last_imu_t','imu_dt=imu_dt, update_imu=new_imu'],
        'python/controller.py':['timestamp=now, imu_timestamp=self._imu_source_time','selected.infer('],
        'python/rl_core.py':['self.vel_alpha ** (velocity_dt / FEEDBACK_PERIOD)']}.items():
        assert all(v in src[path] for v in terms)
    info=dict(package=cfg['sha256'],sources=evidence,wire_format=abi,size=struct.calcsize(fmt),state_fields=fields,feedback=feedback,
        motor_ids=constant(core,'MOTOR_IDS'),policy_ids=constant(core,'POLICY_IDS'),observation=slots,
        velocity_alpha=constant(core,'VEL_ALPHA'),reference_interval_s=constant(core,'FEEDBACK_PERIOD'),control_period_s=.02,
        hardware_io=False,physical_measurements=0)
    (OUT/'source-map.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    print('PASS',len(src),'files',len(fields),'fields',struct.calcsize(fmt),'bytes',slots)
if __name__=='__main__':main()
