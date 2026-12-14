"""Offline state-record reader. Pure bytes, no transport or actuator output."""
from dataclasses import dataclass
from math import isfinite, radians
from struct import Struct

WIRE=Struct('<4sBBH10I6h45f')
# Packet order is left, right, head, beak. The policy omits the beak.
INDEX=(0,1,2,3,4,10,11,12,13,5,6,7,8,9)
MASK=sum(1<<j for j in INDEX)
U32=0xffffffff

@dataclass(frozen=True)
class Sample:
    seq:int
    sample_us:int
    imu_us:int
    command_seq:int
    flags:int
    mask:int
    angles:tuple
    velocities:tuple
    targets:tuple

def decode(data):
    if len(data)!=WIRE.size:raise ValueError("size")
    x=WIRE.unpack(data)
    if x[0]!=b'DQS1' or x[1]!=1 or x[3]&~0x7fff:raise ValueError("header")
    if not all(isfinite(v) for v in x[20:]):raise ValueError("float")
    return Sample(*x[4:8],x[2],x[3],*(tuple(radians(x[k+j]) for j in INDEX) for k in (20,35,50)))

def audit(current,host_seconds,previous=None,previous_host=None):
    """Stricter offline pairing criteria than raw decoding. Never fill a missing joint."""
    reasons=[]
    if not current.flags&1:reasons.append('imu_invalid')
    if current.mask&MASK!=MASK:reasons.append('servo_missing')
    if not isfinite(host_seconds):reasons.append('host_time')
    if previous is not None:
        if (current.seq-previous.seq)&U32!=1:reasons.append('sequence')
        if previous_host is None or not isfinite(previous_host) or host_seconds<=previous_host:reasons.append('host_order')
        for field in ('sample_us','imu_us'):
            age=(getattr(current,field)-getattr(previous,field))&U32
            if not 0<age<0x80000000:reasons.append(field)
    return tuple(reasons)

def velocities(previous,raw,dt):
    """Seconds since host reception. This calculation uses neither MCU nor IMU time."""
    if not isfinite(dt) or dt<=0:raise ValueError("interval")
    if previous is None or dt>.1:return tuple(raw)
    if len(previous)!=14 or len(raw)!=14:raise ValueError("width")
    weight=.4**(max(.001,min(.1,dt))/.01)
    return tuple(a*weight+b*(1-weight) for a,b in zip(previous,raw))
