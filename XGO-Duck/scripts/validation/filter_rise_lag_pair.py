"""Single change: ramp the correction only if both readings are stale."""
from filter_rise_gyro_fork import selective
from filter_rise_switch_response import gradual

def paired(samples,ages):
    # When gravity is fresh, keep the proven gyro-only calculation unchanged.
    if ages is not None and len(ages)==3 and tuple(ages[-1])==(1,1):
        return gradual(samples,ages)
    value,on=selective(samples,ages)
    return value,on,float(on)
