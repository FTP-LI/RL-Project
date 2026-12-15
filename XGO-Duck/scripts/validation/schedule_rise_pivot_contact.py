"""The two recording intervals may overlap. Record a solve once, but index it in both views."""
def schedule(clock,window=(360,424)):
    first=range(clock,clock+10)
    force=range(*window)
    return sorted(set(first)|set(force))

if __name__=='__main__':
    for clock in range(340,361):
        k=schedule(clock)
        observed=[t for t in range(clock,550) if t<clock+10 or 360<=t<424]
        assert k==observed and k[:10]==list(range(clock,clock+10))
        assert [t for t in k if 360<=t<424]==list(range(360,424))
    assert [5*len(schedule(t)) for t in [347,347,343,351]]==[370,370,370,365]
    print('Verified 21 capture schedules, including the 365-sample overlap at 351.')
