"""Reuse the paired timing, actuator tracking, video and independent score checks."""
import argparse
from unittest.mock import patch
import test_getup_terminal_height_reserve as stage
import review_getup_self_contact_physical as score
import measure_self_contact_physical as tracking
import render_getup_self_contact_physical as render
import check_self_contact_physical_tables as tables


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('score','tracking','video','verify'))
    action=parser.parse_args().action
    if action=='verify':
        with patch.object(tables,'OUT',stage.REPORT):tables.main()
        return
    module={'score':score,'tracking':tracking,'video':render}[action]
    replace=dict(KEY=stage.KEY,REPORT=stage.REPORT,ROLES=stage.ROLES)
    if action=='video':replace['NAMES']=('Current route','Original height 1','Original height 2','Height +8 mm')
    with patch.multiple(module,**replace):module.main()


if __name__=='__main__':main()
