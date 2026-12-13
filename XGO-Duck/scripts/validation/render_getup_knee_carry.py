"""Reuse the original movie layout and compare only the extra held commands."""
from unittest.mock import patch
import render_getup_knee_history as replay

if __name__=="__main__":
    stage="getup-standing-knee-carry"
    with patch.multiple(replay,STAGE=stage,OUT=replay.OUT.parent/stage,
                        LABELS=["One packet A","One packet B","Hold to tracking"]):
        replay.main()
