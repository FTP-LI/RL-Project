"""Apply the existing actuator readback and fixed-eight scorer to the reversal gate."""
from unittest.mock import patch

import score_supported_yaw_damping as scorer
import test_getup_reversal_yaw_damping as stage


if __name__ == "__main__":
    with patch.object(scorer, "stage", stage):
        scorer.main()
