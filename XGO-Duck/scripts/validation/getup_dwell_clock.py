"""Map actual control ticks to the original path after removing only stationary dwell ticks."""
import numpy as np


def path_control(k, shorten):
    if not shorten or k < 331:
        return k
    if k < 343:
        return k + 4
    return k + 32


def verify_path(poses):
    # 175 is the first path command. Both skipped spans repeat the preceding target.
    for start,stop in ((331,335),(347,375)):
        np.testing.assert_allclose(poses[start-175:stop-175],
            np.broadcast_to(poses[start-176],poses[start-175:stop-175].shape),atol=1e-7,rtol=0)
