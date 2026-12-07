"""Use measured yaw as proportional damping at the loaded right hip during standing transfer."""
import numpy as np

def correction(yaw,dt):
    # The right hip has positive yaw-acceleration sensitivity in this support window.
    # Do not move the nominal target inside the 0.30 rad/s deadband.
    return -np.sign(yaw)*min(.04,dt*max(abs(yaw)-.30,0.))
