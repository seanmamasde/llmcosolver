"""Linux ownership for detached collectors and their worker processes."""

import ctypes
import os
import signal


def parent_death_signal(parent):
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "cannot set parent-death signal")
    if os.getppid() != parent:
        os.kill(os.getpid(), signal.SIGTERM)
