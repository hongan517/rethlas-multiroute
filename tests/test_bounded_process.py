import subprocess
import sys
import time

import pytest

from rethlas_step5.bounded_process import BoundedProcess


def test_bounded_process_terminates_and_reaps_long_running_child():
    process = BoundedProcess([sys.executable, "-c", "import time; time.sleep(30)"])
    process.start()
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        process.communicate(timeout=0.25)
    assert time.monotonic() - started < 8
    assert process.returncode is not None
    assert process.exit_at is not None
    assert process.terminate_requested_at is not None


def test_bounded_process_wait_keeps_stdin_open_until_timeout():
    process = BoundedProcess([sys.executable, "-c", "import time; time.sleep(30)"])
    process.start()
    with pytest.raises(subprocess.TimeoutExpired):
        process.wait(timeout=0.25)
    assert process.returncode is not None
    assert process.terminate_requested_at is not None
