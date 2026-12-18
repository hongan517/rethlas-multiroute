import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_wsl_safe_fs_checker_runs_without_worker_or_network(tmp_path):
    output = tmp_path / "wsl_safe_fs.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/check_wsl_safe_fs.py"),
        "--safe-fs",
        str(ROOT / "rethlas_step5/safe_fs.py"),
        "--output",
        str(output),
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["real_worker_starts"] == 0
    assert report["network_requests"] == 0
    assert all(value is not False for value in report["checks"].values())
    assert report["checks"]["symlink_rejected"] in (True, None)
