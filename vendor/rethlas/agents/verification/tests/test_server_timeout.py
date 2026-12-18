from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from api import server


class ServerTimeoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results_root = Path(self.tmp.name)
        patcher = patch.object(server, "RESULTS_ROOT", self.results_root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_timeout_returns_report_if_written_at_boundary(self) -> None:
        run_id = "20261217T000000Z_abc123"
        results_dir = self.results_root / run_id
        results_dir.mkdir(parents=True)
        payload = {"verdict": "correct", "verification_report": {"critical_errors": [], "gaps": []}}
        (results_dir / "verification.json").write_text(json.dumps(payload), encoding="utf-8")
        timeout = subprocess.TimeoutExpired(cmd="codex", timeout=900)
        with patch.object(server.subprocess, "run", side_effect=timeout):
            result = server.run_codex_verification(run_id, "statement", "proof")
        self.assertEqual(result, payload)

    def test_default_codex_timeout_is_900(self) -> None:
        env = dict(os.environ)
        env.pop("CODEX_TIMEOUT_SECONDS", None)
        output = subprocess.check_output(
            [sys.executable, "-c", "from api import server; print(server.CODEX_TIMEOUT_SECONDS)"],
            cwd=str(server.REPO_ROOT),
            env=env,
            text=True,
        )
        self.assertEqual(int(output.strip()), 900)

    def test_timeout_without_report_still_returns_504(self) -> None:
        timeout = subprocess.TimeoutExpired(cmd="codex", timeout=900)
        with patch.object(server.subprocess, "run", side_effect=timeout):
            with self.assertRaises(HTTPException) as raised:
                server.run_codex_verification("20261217T000000Z_def456", "statement", "proof")
        self.assertEqual(raised.exception.status_code, 504)


if __name__ == "__main__":
    unittest.main()
