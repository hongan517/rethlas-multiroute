from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


GENERATION_ROOT = Path(__file__).resolve().parents[2]
sys.path = [entry for entry in sys.path if Path(entry or ".").resolve() != GENERATION_ROOT]
import mcp  # noqa: E402
sys.path.insert(0, str(GENERATION_ROOT))

from step5 import worker  # noqa: E402


class FakeResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self) -> bytes:
        return json.dumps({"verdict": "correct"}).encode("utf-8")


class WorkerVerifyTimeoutTests(unittest.TestCase):
    def test_verify_proof_passes_http_timeout_to_opener(self) -> None:
        opener = unittest.mock.Mock()
        opener.open.return_value = FakeResponse()
        with patch.object(worker.urllib.request, "build_opener", return_value=opener):
            result = worker.verify_proof("statement", "proof", http_timeout_seconds=930)
        self.assertEqual(result["http_status"], 200)
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 930)

    def test_verify_proof_rejects_non_positive_http_timeout(self) -> None:
        with self.assertRaises(ValueError):
            worker.verify_proof("statement", "proof", http_timeout_seconds=0)


if __name__ == "__main__":
    unittest.main()
