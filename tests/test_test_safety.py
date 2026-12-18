from __future__ import annotations

import importlib
import os
import unittest
from unittest.mock import patch

from tests import test_protocol


class RealWorkerTestSafetyTests(unittest.TestCase):
    def test_real_worker_tests_are_skipped_unless_explicitly_enabled(self) -> None:
        names = (
            "test_worker_client_artifact_and_publish_methods",
            "test_worker_client_starts_real_mcp_and_loads_problem",
            "test_worker_client_verify_rejects_empty_statement",
        )
        with patch.dict(os.environ, {}, clear=True):
            module = importlib.reload(test_protocol)
            for name in names:
                with self.subTest(name=name):
                    method = getattr(module.ProtocolTests, name)
                    self.assertTrue(getattr(method, "__unittest_skip__", False), name)


if __name__ == "__main__":
    unittest.main()
