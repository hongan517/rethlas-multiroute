from __future__ import annotations

import unittest
from pathlib import Path

from rethlas_step5.paths import PathConfinementError, confine_output_dir, validate_path_component


class PathSafetyTests(unittest.TestCase):
    def test_path_components_reject_traversal_separators_and_reserved_names(self) -> None:
        for value in ("../x", "a/b", "a\\b", ".", "..", "a..b", "x.", "x ", "CON", "con.txt", "COM1.log", "LPT9.md"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_path_component(value, "problem_id")
        for value in ("V1_04", "paper_V1_04", "run-2026.12"):
            with self.subTest(value=value):
                self.assertEqual(validate_path_component(value, "run_id"), value)

    def test_output_confinement_uses_resolved_paths(self) -> None:
        root = Path.cwd()
        allowed = confine_output_dir(root, root / "offline_runs" / "preview")
        self.assertTrue(allowed.is_relative_to(root / "offline_runs"))
        with self.assertRaises(PathConfinementError):
            confine_output_dir(root, root / "runs" / "preview")


if __name__ == "__main__":
    unittest.main()
