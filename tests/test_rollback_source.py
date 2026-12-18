from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.rollback_source import apply_rollback, plan_rollback


class RollbackSourceTests(unittest.TestCase):
    def test_plan_and_apply_mirror_only_source_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backup = root / "backup"
            target = root / "target"
            (backup / "rethlas_step5").mkdir(parents=True)
            (backup / "tests").mkdir(parents=True)
            (backup / "rethlas_step5" / "old.py").write_text("old", encoding="utf-8")
            (backup / "tests" / "test_old.py").write_text("test", encoding="utf-8")
            (backup / "README.md").write_text("readme", encoding="utf-8")
            (target / "rethlas_step5").mkdir(parents=True)
            (target / "tests").mkdir(parents=True)
            (target / "rethlas_step5" / "new.py").write_text("new", encoding="utf-8")
            (target / "README.md").write_text("changed", encoding="utf-8")
            (target / "offline_runs").mkdir()
            (target / "offline_runs" / "keep.txt").write_text("keep", encoding="utf-8")

            plan = plan_rollback(backup, target)
            self.assertIn("rethlas_step5/new.py", plan["delete"])
            self.assertIn("rethlas_step5/old.py", plan["copy"])
            apply_rollback(plan)

            self.assertEqual((target / "rethlas_step5" / "old.py").read_text(encoding="utf-8"), "old")
            self.assertFalse((target / "rethlas_step5" / "new.py").exists())
            self.assertEqual((target / "README.md").read_text(encoding="utf-8"), "readme")
            self.assertEqual((target / "offline_runs" / "keep.txt").read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
