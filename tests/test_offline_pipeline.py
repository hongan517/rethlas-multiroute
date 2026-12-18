from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rethlas_step5 import offline_pipeline
from rethlas_step5.offline_pipeline import _base_packet, _build_v6_04_gap, _library, _queue_category, _recovery_rows, _subproblem_store, build_offline_previews, validate_history_index, verify_source_manifest
from rethlas_step5.paths import PathConfinementError


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class OfflinePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        source = PROJECT_ROOT / "offline_runs" / "replay_20261217_fixed_A"
        if not (source / "history_index.json").exists():
            raise unittest.SkipTest("private historical artifact excluded from public checkout")
        cls._history_tmp = tempfile.TemporaryDirectory()
        cls.history_index = Path(cls._history_tmp.name) / "history_index.json"
        cls.history_index.write_bytes((source / "history_index.json").read_bytes())
        manifest = json.loads((source / "source_manifest.json").read_text(encoding="utf-8"))
        raw = cls.history_index.read_bytes()
        manifest["__history_index__"] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        (cls.history_index.parent / "source_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._history_tmp.cleanup()

    def build(self, root: Path):
        return build_offline_previews(PROJECT_ROOT, self.history_index, root, output_root=root.parent)

    def test_source_manifest_verification_rejects_missing_corrupt_and_escaping_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.txt"
            source.write_text("original", encoding="utf-8")
            manifest_path = root / "source_manifest.json"
            entry = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "bytes": source.stat().st_size}
            manifest_path.write_text(json.dumps({"source.txt": entry}), encoding="utf-8")
            verify_source_manifest(root, manifest_path)
            source.write_text("tampered", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_source_manifest(root, manifest_path)
            source.unlink()
            with self.assertRaises(ValueError):
                verify_source_manifest(root, manifest_path)
            manifest_path.write_text(json.dumps({"../outside.txt": entry}), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_source_manifest(root, manifest_path)

    def copy_history_index(self, root: Path) -> Path:
        index_dir = root / "replay"
        index_dir.mkdir(parents=True)
        index_path = index_dir / "history_index.json"
        index_path.write_bytes(self.history_index.read_bytes())
        (index_dir / "source_manifest.json").write_bytes((self.history_index.parent / "source_manifest.json").read_bytes())
        return index_path

    def test_pipeline_rejects_missing_history_index_binding_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index_path = self.copy_history_index(root)
            manifest_path = index_path.parent / "source_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop("__history_index__")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            output = root / "preview"
            with self.assertRaisesRegex(ValueError, "history index"):
                build_offline_previews(PROJECT_ROOT, index_path, output, output_root=root)
            self.assertFalse(output.exists())

    def test_pipeline_rejects_tampered_history_index_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index_path = self.copy_history_index(root)
            index = json.loads(index_path.read_text(encoding="utf-8"))
            view = next(item for item in index["problems"] if item["problem_id"] == "V4_05")
            view["review"]["final"].update({"status": "approved", "current_version_status": "approved"})
            index_path.write_text(json.dumps(index), encoding="utf-8")
            output = root / "preview"
            with self.assertRaisesRegex(ValueError, "history index"):
                build_offline_previews(PROJECT_ROOT, index_path, output, output_root=root)
            self.assertFalse(output.exists())

    def test_validate_history_index_rejects_incomplete_or_ambiguous_views(self) -> None:
        valid = json.loads(self.history_index.read_text(encoding="utf-8"))
        cases = {}
        empty = copy.deepcopy(valid)
        empty["problems"] = []
        cases["empty"] = empty
        missing_statistics = copy.deepcopy(valid)
        missing_statistics.pop("statistics")
        cases["missing_statistics"] = missing_statistics
        incomplete_statistics = copy.deepcopy(valid)
        incomplete_statistics["statistics"].pop("gpt_tasks")
        cases["incomplete_statistics"] = incomplete_statistics
        duplicate = copy.deepcopy(valid)
        duplicate["problems"].append(copy.deepcopy(duplicate["problems"][0]))
        cases["duplicate_problem_id"] = duplicate
        invalid_id = copy.deepcopy(valid)
        invalid_id["problems"][0]["problem_id"] = "../escape"
        cases["invalid_problem_id"] = invalid_id
        missing_view_field = copy.deepcopy(valid)
        missing_view_field["problems"][0].pop("review")
        cases["missing_view_field"] = missing_view_field
        null_statement = copy.deepcopy(valid)
        null_statement["problems"][0]["artifact"]["statement_sha256"] = None
        cases["null_statement_hash"] = null_statement
        empty_statement = copy.deepcopy(valid)
        empty_statement["problems"][0]["artifact"]["statement_sha256"] = ""
        cases["empty_statement_hash"] = empty_statement
        for name, index in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    validate_history_index(index)

    def test_pipeline_verifies_manifest_before_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            index_dir = project / "offline_runs" / "replay"
            index_dir.mkdir(parents=True)
            index_path = index_dir / "history_index.json"
            index_path.write_text(json.dumps({"problems": [], "statistics": {}, "missing_sources": []}), encoding="utf-8")
            (index_dir / "source_manifest.json").write_text(json.dumps({"missing.txt": {"sha256": "0" * 64, "bytes": 1}}), encoding="utf-8")
            output = project / "offline_runs" / "preview"
            with self.assertRaises(ValueError):
                build_offline_previews(project, index_path, output)
            self.assertFalse(output.exists())

    def test_pipeline_isolates_missing_or_corrupt_required_pack_artifacts(self) -> None:
        for failure in (FileNotFoundError("missing draft"), json.JSONDecodeError("corrupt draft", "", 0)):
            with self.subTest(failure=type(failure).__name__), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "out"
                with patch("rethlas_step5.offline_pipeline.build_v6_01_dependency_pack", side_effect=failure):
                    report = self.build(root)
                self.assertEqual(report["status"], "completed")
                self.assertEqual(report["packs"]["V6_01"]["status"], "blocked")
                self.assertTrue((root / "packs" / "V6_01" / "error.json").is_file())
                self.assertTrue((root / "packs" / "V5_03" / "review_packet.json").is_file())

    def test_pipeline_rejects_history_index_without_schema_or_statement_hash_key(self) -> None:
        cases = [
            {"problems": [], "statistics": {}},
            {"schema_version": 1, "problems": [{"problem_id": "P1", "artifact": {}}], "statistics": {}},
        ]
        for index in cases:
            with self.subTest(index=index), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                project = root / "project"
                index_dir = project / "offline_runs" / "replay"
                index_dir.mkdir(parents=True)
                index_path = index_dir / "history_index.json"
                index_path.write_text(json.dumps(index), encoding="utf-8")
                raw = index_path.read_bytes()
                (index_dir / "source_manifest.json").write_text(
                    json.dumps({"__history_index__": {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}}),
                    encoding="utf-8",
                )
                output = project / "offline_runs" / "preview"
                with self.assertRaisesRegex(ValueError, "history index"):
                    build_offline_previews(project, index_path, output)
                self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, "history index"):
            offline_pipeline.validate_history_index(
                {"schema_version": 1, "problems": [{"problem_id": "P1", "artifact": {"statement_sha256": None}}]}
            )

    def test_pipeline_records_history_index_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            report = self.build(root)
            self.assertEqual(
                report["history_index_sha256"],
                hashlib.sha256(self.history_index.read_bytes()).hexdigest(),
            )

    def test_pipeline_isolates_wrong_shaped_library_per_problem(self) -> None:
        original_library = offline_pipeline._library

        def load_library(project_root, problem_id):
            if problem_id == "V4_03":
                raise ValueError("expected object in lemma_library/V4_03.json")
            return original_library(project_root, problem_id)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            with patch("rethlas_step5.offline_pipeline._library", side_effect=load_library):
                report = self.build(root)
            self.assertEqual(report["status"], "completed")
            self.assertTrue((root / "subproblems" / "V4_03" / "error.json").is_file())
            self.assertTrue((root / "subproblems" / "V4_04" / "subproblems.json").is_file())

    def test_pipeline_does_not_swallow_path_confinement_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            with patch(
                "rethlas_step5.offline_pipeline.build_v6_01_dependency_pack",
                side_effect=PathConfinementError("run_dir escapes runs/paper_V1_04"),
            ):
                with self.assertRaises(PathConfinementError):
                    self.build(root)

    def test_v6_04_gap_ignores_stale_actual_observations(self) -> None:
        index = json.loads(self.history_index.read_text(encoding="utf-8"))
        view = next(item for item in index["problems"] if item["problem_id"] == "V6_04")
        with tempfile.TemporaryDirectory() as tmp:
            gap = _build_v6_04_gap(PROJECT_ROOT, Path(tmp), view)
        self.assertEqual(gap["policy_action"], "continue_existing_policy")
        self.assertEqual(gap["repeated_no_progress_observations"], 0)
        self.assertEqual(gap["observation_sources"], [])

    def test_v6_04_gap_counts_only_current_nonpassing_observations(self) -> None:
        index = json.loads(self.history_index.read_text(encoding="utf-8"))
        view = next(item for item in index["problems"] if item["problem_id"] == "V6_04")
        for entry in view["review"]["actual"]:
            if entry["label"] in {"actual_3", "actual_4"}:
                entry["proof_sha256"] = view["artifact"]["proof_sha256"]
                entry["statement_sha256"] = view["artifact"]["statement_sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            gap = _build_v6_04_gap(PROJECT_ROOT, Path(tmp), view)
        self.assertEqual(gap["policy_action"], "stop_whole_rewrite")
        self.assertEqual(gap["repeated_no_progress_observations"], 2)
        view["review"]["actual"][-1]["verdict"] = "correct"
        with tempfile.TemporaryDirectory() as tmp:
            gap = _build_v6_04_gap(PROJECT_ROOT, Path(tmp), view)
        self.assertEqual(gap["policy_action"], "continue_existing_policy")
        self.assertEqual(gap["repeated_no_progress_observations"], 1)

    def test_v6_04_gap_required_estimate_escapes_latex_commands(self) -> None:
        index = json.loads(self.history_index.read_text(encoding="utf-8"))
        view = next(item for item in index["problems"] if item["problem_id"] == "V6_04")
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            gap = _build_v6_04_gap(PROJECT_ROOT, output_dir, view)
            persisted = json.loads((output_dir / "gaps" / "V6_04" / "gap_record.json").read_text(encoding="utf-8"))
        for record in (gap, persisted):
            estimate = record["shared_breakpoint"]["required_estimate"]
            self.assertIn("\\bigcup", estimate)
            self.assertNotIn("\b", estimate)
            self.assertFalse(any(ord(character) < 32 for character in estimate))

    def test_pipeline_output_defaults_to_offline_runs_confinement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "outside"
            with self.assertRaises(ValueError):
                build_offline_previews(PROJECT_ROOT, self.history_index, outside)
            self.assertFalse(outside.exists())
            allowed = build_offline_previews(PROJECT_ROOT, self.history_index, outside, output_root=tmp)
            self.assertEqual(allowed["status"], "completed")

    def test_subproblem_store_uses_parent_remaining_request_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = json.loads(self.history_index.read_text(encoding="utf-8"))
            view = copy.deepcopy(next(item for item in index["problems"] if item["problem_id"] == "V6_04"))
            view["execution"]["budgets"].update({"step5_max": 100, "step5_used": 36})
            store = _subproblem_store(PROJECT_ROOT, root, view)
            self.assertEqual(store.state["policy"]["request_budget"], 64)
            self.assertTrue(store.state["policy"]["shared_parent_budget"])

    def test_v6_04_no_progress_gap_is_derived_from_persisted_observations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = json.loads(self.history_index.read_text(encoding="utf-8"))
            view = copy.deepcopy(next(item for item in index["problems"] if item["problem_id"] == "V6_04"))
            view["review"]["actual"] = [record for record in view["review"]["actual"] if record["label"] == "actual_3"]
            view["review"]["actual"][0]["proof_sha256"] = view["artifact"]["proof_sha256"]
            view["review"]["actual"][0]["statement_sha256"] = view["artifact"]["statement_sha256"]
            gap = _build_v6_04_gap(PROJECT_ROOT, root, view)
            self.assertEqual(gap["repeated_no_progress_observations"], 1)
            self.assertNotEqual(gap["policy_action"], "stop_whole_rewrite")

    def test_v6_04_gap_observation_replay_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = json.loads(self.history_index.read_text(encoding="utf-8"))
            view = copy.deepcopy(next(item for item in index["problems"] if item["problem_id"] == "V6_04"))
            for record in view["review"]["actual"]:
                if record["label"] in {"actual_3", "actual_4"}:
                    record["proof_sha256"] = view["artifact"]["proof_sha256"]
                    record["statement_sha256"] = view["artifact"]["statement_sha256"]
            first = _build_v6_04_gap(PROJECT_ROOT, root, view)
            second = _build_v6_04_gap(PROJECT_ROOT, root, view)
            self.assertEqual(first["repeated_no_progress_observations"], 2)
            self.assertEqual(second["repeated_no_progress_observations"], 2)
            store = _subproblem_store(PROJECT_ROOT, root / "subproblems" / "V6_04", view)
            self.assertEqual(len(store.list()[0]["history"]), 2)

    def test_v6_04_gap_requires_an_explicit_nonpassing_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = json.loads(self.history_index.read_text(encoding="utf-8"))
            view = copy.deepcopy(next(item for item in index["problems"] if item["problem_id"] == "V6_04"))
            for record in view["review"]["actual"]:
                if record["label"] in {"actual_3", "actual_4"}:
                    record["proof_sha256"] = view["artifact"]["proof_sha256"]
                    record["statement_sha256"] = view["artifact"]["statement_sha256"]
                    record["verdict"] = None
            gap = _build_v6_04_gap(PROJECT_ROOT, root, view)
            self.assertEqual(gap["policy_action"], "continue_existing_policy")
            self.assertEqual(gap["repeated_no_progress_observations"], 0)
            self.assertEqual(gap["observation_sources"], [])

    def test_v6_04_gap_drops_persisted_observations_after_version_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = json.loads(self.history_index.read_text(encoding="utf-8"))
            view = copy.deepcopy(next(item for item in index["problems"] if item["problem_id"] == "V6_04"))
            for record in view["review"]["actual"]:
                if record["label"] in {"actual_3", "actual_4"}:
                    record["proof_sha256"] = view["artifact"]["proof_sha256"]
                    record["statement_sha256"] = view["artifact"]["statement_sha256"]
            first = _build_v6_04_gap(PROJECT_ROOT, root, view)
            self.assertEqual(first["policy_action"], "stop_whole_rewrite")
            view["artifact"]["proof_sha256"] = "f" * 64
            second = _build_v6_04_gap(PROJECT_ROOT, root, view)
            self.assertEqual(second["policy_action"], "continue_existing_policy")
            self.assertEqual(second["repeated_no_progress_observations"], 0)

    def test_recovery_rows_label_stale_review_evidence_as_historical(self) -> None:
        index = json.loads(self.history_index.read_text(encoding="utf-8"))
        view = copy.deepcopy(next(item for item in index["problems"] if item["problem_id"] == "V1_04"))
        view["artifact"]["proof_sha256"] = "f" * 64
        view["artifact"]["statement_sha256"] = "e" * 64
        view["review"]["final"].update({"status": "approved", "current_version_status": "stale"})
        evidence = _recovery_rows({"V1_04": view})[0]["review_evidence"]
        self.assertIn("stale_historical_actual", evidence)
        self.assertIn("stale_historical_final=approved", evidence)
        self.assertNotIn("; final=approved", evidence)

    def test_base_packet_preserves_conditional_assumptions_statement_and_proof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "paper_P1" / "auto_R1"
            run_dir.mkdir(parents=True)
            proof = "conditional proof"
            draft = {"proof": proof, "proof_status": "conditional", "conditional_assumptions": ["H1"]}
            (run_dir / "draft.json").write_text(json.dumps(draft), encoding="utf-8")
            (root / "lemma_library").mkdir()
            (root / "lemma_library" / "P1.json").write_text(
                json.dumps({"problem_id": "P1", "original_statement": "P=>Q", "dependencies": [], "actual_assumptions": []}),
                encoding="utf-8",
            )
            view = {
                "problem_id": "P1",
                "run_id": "R1",
                "run_dir": "runs/paper_P1/auto_R1",
                "artifact": {"version": "v1", "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest()},
                "dependencies": {"packet_suggested": [], "body_references": [], "draft_declared": [], "original_assumptions": [], "extra_assumptions": ["H1"]},
                "review": {"final": {"status": "not_executed"}},
            }
            packet = _base_packet(root, view)
            self.assertEqual(packet["assumptions"], ["H1"])
            self.assertEqual(packet["proof"], proof)
            self.assertIn("H1", packet["candidate_statement"])
            self.assertIn("H1", packet["review_statement"])
            self.assertIn("H1", packet["final_statement"])
            self.assertEqual(packet["review_statement_sha256"], hashlib.sha256(packet["review_statement"].encode("utf-8")).hexdigest())

    def test_library_requires_matching_problem_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "lemma_library").mkdir()
            (root / "lemma_library" / "P1.json").write_text(
                json.dumps({"problem_id": "P2", "original_statement": "P=>Q"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "problem_id"):
                _library(root, "P1")

    def test_base_packet_rejects_wrong_shaped_draft_per_problem(self) -> None:
        for draft in ([], "scalar", 7, None):
            with self.subTest(draft=draft), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_dir = root / "runs" / "paper_P1" / "auto_R1"
                run_dir.mkdir(parents=True)
                (run_dir / "draft.json").write_text(json.dumps(draft), encoding="utf-8")
                (root / "lemma_library").mkdir()
                (root / "lemma_library" / "P1.json").write_text(
                    json.dumps({"problem_id": "P1", "original_statement": "P=>Q", "dependencies": []}),
                    encoding="utf-8",
                )
                view = {
                    "problem_id": "P1",
                    "run_id": "R1",
                    "run_dir": "runs/paper_P1/auto_R1",
                    "artifact": {"version": "v1"},
                    "dependencies": {"packet_suggested": [], "body_references": [], "draft_declared": [], "original_assumptions": [], "extra_assumptions": []},
                    "review": {"final": {"status": "not_executed"}},
                }
                with self.assertRaisesRegex(ValueError, "expected object"):
                    _base_packet(root, view)

    def test_queue_does_not_treat_stale_final_approval_as_current(self) -> None:
        view = {
            "problem_id": "P1",
            "artifact": {"kind": "complete_candidate"},
            "review": {"final": {"status": "approved", "current_version_status": "stale"}, "actual": []},
            "execution": {"technical_failures": []},
        }
        self.assertIsNotNone(_queue_category(view))

    def test_pipeline_passes_evidence_loader_to_review_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            with patch("rethlas_step5.offline_pipeline.ReviewQueue", wraps=offline_pipeline.ReviewQueue) as queue_type:
                self.build(root)
            self.assertEqual(queue_type.call_count, 1)
            self.assertIn("evidence_loader", queue_type.call_args.kwargs)
            loader = queue_type.call_args.kwargs["evidence_loader"]
            self.assertTrue(callable(loader))
            self.assertEqual(loader("V1_04")["final_status"], "unbound")

    def test_pipeline_writes_required_packs_and_gap_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            report = self.build(root)
            self.assertEqual(report["status"], "completed")
            self.assertTrue((root / "packs" / "V6_01" / "dependency_manifest.json").is_file())
            self.assertTrue((root / "packs" / "V5_03" / "review_packet.json").is_file())
            self.assertTrue((root / "subproblems" / "V4_04" / "subproblems.json").is_file())
            self.assertTrue((root / "gaps" / "V6_04" / "gap_record.json").is_file())
            self.assertTrue((root / "local_revision" / "V6_02_request.md").is_file())
            v6_01 = json.loads((root / "packs" / "V6_01" / "review_packet.json").read_text(encoding="utf-8"))
            self.assertEqual(v6_01["historical_final_status"], "rejected")
            self.assertFalse(v6_01["publication_allowed"])
            v5_03 = json.loads((root / "packs" / "V5_03" / "review_packet.json").read_text(encoding="utf-8"))
            self.assertFalse(v5_03["is_original_proven"])
            self.assertIn("假设 H", (root / "packs" / "V5_03" / "actual_review_preview.md").read_text(encoding="utf-8"))

    def test_pipeline_writes_26_problem_recovery_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            self.build(root)
            rows = json.loads((root / "recovery_list.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 26)
            self.assertEqual(rows[0]["problem_id"], "V1_01")
            required = {"problem_id", "last_valid_version", "review_evidence", "current_gap", "next_action", "offline_continue"}
            self.assertTrue(all(required <= set(row) for row in rows))
            by_id = {row["problem_id"]: row for row in rows}
            self.assertIn("rejected", by_id["V6_01"]["review_evidence"])
            self.assertIn("conditional", by_id["V5_03"]["last_valid_version"].lower())
            self.assertTrue((root / "recovery_list.md").is_file())
            self.assertTrue((root / "recovery_list.csv").is_file())
            missing = json.loads((root / "missing_optional_artifacts.json").read_text(encoding="utf-8"))
            self.assertEqual(len(missing["optional_artifact_missing"]["draft.json"]), 7)
            self.assertEqual(len(missing["optional_artifact_missing"]["route.json"]), 2)
            self.assertEqual(len(missing["optional_artifact_missing"]["final_review.json"]), 19)

    def test_v4_04_common_selection_and_v6_04_stop_policy_are_visible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            self.build(root)
            state = json.loads((root / "subproblems" / "V4_04" / "subproblems.json").read_text(encoding="utf-8"))
            items = state["items"]
            self.assertEqual(len(items), 3)
            self.assertEqual(len({item["shared_selection_id"] for item in items}), 1)
            self.assertEqual(items[1]["requires_same_selection_from"], items[0]["subproblem_id"])
            self.assertEqual(items[2]["requires_same_selection_from"], items[0]["subproblem_id"])
            gap = json.loads((root / "gaps" / "V6_04" / "gap_record.json").read_text(encoding="utf-8"))
            self.assertTrue(gap["suspected_restatement"])
            self.assertEqual(gap["policy_action"], "continue_existing_policy")
            self.assertEqual(gap["repeated_no_progress_observations"], 0)
            self.assertIn("r_{i,n}", gap["shared_breakpoint"]["required_estimate"])
            self.assertTrue((root / "subproblems" / "V6_04" / "V6_04__G1.md").is_file())

    def test_four_previews_and_queue_are_separated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            report = self.build(root)
            for name in ("reuse_material", "local_revision", "new_derivation", "formal_review"):
                self.assertTrue((root / "previews" / f"{name}.md").is_file(), name)
            queue = json.loads((root / "review_queue.json").read_text(encoding="utf-8"))
            self.assertFalse(queue["auto_consumer"])
            final_missing = [item for item in queue["items"] if item["category"] == "final_review_missing"]
            invalid_dependency_problems = {"V1_01", "V2_01", "V3_01", "V3_02", "V5_01"}
            self.assertEqual(len(final_missing), 5)
            self.assertEqual({item["problem_id"] for item in final_missing}, invalid_dependency_problems)
            self.assertTrue(all(item["packet"]["publication_allowed"] is False for item in final_missing))
            blocked = {
                item["problem_id"]
                for item in queue["items"]
                if item["category"] == "technical_unknown" and item["status"] == "blocked"
            }
            self.assertEqual(blocked, {"V1_04", "V1_05", "V4_01", "V4_05", "V5_04"})
            self.assertEqual(report["calibration_preview"]["potential_savings_tasks_under_current_evidence"], 0)
            self.assertEqual(report["calibration_preview"]["negative_control_candidates"], 19)
            self.assertNotIn("plus", json.dumps(report["calibration_preview"], ensure_ascii=False).lower())

    def test_v6_02_request_does_not_inherit_old_correct_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            self.build(root)
            text = (root / "local_revision" / "V6_02_request.md").read_text(encoding="utf-8")
            self.assertIn("0 ≤ χ_n ≤ 1", text)
            self.assertIn("旧版 actual_2=correct", text)
            self.assertIn("不得继承", text)
            self.assertIn("新哈希", text)

    def test_pipeline_output_is_byte_identical_across_equivalent_index_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index_bytes = self.history_index.read_bytes()
            manifest_bytes = (self.history_index.parent / "source_manifest.json").read_bytes()
            outputs = []
            for name in ("index_a", "index_b"):
                index_dir = root / name
                index_dir.mkdir()
                index_path = index_dir / "history_index.json"
                index_path.write_bytes(index_bytes)
                (index_dir / "source_manifest.json").write_bytes(manifest_bytes)
                output = root / f"preview_{name}"
                build_offline_previews(PROJECT_ROOT, index_path, output, output_root=root)
                outputs.append(output)
            files_a = {p.relative_to(outputs[0]).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs[0].rglob("*") if p.is_file()}
            files_b = {p.relative_to(outputs[1]).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs[1].rglob("*") if p.is_file()}
            self.assertEqual(files_a, files_b)

    def test_repeated_pipeline_output_is_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "a"
            b = root / "b"
            self.build(a)
            self.build(b)
            files_a = {p.relative_to(a).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in a.rglob("*") if p.is_file()}
            files_b = {p.relative_to(b).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in b.rglob("*") if p.is_file()}
            self.assertEqual(files_a, files_b)


if __name__ == "__main__":
    unittest.main()
