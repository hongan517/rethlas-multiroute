from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from rethlas_step5.draft_protocol import (
    build_conditional_proposition,
    parse_chunked_draft,
    render_review_preview,
    save_draft_artifacts,
    salvage_chunked_draft,
)


class DraftProtocolTests(unittest.TestCase):
    def test_partial_draft_round_trips_latex_chinese_and_newlines(self) -> None:
        body = "## 已得到的推断\n由 $\\alpha_n\\to0$ 得 $\\|v_n\\|\\le C$。\n\n## G1\n还差 $r_n\\|u_t\\|_2\\to0$。\n"
        content = (
            '<<<META>>>\n{"kind":"partial","uses":["V4_05"],"extra":[],"open":["G1"]}\n'
            '<<<BODY>>>\n' + body + '<<<END>>>\n'
        )
        draft = parse_chunked_draft(content, statement="P \u21d2 Q")
        self.assertEqual(draft["kind"], "partial")
        self.assertEqual(draft["proof"], body)
        self.assertEqual(draft["unresolved_gaps"], ["G1"])
        self.assertIn("P \u21d2 Q", draft["blueprint_markdown"])
        self.assertIn(body, draft["blueprint_markdown"])
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            manifest = save_draft_artifacts(run_dir, content, draft)
            self.assertEqual((run_dir / "draft_raw.txt").read_bytes(), content.encode("utf-8"))
            self.assertEqual((run_dir / "draft_body.md").read_bytes(), body.encode("utf-8"))
            reloaded = json.loads((run_dir / "draft.json").read_text(encoding="utf-8"))
            self.assertEqual(reloaded["proof"], body)
            self.assertEqual(manifest["raw_sha256"], hashlib.sha256(content.encode("utf-8")).hexdigest())
            self.assertEqual(manifest["body_sha256"], hashlib.sha256(body.encode("utf-8")).hexdigest())

    def test_conditional_statement_is_identical_in_candidate_and_reviews(self) -> None:
        original = "P \u21d2 Q"
        assumption = "假设 H：对每个 n，存在 r_n\u2009>0 使 r_n\u21920。"
        proof = "在 H 下，由 r_n\u21920 得结论。"
        packet = build_conditional_proposition(original, [assumption], proof)
        self.assertFalse(packet["is_original_proven"])
        self.assertEqual(packet["candidate_statement"], packet["review_statement"])
        self.assertEqual(packet["review_statement"], packet["final_statement"])
        self.assertEqual(
            packet["review_statement_sha256"],
            hashlib.sha256(packet["review_statement"].encode("utf-8")).hexdigest(),
        )
        self.assertEqual(
            packet["final_statement_sha256"],
            hashlib.sha256(packet["final_statement"].encode("utf-8")).hexdigest(),
        )
        self.assertIn(original, packet["review_statement"])
        self.assertIn(assumption, packet["review_statement"])
        self.assertIn(assumption, render_review_preview(packet, stage="actual"))
        self.assertIn(assumption, render_review_preview(packet, stage="final"))
        with self.assertRaises(ValueError):
            build_conditional_proposition(original, [assumption], proof, expected_original_sha256=packet["original_statement_sha256"] + "0")
        with self.assertRaises(ValueError):
            build_conditional_proposition(original, [], proof)

    def test_unconditional_preview_uses_candidate_scope(self) -> None:
        packet = {
            "original_statement": "P=>Q",
            "review_statement": "P=>Q",
            "final_statement": "P=>Q",
            "assumptions": [],
            "proof": "proof",
            "publication_scope": "candidate_only",
        }
        text = render_review_preview(packet, stage="final")
        self.assertIn("候选结果", text)
        self.assertNotIn("条件结果只能发布", text)

    def test_invalid_outputs_are_salvaged_without_becoming_candidates(self) -> None:
        cases = {
            "empty": "",
            "missing_end": '<<<META>>>\n{"kind":"partial","uses":[],"extra":[],"open":["G1"]}\n<<<BODY>>>\n## G1\n保留这段。\n',
            "bad_meta": '<<<META>>>\n{"kind":\n<<<BODY>>>\n## G1\n保留这段。\n<<<END>>>\n',
        }
        for name, content in cases.items():
            with self.subTest(name=name):
                salvaged = salvage_chunked_draft(content)
                self.assertFalse(salvaged["complete_candidate"])
                self.assertEqual(salvaged["raw_sha256"], hashlib.sha256(content.encode("utf-8")).hexdigest())
                if name != "empty":
                    self.assertIn("保留这段。", salvaged["recoverable_body"])


if __name__ == "__main__":
    unittest.main()
