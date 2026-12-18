import unittest

from rethlas_step5.history import _redact_local_path_text, _redact_local_paths


class Final16ParentRedactionRegressions(unittest.TestCase):
    def test_redaction_preserves_historical_math_forms(self):
        controls = [
            "(b_n−a_n)/L_n²",
            "|a_j-a_k|/λ_j",
            "ρ/ν",
            "ε/4",
            "(1+|x|²/3)",
            "(1 + |x|²/3)^{-1/2}",
            "Z(x)=(1+|x|²/[d(d−2)])^{−(d−2)/2}",
            "(b_k−s_k)/Λ(Q_k)^2→0",
            r"b^2|J_n|/\Lambda_n^2\ge ab^2",
            "λ_{j,n}^{-m}V^j((x-a_{j,n})/lambda_{j,n})",
            "r_{i,n}/L_n",
            "O((r_{i,n}/L_n)^d)",
            "ξ/ρ_n+ρ_n/ν",
            "x /2",
            "D_* /2",
            "(x) /2",
            "x /y/z，存在",
            "x /y/z。存在",
            "x /y/z",
            "x /a/b",
        ]
        for value in controls:
            with self.subTest(value=value):
                self.assertEqual(_redact_local_path_text(value), value)

    def test_redaction_preserves_nested_math_payload(self):
        payload = {
            "issues": [
                {"issue": "The bound (b_n−a_n)/L_n² tends to zero."},
                {"issue": "The denominator |a_j-a_k|/λ_j is nonzero."},
            ],
            "assumptions": ["固定 $0<\\gamma<\\min(D_*/2,\\gamma_*(d))$。"],
        }
        self.assertEqual(_redact_local_paths(payload), payload)

    def test_redaction_still_redacts_delimiter_adjacent_paths(self):
        controls = {
            "path:/root/private/state.json": "path:<redacted-local-path>",
            "error:/etc/private/state.json": "error:<redacted-local-path>",
            "|/root/private/state.json|": "|<redacted-local-path>|",
            "失败于/root/private/state.json": "失败于<redacted-local-path>",
            "see:/srv/private/state.json": "see:<redacted-local-path>",
        }
        for value, expected in controls.items():
            with self.subTest(value=value):
                self.assertEqual(_redact_local_path_text(value), expected)

    def test_redaction_preserves_urls_and_tex(self):
        controls = [
            "https://example.com/a/b",
            "http://example.com/a/b",
            r"\\[1mm]",
            r"$x /y/z$",
        ]
        for value in controls:
            with self.subTest(value=value):
                self.assertEqual(_redact_local_path_text(value), value)


if __name__ == "__main__":
    unittest.main()
