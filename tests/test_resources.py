from __future__ import annotations

import unittest

from rethlas_step5.resources import MemoryPressureError, wait_for_available_memory


class MemoryWaitTests(unittest.TestCase):
    def test_returns_immediately_when_memory_is_sufficient(self) -> None:
        sleeps = []
        available = wait_for_available_memory(
            min_bytes=100,
            probe=lambda: 150,
            sleep=sleeps.append,
        )
        self.assertEqual(available, 150)
        self.assertEqual(sleeps, [])

    def test_waits_until_memory_recovers(self) -> None:
        clock = [0.0]
        values = iter([50, 75, 125])

        def probe() -> int:
            return next(values)

        def sleep(seconds: float) -> None:
            clock[0] += seconds

        available = wait_for_available_memory(
            min_bytes=100,
            timeout_seconds=20,
            poll_seconds=5,
            probe=probe,
            sleep=sleep,
            monotonic=lambda: clock[0],
        )
        self.assertEqual(available, 125)
        self.assertEqual(clock[0], 10.0)

    def test_raises_after_timeout_without_consuming_budget(self) -> None:
        clock = [0.0]

        def sleep(seconds: float) -> None:
            clock[0] += seconds

        with self.assertRaises(MemoryPressureError) as raised:
            wait_for_available_memory(
                min_bytes=100,
                timeout_seconds=10,
                poll_seconds=5,
                probe=lambda: 25,
                sleep=sleep,
                monotonic=lambda: clock[0],
            )
        self.assertIn("25", str(raised.exception))
        self.assertIn("100", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
