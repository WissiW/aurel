import hashlib
from pathlib import Path
import tempfile
import unittest

import verify_match as vm


class VerifyMatchTests(unittest.TestCase):
    def test_real_2000g_and_solver_off_suites_verify_cleanly(self):
        repo = Path(__file__).resolve().parent.parent
        res = vm.verify_all(repo)
        self.assertEqual(res["main_2000g"]["games"], 2000)
        self.assertEqual(res["main_2000g"]["wins"], 962)
        self.assertEqual(res["main_2000g"]["draws"], 124)
        self.assertEqual(res["main_2000g"]["losses"], 914)
        self.assertAlmostEqual(res["main_2000g"]["score_pct"], 51.20, places=2)
        self.assertGreater(res["main_2000g"]["paired_ci95_pct"][0], 50.0)
        self.assertEqual(res["solver_off_200g"]["games"], 200)
        self.assertEqual(res["solver_off_200g"]["wins"], 91)
        self.assertEqual(res["solver_off_200g"]["draws"], 22)
        self.assertEqual(res["solver_off_200g"]["losses"], 87)

    def test_detects_illegal_move_and_hash_mismatch(self):
        with self.assertRaises(ValueError):
            vm.replay_transcript("f5d6c3d3c4f4f6g5a1")  # a1 is illegal at ply 9
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "aurel.q8"
            bad.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                vm.verify_weights_sha256(bad, vm.EXPECTED_Q8_SHA256)


if __name__ == "__main__":
    unittest.main()
