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

    def test_readme_and_cuda_splitter_invariants(self):
        import math
        import re
        import struct

        repo = Path(__file__).resolve().parent.parent
        q8 = (repo / "weights" / "aurel.q8").read_bytes()
        magic, h, r, loops, nrec = struct.unpack("<8s4I", q8[:24])
        self.assertEqual((magic, h, r, loops, nrec), (b"CRBNQ8v9", 22, 8, 4, 40))
        pos = 24
        blocks = 0
        for _ in range(nrec):
            length, blk = struct.unpack("<2I", q8[pos : pos + 8])
            self.assertEqual(blk, math.ceil(length / 32))
            pos += 8 + blk * 34
            blocks += blk
        self.assertEqual(pos, len(q8))
        self.assertEqual(blocks, 562)

        readme = (repo / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("338", readme)
        self.assertNotIn("r = 12", readme)
        self.assertIn("44`-channel", readme)
        self.assertIn("r = 8", readme)
        byte_rows = [
            int(m.replace(",", ""))
            for m in re.findall(r"\|\s*`([0-9,]+)\s*B`\s*\|", readme)
        ]
        self.assertEqual(sum(byte_rows), len(q8))

        ray_cu = (repo / "crates" / "aurel" / "ray.cu").read_text(encoding="utf-8")
        host_fn = ray_cu.split("host_split_ozaki2", 1)[1].split("}", 1)[0]
        self.assertIn("host_clamp_fp16_finite", host_fn)
        self.assertIn("65504", ray_cu)

        tc_cuh = (repo / "crates" / "aurel" / "carbon_tc.cuh").read_text(encoding="utf-8")
        dev_fn = tc_cuh.split("tc_split_ozaki2", 1)[1].split("}", 1)[0]
        self.assertNotIn("reinterpret_cast", dev_fn)
        self.assertIn("memcpy", dev_fn)
        self.assertIn("65504", dev_fn)


if __name__ == "__main__":
    unittest.main()
