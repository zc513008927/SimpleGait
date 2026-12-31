"""CPU regression checks using synthetic masks and temporary data only."""
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import PGMI
import pretreatment_parsing_replace_silhouette_with_PGMI as paired
from sgso import skeleton_guided_smart_occlusion

HERE = Path(__file__).resolve().parent


class Preprocessing(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.partition = self.root / "split.json"
        self.partition.write_text(json.dumps({"TRAIN_SET": ["003"], "TEST_SET": ["056"]}))
        self.mask = np.zeros((60, 32), np.uint8)
        self.mask[5:55, 10:22] = 255

    def cli(self, script, *args):
        cmd = [sys.executable, str(HERE / script)] + list(map(str, args))
        result = subprocess.run(cmd, cwd=self.root, capture_output=True)
        self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))

    def test_threshold_and_invalid_references(self):
        blank = np.zeros_like(self.mask)
        for ref, decision in [(self.mask, "retained"), (None, "missing_or_unreadable_parsing"),
                              (blank, "empty_parsing")]:
            image, action, _ = PGMI.select_silhouette(self.mask, ref, (64, 128), 1., "original")
            np.testing.assert_array_equal(image, self.mask)
            self.assertEqual(action, decision)
        for sil in (self.mask, blank):
            expected, decision, score = PGMI.select_silhouette(
                sil, self.mask, (64, 128), paired.REPLACE_THRESHOLD, "original")
            actual, other_score, other_decision = paired.repair_silhouette(sil, self.mask)
            self.assertEqual((decision, score), (other_decision, other_score))
            np.testing.assert_array_equal(actual, expected)

    def test_policies_and_pairing(self):
        sil, par = self.root / "sil", self.root / "par"
        zero = np.zeros_like(self.mask)
        for pid, values in [("003", [self.mask]), ("056", [zero, self.mask, self.mask, self.mask])]:
            for index, value in enumerate(values):
                view = Path(pid, "NM", "000")
                PGMI.write_png(sil / view / "Sils_aligned" / f"{index}.png", value)
                if index != 3:
                    PGMI.write_png(par / view / f"{index}.png", zero if index == 2 else self.mask)
        args = ["--partition", self.partition, "--sil-root", sil, "--parsing-root", par]
        self.cli("PGMI.py", "calibrate", *args)
        cal = json.loads((self.root / "pgmi_calibration.json").read_text())
        self.assertEqual(cal["scanned_silhouettes"], 1)
        self.assertEqual(cal["tau"], 1)
        for policy, count in [("pgmi", 1), ("unconditional", 2), ("original", 0)]:
            dest = self.root / policy
            self.cli("PGMI.py", "apply", *args, "--policy", policy, "--split", "test",
                     "--output-root", dest, "--output-space", "original")
            report = json.loads((dest / "pgmi_apply_report.json").read_text())
            self.assertEqual((report["written"], report["replaced"], report["missing_parsing"],
                              report["empty_parsing"]), (4, count, 1, 1))
            pixel = PGMI.read_gray(dest / "056/NM/000/Sils_aligned/0.png")
            np.testing.assert_array_equal(pixel, zero if policy == "original" else self.mask)
        self.cli("parsing2Sils_batch.py", "--input", par, "--output", self.root / "binary")
        np.testing.assert_array_equal(PGMI.read_gray(self.root / "binary/056/NM/000/0.png"), self.mask)
        self.cli("pretreatment_parsing_replace_silhouette_with_PGMI.py", "-i", par, "-s", sil,
                 "-o", self.root / "paired", "--debug-serial")
        repaired = PGMI.read_gray(self.root / "paired/Silhouette/056/NM/000/000-0.png")
        np.testing.assert_array_equal(repaired, self.mask)

    def test_matched_modes(self):
        view = Path("0001/01-nm/090")
        empty = np.zeros_like(self.mask)
        for k, (sil, par) in enumerate([(self.mask, self.mask), (empty, self.mask), (self.mask, empty)]):
            PGMI.write_png(self.root / "sil" / view / "Sils_aligned" / f"{k}.png", sil)
            PGMI.write_png(self.root / "par" / view / f"{k}.png", par)
        for mode, count in [("original", 0), ("unconditional", 2), ("selective", 1)]:
            self.cli("sustech_replacement.py", "-i", "par", "-s", "sil", "-o", mode,
                     "--mode", mode, "-n", 2)
            report = json.loads((self.root / mode / "summary.json").read_text(encoding="utf8"))
            self.assertTrue(report["all_parsing_frames_written"])
            self.assertEqual(report["counts"]["replaced"], count)
            out = self.root / mode / "Silhouette" / view
            np.testing.assert_array_equal(PGMI.read_gray(out / "090-1.png"),
                                          empty if mode == "original" else self.mask)
            np.testing.assert_array_equal(PGMI.read_gray(out / "090-2.png"), self.mask)

    def test_train_only_sampling_and_temporal_consistency(self):
        pose = np.ones((17, 3), np.float32)
        pose[[5, 6, 11, 12, 13, 14], :2] = [[11, 15], [21, 15], [12, 30], [19, 30], [13, 42], [18, 42]]
        parsing = self.mask.copy()
        parsing[parsing > 0] = 2
        parsing[25, 14] = 3
        label, sil = skeleton_guided_smart_occlusion(parsing, self.mask, pose)
        self.assertEqual(label[25, 14], 3)
        self.assertTrue(np.any(label == 11))
        self.assertGreater(sil.sum(), self.mask.sum())
        for pid in ("003", "056"):
            for cond in ("NM", "DE", "BP", "HCL", "LCL", "MCL"):
                for view in ("v1", "v2"):
                    for stream, data in [("pose", pose), ("sil", self.mask), ("par", parsing)]:
                        folder = self.root / stream / pid / (cond + "-traj_1_1") / view
                        folder.mkdir(parents=True)
                        (folder / (view + ".pkl")).write_bytes(pickle.dumps([data, data]))
        self.cli("augment_csczed.py", "--partition", self.partition, "--subject-root", "pose",
                 "--pose-root", "pose", "--parsing-root", "par", "--silhouette-root", "sil",
                 "--output-parsing-root", "a_par", "--output-silhouette-root", "a_sil", "--workers", 2)
        files = sorted((self.root / "a_sil").rglob("*.pkl"))
        self.assertEqual(len(files), 6)
        for file in files:
            self.assertEqual(file.parents[2].name, "003")
            self.assertIn(file.parents[1].name.split("-")[0], {"NM", "DE", "BP"})
            first, second = pickle.loads(file.read_bytes())
            np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
