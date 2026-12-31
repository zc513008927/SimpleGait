"""Offline protocol, modality and scoring checks without training or test PKLs."""
from pathlib import Path
import pickle
import tempfile
import numpy as np
from matched_data import evaluate, load_gps
from protocol import HERE, SEED, TARGET, condition, flatten, frozen, groups, half, read


def main():
    large, small, test = [set(frozen(k)) for k in ("train_matched_100", "train_matched_50", "test_matched")]
    part = read(HERE / "CSCZED.json")
    def people(keys):
        return {k.split("/")[0] for k in keys}
    def control(keys):
        return {k for k in keys if condition(k) in TARGET}
    assert small < large
    assert people(small) == people(large) <= set(part["TRAIN_SET"])
    assert people(test) <= set(part["TEST_SET"])
    assert not people(test) & people(large)
    assert large - control(large) == small - control(small)
    assert flatten(half(groups(large), SEED)) == control(small)
    assert groups(large).keys() == groups(small).keys()
    assert flatten(groups(set(read(HERE / "reference_test.json")))) == control(test)
    for keys, n in ((large, 547), (small, 274), (test, 690)):
        assert len(control(keys)) == 3*n
        assert flatten(groups(keys)) == control(keys)
    keys = sorted(test)
    feats = np.array([int(k.split("/")[0]) for k in keys], np.float32)[:, None, None]
    scores, rows = evaluate(keys, feats)
    assert len(rows) == 90 and all(v == 100 for v in scores.values())
    for i, key in enumerate(keys):
        if condition(key) == "HCL":
            feats[i, 0, 0] = 168  # gallery-only subject in this fixed split
    scores, _ = evaluate(keys, feats)
    assert scores == {"BP": 100, "MCL": 100, "HCL": 0}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "seq.pkl"
        gps = np.arange(3*64*64, dtype=np.uint8).reshape(3,64,64)
        merged = np.stack([gps, np.zeros_like(gps)], axis=1)
        for a, chan in [(gps, 0), (gps[:,None], 0), (merged, 0),
                        (merged.transpose(0,2,3,1), 0), (merged[:,::-1], 1)]:
            path.write_bytes(pickle.dumps(a))
            np.testing.assert_array_equal(load_gps(path, chan), gps)
    print("PASS: nested cohorts, background, fixed test, 90 view pairs, GPS layouts")


if __name__ == "__main__":
    main()
