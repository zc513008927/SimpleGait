"""OpenGait-compatible one-modality dataset and fixed paired evaluation."""
from pathlib import Path
import pickle
import numpy as np

from protocol import GALLERY, TARGET, VIEWS, condition, flatten, groups


class ArrayLoader(pickle.Unpickler):
    """Limit pickle loading to arrays saved by NumPy 1.x / 2.x."""
    def find_class(self, module, name):
        core = "_core" if int(np.__version__.split(".")[0]) >= 2 else "core"
        if module == "numpy" and name in ("dtype", "ndarray"):
            return super().find_class(module, name)
        m = module.replace("numpy._core.", "numpy.core.")
        if (m, name) in (("numpy.core.multiarray", "_reconstruct"),
                         ("numpy.core.multiarray", "scalar"),
                         ("numpy.core.numeric", "_frombuffer")):
            return super().find_class(m.replace("numpy.core.", f"numpy.{core}."), name)
        raise pickle.UnpicklingError(f"Unexpected pickle type {module}.{name}")


def load_gps(path, channel=0):
    with Path(path).open("rb") as f:
        a = np.asarray(ArrayLoader(f).load())
    if a.ndim == 4:
        if a.shape[1] in (1, 2):
            a = a[:, 0 if a.shape[1] == 1 else channel]
        elif a.shape[-1] in (1, 2):
            a = a[..., 0 if a.shape[-1] == 1 else channel]
    if a.ndim != 3 or len(a) == 0 or a.shape[1:] not in ((64, 64), (64, 44)):
        raise ValueError(f"Expected T x 64 x 64/44 after GPS selection, got {a.shape}: {path}")
    if a.dtype != np.uint8:
        if a.dtype.kind not in "iuf" or not np.isfinite(a).all() or a.min() < 0 or a.max() > 255:
            raise ValueError(f"Expected GPS values in [0,255]: {path}")
        if a.dtype.kind == "f" and a.max() <= 1:
            a = a * 255
        a = np.rint(a).astype(np.uint8)
    return np.ascontiguousarray(a)


class MatchedDataSet:
    def __init__(self, paths, channel, training):
        self.keys = list(paths)
        self.channel = channel
        self.dataset_name = "CSCZED"
        self.seqs_info = []
        self.indices_dict = {}
        for i, key in enumerate(self.keys):
            pid, seq, view = key.split("/")
            label = "CSCZED-" + pid if training else pid
            self.seqs_info.append([label, seq, view, [paths[key]]])
            self.indices_dict.setdefault(label, []).append(i)
        self.label_list, self.types_list, self.views_list = [
            [a[col] for a in self.seqs_info] for col in range(3)]
        self.label_set = sorted(self.indices_dict)
        self.types_set = sorted(set(self.types_list))
        self.views_set = sorted(set(self.views_list))

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        item = self.seqs_info[i]
        return [load_gps(item[-1][0], self.channel)], item


def evaluate(keys, embeddings):
    """Mean Euclidean distance across parts, macro-average 30 ordered view pairs."""
    data = np.asarray(embeddings, dtype=np.float32)
    if data.ndim != 3 or len(data) != len(keys) or not np.isfinite(data).all():
        raise ValueError("Expected finite [N,C,P] embeddings aligned to test keys")
    idx = {k: i for i, k in enumerate(keys)}
    if len(idx) != len(keys):
        raise ValueError("Duplicate test sequence")
    persons = sorted({k.split("/")[0] for k in keys})
    gallery = {f"{p}/{GALLERY}/{v}" for p in persons for v in VIEWS}
    probes = set(keys) - gallery
    if not gallery <= set(keys) or flatten(groups(probes)) != probes:
        raise ValueError("All gallery views and all three conditions per probe are required")
    rows, scores = [], {}
    for c in TARGET:
        per_pair = []
        for pv in VIEWS:
            pk = sorted(k for k in probes if condition(k) == c and k.endswith("/" + pv))
            if not pk:
                raise ValueError(f"Empty probe view: {pv}")
            q = data[[idx[k] for k in pk]]
            true = np.asarray([k.split("/")[0] for k in pk])
            for gv in VIEWS:
                if pv == gv:
                    continue
                g = data[[idx[f"{p}/{GALLERY}/{gv}"] for p in persons]]
                # Bound memory and avoid half-precision cancellation. Ties use sorted ID order.
                correct = 0
                for start in range(0, len(q), 16):
                    dist = np.linalg.norm(q[start:start+16, None] - g[None], axis=2).mean(axis=2)
                    pred = np.asarray(persons)[np.argmin(dist, axis=1)]
                    correct += int((pred == true[start:start+16]).sum())
                acc = correct * 100 / len(pk)
                per_pair.append(acc)
                rows.append([c, pv, gv, correct, len(pk), acc])
        scores[c] = float(np.mean(per_pair))
    return scores, rows
