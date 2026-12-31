"""Scheme B. Key = subject/condition-trajectory/view. No scores are read."""
import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3] / "data/CSCZED/gps_pars_merged"
TARGET = ("BP", "MCL", "HCL")
GALLERY = "NM-traj_2_1"
SEED = 20261231
VIEWS = tuple(f"view_{n}{s}" for n in (1, 2, 3) for s in ("", "-opposite"))
PATTERN = re.compile(r"\d{3}/(?:NM|TP|TBP|DE|LCL|HCL|MCL|BP)-traj_[1-4]_1/view_[123](?:-opposite)?")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)
                          + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scan(root, subjects):
    """Each supported view directory contains exactly one nonempty pickle."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    found = {}
    for pid in sorted(subjects):
        person = root / pid
        if not person.is_dir():
            continue
        for seq in os.scandir(person):
            if not seq.is_dir() or seq.name.startswith("."):
                continue
            for view in os.scandir(seq.path):
                if not view.is_dir() or view.name.startswith("."):
                    continue
                key = f"{pid}/{seq.name}/{view.name}"
                if not PATTERN.fullmatch(key):
                    raise ValueError(f"Unexpected sequence: {key}")
                files = [p for p in os.scandir(view.path) if p.is_file() and p.name.endswith(".pkl")]
                if not files:
                    continue
                if len(files) != 1 or not files[0].stat().st_size:
                    raise ValueError(f"Expected one nonempty .pkl: {key}")
                found[key] = files[0].path
    return found


def condition(key):
    return key.split("/")[1].split("-")[0]


def groups(keys):
    people = defaultdict(list)
    for key in sorted(keys):
        if condition(key) != "BP":
            continue
        trio = tuple(key.replace("/BP-", "/" + c + "-") for c in TARGET)
        if all(k in keys for k in trio):
            people[key.split("/")[0]].append(trio)
    return people


def half(paired, seed):
    """Stratify by ID. Distribute odd remainders to hit ceil(N/2) globally."""
    def priority(key):
        return hashlib.sha256(f"{seed}|{key}".encode()).digest()
    odd = sorted((pid for pid in paired if len(paired[pid]) % 2), key=priority)
    extra = set(odd[:(len(odd) + 1) // 2])
    result = {}
    for pid, triples in paired.items():
        n = len(triples) // 2 + int(pid in extra)
        if not n:
            raise ValueError(f"Cannot keep {pid} represented with this allocation")
        result[pid] = sorted(triples, key=lambda t: priority(t[0]))[:n]
    return result


def flatten(paired):
    return {k for triples in paired.values() for triple in triples for k in triple}


def design(available):
    part = read(HERE / "CSCZED.json")
    train, test = (set(part[k]) for k in ("TRAIN_SET", "TEST_SET"))
    if len(train) != 105 or len(test) != 109 or train & test:
        raise ValueError("Invalid official CSCZED partition")
    train_all = {k for k in available if k.split("/")[0] in train}
    winter = {pid for pid in train if 191 <= int(pid) <= 218}
    winter_test = {pid for pid in test if 160 <= int(pid) <= 190}
    if (len(winter), len(winter_test)) != (27, 31):
        raise ValueError("Unexpected seasonal cohort size")
    bg = {k for k in train_all if condition(k) not in TARGET}
    paired = groups({k for k in train_all if k.split("/")[0] in winter})
    sampled = half(paired, SEED)
    full = bg | flatten(paired)
    small = bg | flatten(sampled)
    ref = set(read(HERE / "reference_test.json"))
    if any(not PATTERN.fullmatch(k) or k.split("/")[0] not in winter_test for k in ref):
        raise ValueError("Invalid fixed reference")
    gallery = {f"{pid}/{GALLERY}/{v}" for pid in winter_test for v in VIEWS}
    if not gallery <= ref:
        raise ValueError("Incomplete reference gallery")
    probe_groups = groups(ref)
    test_keys = gallery | flatten(probe_groups)
    if not paired or not probe_groups or not small < full:
        raise ValueError("Empty or non-nested experiment")
    def ids(keys):
        return {k.split("/")[0] for k in keys}
    if ids(full) != ids(small) or ids(full) & ids(test_keys):
        raise ValueError("Identity mismatch or leakage")
    return {"train_matched_100": sorted(full), "train_matched_50": sorted(small),
            "test_matched": sorted(test_keys)}, (paired, sampled, probe_groups), train, winter, winter_test


def build(root, out):
    part = read(HERE / "CSCZED.json")
    paths = scan(root, part["TRAIN_SET"] + part["TEST_SET"])
    plans, sets, train, winter, winter_test = design(paths)
    missing = sorted(set(plans["test_matched"]) - paths.keys())
    out.mkdir(parents=True, exist_ok=True)
    summary = {"seed": SEED, "input_sequence_count": len(paths), "missing_test": len(missing),
               "missing_test_by_condition": dict(Counter(map(condition, missing))),
               "train_without_matched_triples": sorted(winter - sets[0].keys()),
               "test_gallery_only": sorted(winter_test - sets[2].keys()),
               "dropped_train_ids": sorted(train - {k.split("/")[0] for k in plans["train_matched_100"]}),
               "test_ready_at_scan": not missing, "splits": {}}
    for (name, keys), group in zip(plans.items(), sets):
        target = out / (name + ".json")
        write(target, keys)
        summary["splits"][name] = dict(sequences=len(keys), identities=len({k.split("/")[0] for k in keys}),
            condition_counts=dict(Counter(map(condition, keys))), paired_ids=len(group),
            triples=sum(map(len, group.values())), sha256=digest(target))
    with (out / "per_identity.csv").open("w", encoding="utf-8-sig", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["id", "split", "groups_full", "groups_half", "missing_test_files"])
        for pid in sorted(winter | winter_test):
            is_train = pid in winter
            rows.writerow([pid, "train" if is_train else "test",
                           len(sets[0 if is_train else 2].get(pid, [])),
                           len(sets[1].get(pid, [])) if is_train else "",
                           sum(k.startswith(pid + "/") for k in missing)])
    (out / "missing_test.txt").write_text("".join(k + "\n" for k in missing), encoding="utf-8")
    write(out / "summary.json", summary)
    return summary


def frozen(name):
    path = HERE / "splits" / (name + ".json")
    summary = read(HERE / "splits/summary.json")["splits"][name]
    if digest(path) != summary["sha256"]:
        raise ValueError(f"Manifest has changed: {path}")
    keys = read(path)
    if keys != sorted(set(keys)) or not all(PATTERN.fullmatch(k) for k in keys):
        raise ValueError(path)
    return keys


def resolve(root, name, supplement=None):
    keys = frozen(name)
    ids = {k.split("/")[0] for k in keys}
    found = scan(root, ids)
    if supplement and name == "test_matched":
        for key, file in scan(supplement, ids).items():
            found.setdefault(key, file)
    missing = sorted(set(keys) - found.keys())
    if missing:
        raise FileNotFoundError(f"{name}: {len(missing)} required sequences missing. "
                                f"First: {missing[0]}. Run run_control.py audit for the list.")
    return {k: found[k] for k in keys}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate an independent copy for comparison.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose an empty output directory to preserve prior manifests")
    print(json.dumps(build(args.root, args.out), indent=2))
