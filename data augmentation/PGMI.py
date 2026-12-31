#!/usr/bin/env python3
"""PGMI for SUSTech1K.

Two independent stages:
  1. calibrate: estimate the fixed lower-fence threshold on TRAIN_SET only;
  2. apply: repair silhouettes using that threshold, without recalibration.

The silhouette directory and the GaitParsing directory have matching relative
paths after removing the Sils_aligned directory component from the former.
Output images retain the silhouette directory structure.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np


DEFAULT_PARTITION = Path(__file__).resolve().parents[1] / "datasets/SUSTech1K/SUSTech1K.json"
DEFAULT_SIZE = (64, 128)  # (width, height)
DEFAULT_CALIBRATION = "pgmi_calibration.json"
DEFAULT_REPORT = "iop_report_for_training.txt"


def _cv2():
    """Load OpenCV only for image operations."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required: python -m pip install opencv-python"
        ) from exc
    return cv2


def read_gray(path: Path) -> np.ndarray:
    """Read grayscale PNG, including paths containing non-ASCII characters."""
    cv2 = _cv2()
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
        if encoded.size == 0:
            raise ValueError("empty file")
        image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    except (OSError, ValueError, cv2.error) as exc:
        raise ValueError(f"Cannot read image {path}: {exc}") from exc
    if image is None or image.ndim != 2:
        raise ValueError(f"Cannot decode grayscale image: {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    cv2 = _cv2()
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    data.tofile(str(path))


def foreground(image: np.ndarray) -> np.ndarray:
    """Convert a mask/label map with background label 0 to a 0/255 mask.

    Input must be a silhouette or a parsing label/foreground map,
    not an RGB photograph or a visualization with nonzero background.
    """
    if image is None or image.ndim != 2:
        raise ValueError("Expected a readable, two-dimensional mask")
    return (image > 0).astype(np.uint8) * 255


def align_and_resize(
    image: np.ndarray, target_size: tuple[int, int] = DEFAULT_SIZE
) -> np.ndarray:
    """Largest external contour bounding box, nearest-neighbor resize and
    centered zero padding. The geometry follows the original PGMI script.
    """
    cv2 = _cv2()
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError("Target width and height must be positive")

    mask = foreground(image)
    canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return canvas

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    cropped = mask[y:y + h, x:x + w]

    scale = min(target_w / w, target_h / h)
    resized_w = max(1, min(target_w, int(w * scale)))
    resized_h = max(1, min(target_h, int(h * scale)))
    resized = cv2.resize(
        cropped, (resized_w, resized_h), interpolation=cv2.INTER_NEAREST
    )

    paste_x = (target_w - resized_w) // 2
    paste_y = (target_h - resized_h) // 2
    canvas[paste_y:paste_y + resized_h, paste_x:paste_x + resized_w] = resized
    return canvas


def iop_from_aligned_masks(
    silhouette: np.ndarray, parsing: np.ndarray
) -> float | None:
    """IoP(S,P) = |S intersect P| / |P|. None for an empty P."""
    if silhouette.shape != parsing.shape:
        raise ValueError("IoP requires masks with matching spatial dimensions")
    sil_mask = silhouette > 0
    par_mask = parsing > 0
    parsing_area = np.count_nonzero(par_mask)

    if parsing_area == 0:
        return None

    intersection_area = np.count_nonzero(sil_mask & par_mask)
    return float(intersection_area / parsing_area)


def calculate_iop_score(
    silhouette: np.ndarray,
    parsing_map: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_SIZE,
) -> float | None:
    """Convenience API for computing a single frame's score."""
    sil = align_and_resize(silhouette, target_size)
    par = align_and_resize(parsing_map, target_size)
    return iop_from_aligned_masks(sil, par)


def tukey_calibration(
    scores: np.ndarray, threshold_decimals: int | None = None
) -> dict:
    """Estimate quartiles using training-frame scores only."""
    scores = np.asarray(scores, dtype=np.float64)
    if (
        scores.ndim != 1
        or scores.size == 0
        or not np.isfinite(scores).all()
        or (scores < 0).any()
        or (scores > 1).any()
    ):
        raise ValueError("Expected a nonempty array of valid IoP scores in [0, 1]")

    percentiles = np.percentile(scores, np.arange(1, 101))
    q25 = float(percentiles[24])
    q75 = float(percentiles[74])
    iqr = q75 - q25
    tau_raw = q25 - 1.5 * iqr

    # The manuscript reports 0.7406. Store the actual value used by apply.
    tau = tau_raw if threshold_decimals is None else round(tau_raw, threshold_decimals)
    num_below = int(np.count_nonzero(scores < tau))

    return {
        "method": "Tukey lower fence (Q25 - 1.5 * IQR)",
        "q25": q25,
        "q75": q75,
        "iqr": iqr,
        "tau_raw": tau_raw,
        "tau": tau,
        "threshold_decimals": threshold_decimals,
        "num_scores": int(scores.size),
        "num_below_threshold": num_below,
        "ratio_below_threshold": num_below / scores.size,
        "min": float(scores.min()),
        "max": float(scores.max()),
        "mean": float(scores.mean()),
        "percentiles": {
            str(k): float(v) for k, v in enumerate(percentiles, start=1)
        },
    }


def load_partition(path: Path) -> tuple[list[str], list[str]]:
    """Read and validate the official train/test identities."""
    with path.open("r", encoding="utf-8-sig") as f:
        partition = json.load(f)

    def ids(key: str) -> list[str]:
        raw = partition.get(key)
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"Missing or empty {key} in {path}")
        result = [str(value) for value in raw]

        # Never interpret partition entries as directory paths.
        if any(not item or Path(item).name != item or item in (".", "..") for item in result):
            raise ValueError(f"Invalid identity in {key}")
        canonical = [int(item) if item.isdecimal() else item for item in result]
        if len(set(canonical)) != len(canonical):
            raise ValueError(f"Duplicate identity in {key}")
        return result

    train, test = ids("TRAIN_SET"), ids("TEST_SET")
    canonical = lambda seq: {int(x) if x.isdecimal() else x for x in seq}
    if canonical(train) & canonical(test):
        raise ValueError("TRAIN_SET and TEST_SET overlap")
    return train, test


def identity_dirs(
    sil_root: Path, ids: list[str]
) -> tuple[list[tuple[str, Path]], list[str]]:
    """Resolve official IDs to the actual folder names (e.g. 7 -> 0007)."""
    dirs = {p.name: p for p in sil_root.iterdir() if p.is_dir()}
    numeric_alias: dict[int, list[Path]] = {}
    for name, folder in dirs.items():
        if name.isdecimal():
            numeric_alias.setdefault(int(name), []).append(folder)
    found, missing = [], []
    for pid in ids:
        if pid in dirs:
            found.append((pid, dirs[pid]))
        elif pid.isdecimal() and len(numeric_alias.get(int(pid), [])) == 1:
            found.append((pid, numeric_alias[int(pid)][0]))
        else:
            missing.append(pid)
    return found, missing


def scan_sequences(
    sil_root: Path, ids: list[str]
) -> tuple[list[Path], list[str]]:
    folders, missing = identity_dirs(sil_root, ids)
    files = []
    for pid, folder in folders:
        frames = sorted(folder.glob("**/Sils_aligned/*.png"))
        if frames:
            files.extend(frames)
        else:
            missing.append(pid)
    if not files:
        raise ValueError("No Sils_aligned/*.png frames for the requested split")
    return files, missing


def match_parsing(sil_path: Path, sil_root: Path, parsing_root: Path) -> Path:
    """Original directory mapping from PGMI_3."""
    relative = sil_path.relative_to(sil_root)
    parts = [p for p in relative.parts if p != "Sils_aligned"]
    return parsing_root.joinpath(*parts)


def save_json(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def show_progress(i: int, total: int) -> None:
    if i == 1 or i == total or i % 10000 == 0:
        print(f"Processed {i:,}/{total:,} frames", flush=True)


def write_calibration_report(path: Path, result: dict) -> None:
    """Keep a readable percentile report, including the paper's statistics."""
    lines = [
        "PGMI: training-set IoP calibration",
        f"Training identities: {result['num_training_identities']}",
        f"Scanned silhouettes: {result['scanned_silhouettes']}",
        f"Valid IoP scores: {result['num_scores']}",
        f"Empty parsing masks (excluded): {result['empty_parsing']}",
        f"Missing parsing files: {result['missing_parsing']}",
        f"Unreadable silhouettes: {result['unreadable_silhouette']}",
        f"Unreadable parsing maps: {result['unreadable_parsing']}",
        f"Empty silhouette frames with valid IoP: {result['empty_silhouette']}",
        f"Empty silhouette ratio: {100 * result['empty_silhouette_ratio']:.1f}%",
        f"Min IoP: {result['min']:.6f}",
        f"Max IoP: {result['max']:.6f}",
        f"Mean IoP: {result['mean']:.6f}",
        f"Q25: {result['q25']:.6f}",
        f"Q75: {result['q75']:.6f}",
        f"IQR: {result['iqr']:.6f}",
        f"Unrounded lower fence: {result['tau_raw']:.10f}",
        f"Fixed threshold used for PGMI: {result['tau']:.10g}",
        f"Frames below threshold: {result['num_below_threshold']}",
        f"Share below threshold: {100 * result['ratio_below_threshold']:.1f}%",
        "Identities without frames: " + ", ".join(result["identities_without_frames"]),
        "",
        "Percentile thresholds:",
    ]
    lines.extend(f"percentile {i:3d}: {result['percentiles'][str(i)]:.6f}"
                 for i in range(1, 101))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def calibrate(args: argparse.Namespace) -> None:
    """CALIBRATION ONLY: no dataset images are altered or written."""
    train, _ = load_partition(args.partition)
    files, missing_ids = scan_sequences(args.sil_root, train)
    if missing_ids:
        print(f"Warning: training IDs without frames: {missing_ids}")

    counts = Counter()
    scores = []
    for i, sil_path in enumerate(files, 1):
        show_progress(i, len(files))
        parsing_path = match_parsing(sil_path, args.sil_root, args.parsing_root)
        if not parsing_path.is_file():
            counts["missing_parsing"] += 1
            continue

        try:
            sil = read_gray(sil_path)
        except ValueError:
            counts["unreadable_silhouette"] += 1
            continue
        try:
            parsing = read_gray(parsing_path)
        except ValueError:
            counts["unreadable_parsing"] += 1
            continue

        aligned_sil = align_and_resize(sil, args.target_size)
        aligned_par = align_and_resize(parsing, args.target_size)
        score = iop_from_aligned_masks(aligned_sil, aligned_par)
        if score is None:
            # IoP is undefined for an empty reference foreground.
            counts["empty_parsing"] += 1
            continue

        if not np.any(aligned_sil):
            counts["empty_silhouette"] += 1
        scores.append(score)

    values = np.asarray(scores, dtype=np.float64)
    result = tukey_calibration(values, args.threshold_decimals)
    result.update({
        "split": "TRAIN_SET",
        "num_training_identities": len(train),
        "training_identities": train,
        "identities_without_frames": missing_ids,
        "partition": str(args.partition.resolve()),
        "sil_root": str(args.sil_root.resolve()),
        "parsing_root": str(args.parsing_root.resolve()),
        "target_size_wh": list(args.target_size),
        "scanned_silhouettes": len(files),
        **{k: counts[k] for k in (
            "missing_parsing", "unreadable_silhouette",
            "unreadable_parsing", "empty_parsing", "empty_silhouette",
        )},
        "empty_silhouette_ratio": counts["empty_silhouette"] / len(values),
    })
    save_json(args.calibration, result)
    write_calibration_report(args.report, result)
    if args.scores is not None:
        args.scores.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.scores, values)

    print(f"\nTraining identities: {len(train)}")
    print(f"Valid IoP scores: {len(values):,}")
    print(f"Empty parsing masks: {counts['empty_parsing']:,}")
    print(f"Q25={result['q25']:.6f}; Q75={result['q75']:.6f}")
    print(f"Fixed tau={result['tau']:.10g}")
    print(f"Below tau: {result['num_below_threshold']:,} "
          f"({100 * result['ratio_below_threshold']:.1f}%)")
    print(f"Calibration: {args.calibration}")
    print(f"Report: {args.report}")


def select_silhouette(
    silhouette: np.ndarray,
    parsing: np.ndarray | None,
    target_size: tuple[int, int],
    tau: float | None,
    output_space: str = "original",
    policy: str = "pgmi",
) -> tuple[np.ndarray, str, float | None]:
    """Use a fixed threshold to repair one frame.

    aligned: write the normalized mask (S or P) used in the IoP definition.
    original: retain the original silhouette raster or use a binarized
              parsing map at its own original resolution.
    """
    if policy not in ("pgmi", "original", "unconditional"):
        raise ValueError(f"Unknown replacement policy: {policy}")
    if policy == "pgmi" and tau is None:
        raise ValueError("PGMI needs a fixed training threshold")
    if output_space not in ("aligned", "original"):
        raise ValueError(f"Invalid output space: {output_space}")
    aligned_sil = align_and_resize(silhouette, target_size)
    retained = aligned_sil if output_space == "aligned" else silhouette

    if parsing is None:
        return retained, "missing_or_unreadable_parsing", None

    aligned_par = align_and_resize(parsing, target_size)
    score = iop_from_aligned_masks(aligned_sil, aligned_par)

    if score is None:
        return retained, "empty_parsing", None
    if policy == "original" or (policy == "pgmi" and score >= tau):
        return retained, "retained", score

    if output_space == "original":
        # Preserve the selected source raster as in the paired preprocessing.
        return foreground(parsing), "replaced", score

    return aligned_par, "replaced", score


def get_fixed_threshold(args, train_ids: list[str]) -> tuple[float, str, tuple[int, int]]:
    """Load the training-derived threshold without fitting anything on apply."""
    if args.threshold is not None:
        tau = args.threshold
        return tau, "explicit fixed threshold", args.target_size or DEFAULT_SIZE

    if not args.calibration.is_file():
        raise FileNotFoundError(
            f"{args.calibration} does not exist. Run calibrate first, "
            "or pass the previously calibrated --threshold explicitly."
        )
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration.get("split") != "TRAIN_SET":
        raise ValueError("Calibration must come from TRAIN_SET")
    if set(calibration.get("training_identities", [])) != set(train_ids):
        raise ValueError("Calibration and current partition have different training identities")
    target_size = tuple(calibration["target_size_wh"])
    if args.target_size is not None and tuple(args.target_size) != target_size:
        raise ValueError("Apply target size must match the calibration target size")
    return float(calibration["tau"]), str(args.calibration.resolve()), target_size


def overlaps(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def apply(args: argparse.Namespace) -> None:
    """REPAIR ONLY: same fixed tau for all requested identities."""
    train, test = load_partition(args.partition)
    if args.policy == "pgmi":
        tau, source, target_size = get_fixed_threshold(args, train)
    else:
        if args.threshold is not None or args.calibration is not None:
            raise ValueError("Thresholds and calibration apply only to --policy pgmi")
        tau, source, target_size = None, None, args.target_size or DEFAULT_SIZE
    if tau is not None and (not math.isfinite(tau) or not (-1.5 <= tau <= 1.0)):
        raise ValueError("Invalid fixed IoP threshold")
    if len(target_size) != 2 or min(target_size) <= 0:
        raise ValueError("Invalid calibration target size")

    split_ids = {
        "train": train,
        "test": test,
        "all": train + test,
    }[args.split]

    output = args.output_root.resolve()
    if overlaps(output, args.sil_root) or overlaps(output, args.parsing_root):
        raise ValueError("Use a separate output directory outside the input directory trees")
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise ValueError("Output is not empty. Choose a new directory or pass --overwrite.")
    files, missing_ids = scan_sequences(args.sil_root, split_ids)
    if missing_ids:
        print(f"Warning: identities without frames: {missing_ids}")

    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    print(f"Policy={args.policy}, tau={tau}, source={source}, space={args.output_space}")
    for i, sil_path in enumerate(files, 1):
        show_progress(i, len(files))
        parsing_path = match_parsing(sil_path, args.sil_root, args.parsing_root)
        try:
            sil = read_gray(sil_path)
        except ValueError as exc:
            counts["unreadable_silhouette"] += 1
            print(f"Warning: {exc}", file=sys.stderr)
            continue

        parsing = None
        if parsing_path.is_file():
            try:
                parsing = read_gray(parsing_path)
            except ValueError:
                counts["unreadable_parsing"] += 1
        else:
            counts["missing_parsing"] += 1

        if not np.any(sil):
            counts["empty_silhouette"] += 1
        fixed, decision, _ = select_silhouette(
            sil, parsing, target_size, tau, args.output_space, args.policy
        )
        if decision == "replaced" and sil.shape != parsing.shape:
            counts["replaced_different_shape"] += 1
        counts[decision] += 1
        destination = output / sil_path.relative_to(args.sil_root)
        write_png(destination, fixed)
        counts["written"] += 1

    result = {
        "split": args.split,
        "policy": args.policy,
        "threshold_source": source,
        "tau": tau,
        "target_size_wh": list(target_size),
        "output_space": args.output_space,
        "num_identities_requested": len(split_ids),
        "identities_without_frames": missing_ids,
        "scanned_silhouettes": len(files),
        **{k: counts[k] for k in (
            "written", "replaced", "retained", "empty_parsing",
            "missing_or_unreadable_parsing", "missing_parsing",
            "unreadable_parsing", "unreadable_silhouette", "empty_silhouette", "replaced_different_shape",
        )},
        "replacement_ratio": counts["replaced"] / max(counts["written"], 1),
    }
    assert counts["written"] == sum(counts[k] for k in (
        "replaced", "retained", "empty_parsing", "missing_or_unreadable_parsing"
    ))
    save_json(output / "pgmi_apply_report.json", result)
    print(f"Written: {counts['written']:,}")
    print(f"Replaced: {counts['replaced']:,} ({100 * result['replacement_ratio']:.1f}%)")
    print(f"Empty reference masks retained: {counts['empty_parsing']:,}")
    print(f"Output: {output}")


def add_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--partition", type=Path, default=Path(DEFAULT_PARTITION))
    parser.add_argument("--sil-root", type=Path, required=True)
    parser.add_argument("--parsing-root", type=Path, required=True)
    parser.add_argument("--target-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        help="IoP normalization size; default 64 128 for calibration")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cal = commands.add_parser("calibrate", help="Compute IoP and Tukey lower fence on TRAIN_SET")
    add_input_args(cal)
    cal.add_argument("--calibration", type=Path, default=Path(DEFAULT_CALIBRATION))
    cal.add_argument("--report", type=Path, default=Path(DEFAULT_REPORT))
    cal.add_argument("--scores", type=Path, default=None, help="Optional .npy file of valid training IoP scores")
    cal.add_argument("--threshold-decimals", type=int, default=None, choices=range(0, 13),
                     metavar="N", help="Optional rounding of the fixed threshold (default: full precision)")
    cal.add_argument("--exact-threshold", action="store_true",
                     help="Use the full-precision lower fence (default)")

    app = commands.add_parser("apply", help="Apply PGMI with a fixed training-derived threshold")
    add_input_args(app)
    app.add_argument("--policy", choices=("pgmi", "original", "unconditional"), default="pgmi",
                     help="Selective repair, keep the silhouette, or use every valid parsing foreground")
    threshold_input = app.add_mutually_exclusive_group()
    threshold_input.add_argument("--calibration", type=Path)
    threshold_input.add_argument("--threshold", type=float,
                                 help="Use an already calibrated fixed threshold, e.g. 0.7406")
    app.add_argument("--split", choices=("train", "test", "all"), default="all")
    app.add_argument("--output-root", type=Path, required=True)
    app.add_argument("--output-space", choices=("aligned", "original"), default="original",
                     help="Original raster (default), or normalized masks")
    app.add_argument("--overwrite", action="store_true",
                     help="Permit writing into an existing, separate output folder")

    args = parser.parse_args(argv)
    if args.command == "apply" and args.policy == "pgmi" and args.threshold is None:
        args.calibration = args.calibration or Path(DEFAULT_CALIBRATION)
    if args.target_size is not None:
        args.target_size = tuple(args.target_size)
        if min(args.target_size) <= 0:
            parser.error("--target-size requires positive dimensions")
    if args.command == "calibrate":
        args.target_size = args.target_size or DEFAULT_SIZE
        if args.exact_threshold:
            args.threshold_decimals = None
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        for path in (args.sil_root, args.parsing_root):
            if not path.is_dir():
                raise FileNotFoundError(f"Directory not found: {path}")
        if not args.partition.is_file():
            raise FileNotFoundError(f"Partition not found: {args.partition}")
        _cv2()
        if args.command == "calibrate":
            calibrate(args)
        else:
            apply(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"PGMI error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
