# -*- coding: utf-8 -*-
"""
SUSTech1K pretreatment with Parsing-Guided Modality Interchange (PGMI).

IoP is computed using the same largest-contour alignment and binary masks
as PGMI.py. A fixed, training-calibrated threshold is used for every frame.

Input:
    GaitParsing/<sid>/<seq>/<view>/<frame>.png
    Silhouette/<sid>/<seq>/<view>/Sils_aligned/<frame>.png

Output (unchanged from the original pretreatment):
    <output>/Parsing/<sid>/<seq>/<view>/<view>-<frame>.png
    <output>/Silhouette/<sid>/<seq>/<view>/<view>-<frame>.png

The aligned 64x128 masks are used only for IoP computation.
The output images keep the original raster of the selected source.
GaitParsing copies under Parsing are auxiliary PGMI outputs; the Parsing
branch of SimpleGait should still use CDGNet as described in the paper.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm


# =====================================================================
# Fixed PGMI parameters
# =====================================================================

# (width, height), exactly as in the IoP calibration script.
SCORE_TARGET_SIZE = (64, 128)

# Full-precision threshold obtained from the training-set calibration.
# The manuscript reports this value as 0.7406.
REPLACE_THRESHOLD = 0.7405983211846094


# =====================================================================
# Helpers: image I/O and IoP calculation
# =====================================================================

def read_gray_image(path: Path) -> Optional[np.ndarray]:
    """Read a grayscale image, including paths with non-ASCII characters."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except (OSError, ValueError, cv2.error):
        return None


def write_gray_image(path: Path, image: np.ndarray) -> None:
    """Write a grayscale PNG and raise an error if encoding/writing fails."""
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Unable to encode PNG: {path}")
    data.tofile(str(path))


def foreground(image: np.ndarray) -> np.ndarray:
    """Convert a zero-background silhouette or parsing map to 0/255."""
    if image is None or image.ndim != 2:
        raise ValueError("Expected a readable, two-dimensional mask")
    return (image > 0).astype(np.uint8) * 255


def align_and_resize(
        image: np.ndarray,
        target_size: Tuple[int, int] = SCORE_TARGET_SIZE
) -> np.ndarray:
    """
    Match the IoP alignment in PGMI.py:
      1. Convert the input to a binary foreground mask.
      2. Find the largest external contour and crop its bounding box.
      3. Resize with aspect ratio preserved (nearest-neighbor interpolation).
      4. Center the result in a zero-padded target canvas.

    target_size is (width, height). The returned shape is (height, width).
    """
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError("Target width and height must be positive")

    mask = foreground(image)
    canvas = np.zeros((target_h, target_w), dtype=np.uint8)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return canvas

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    cropped = mask[y:y + h, x:x + w]

    # Preserve the original aspect ratio.
    scale = min(target_w / w, target_h / h)
    resized_w = max(1, min(target_w, int(w * scale)))
    resized_h = max(1, min(target_h, int(h * scale)))

    resized = cv2.resize(
        cropped,
        (resized_w, resized_h),
        interpolation=cv2.INTER_NEAREST,
    )

    paste_x = (target_w - resized_w) // 2
    paste_y = (target_h - resized_h) // 2

    canvas[
        paste_y:paste_y + resized_h,
        paste_x:paste_x + resized_w,
    ] = resized

    return canvas


def iop_from_aligned_masks(
        silhouette: np.ndarray,
        parsing_map: np.ndarray,
) -> Optional[float]:
    """
    IoP(S, P) = |S intersect P| / |P|.

    Return None when the GaitParsing foreground is empty.
    Boolean intersection avoids dependence on foreground label values.
    """
    if silhouette.shape != parsing_map.shape:
        raise ValueError("IoP requires masks with equal spatial dimensions")

    sil_mask = silhouette > 0
    parsing_mask = parsing_map > 0

    parsing_area = np.count_nonzero(parsing_mask)
    if parsing_area == 0:
        return None

    intersection_area = np.count_nonzero(sil_mask & parsing_mask)
    return float(intersection_area / parsing_area)


def calculate_iop_score(
        silhouette: np.ndarray,
        parsing_map: np.ndarray,
        target_size: Tuple[int, int] = SCORE_TARGET_SIZE,
) -> Optional[float]:
    """Compute IoP using normalized binary foreground masks."""
    sil_processed = align_and_resize(silhouette, target_size)
    parsing_processed = align_and_resize(parsing_map, target_size)

    return iop_from_aligned_masks(sil_processed, parsing_processed)


def repair_silhouette(
        silhouette: np.ndarray,
        parsing_map: np.ndarray,
) -> Tuple[np.ndarray, Optional[float], str]:
    """
    Apply PGMI with the original full-precision threshold.

    Preserve the original-resolution silhouette if the IoP is high enough
    or if the reference parsing foreground is empty. Otherwise use the
    binary foreground of the original-resolution GaitParsing map.

    The independently aligned masks are never saved by this function.
    """
    score = calculate_iop_score(
        silhouette,
        parsing_map,
        SCORE_TARGET_SIZE,
    )

    if score is None:
        return silhouette, None, "empty_parsing"

    if score < REPLACE_THRESHOLD:
        return foreground(parsing_map), score, "replaced"

    return silhouette, score, "retained"


# =====================================================================
# Core worker function
# =====================================================================

def process_image_group_robust(
        img_groups: Tuple,
        output_path: Path,
        sil_root_path: str,
        img_size: int = 64,
        verbose: bool = False,
) -> Tuple[list[str], Counter]:
    """
    Process one (subject, sequence, view) group.

    img_size is retained for compatibility with the original CLI.
    As in the original executed code, no final resize is applied.
    """
    sinfo = img_groups[0]  # (subject_id, sequence_type, view_angle)
    img_paths = img_groups[1]

    warnings = []
    counts = Counter()

    # The original silhouette directory hierarchy is preserved.
    try:
        sil_dir = (
            Path(sil_root_path)
            / sinfo[0]
            / sinfo[1]
            / sinfo[2]
            / "Sils_aligned"
        )
        sil_list = sorted(sil_dir.glob("*.png"))

        if not sil_list:
            warnings.append(f"在剪影目录 {sil_dir} 中未找到任何 .png 文件。")
            counts["missing_silhouette"] += len(img_paths)
            return warnings, counts

        # Exact frame-name matching, identical to the calibration mapping.
        sil_by_name = {p.name: p for p in sil_list}

    except Exception as exc:
        warnings.append(f"为 {sinfo} 构建剪影路径时出错: {exc}")
        counts["failed"] += len(img_paths)
        return warnings, counts

    # Preserve the original two-modality output directory structure.
    output_path_parsing = (
        output_path / "Parsing" / sinfo[0] / sinfo[1] / sinfo[2]
    )
    output_path_sil = (
        output_path / "Silhouette" / sinfo[0] / sinfo[1] / sinfo[2]
    )
    try:
        output_path_parsing.mkdir(parents=True, exist_ok=True)
        output_path_sil.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        warnings.append(f"为 {sinfo} 建立输出目录失败: {exc}")
        counts["failed"] += len(img_paths)
        return warnings, counts

    for frame_idx, img_file in enumerate(sorted(img_paths)):
        counts["visited"] += 1
        try:
            frame_name = img_file.name

            # ----------------------------------------------------------
            # 1. Load the paired, original-resolution images.
            # ----------------------------------------------------------
            sil_path = sil_by_name.get(frame_name)
            if sil_path is None:
                # Never fall back to frame index: missing frames can
                # produce incorrect silhouette/parsing correspondences.
                warnings.append(
                    f"{sinfo}: 未找到同名剪影 {frame_name}，跳过该帧。"
                )
                counts["missing_silhouette"] += 1
                continue

            img = read_gray_image(img_file)
            img_sil = read_gray_image(sil_path)

            if img is None or img_sil is None:
                warnings.append(
                    f"{sinfo}: 图像读取失败，parsing={img_file}, "
                    f"silhouette={sil_path}"
                )
                counts["unreadable_pair"] += 1
                continue

            if not np.any(img_sil):
                counts["empty_silhouette"] += 1

            # ----------------------------------------------------------
            # 2. Compute IoP and selectively repair the silhouette.
            # ----------------------------------------------------------
            final_sil, score, decision = repair_silhouette(img_sil, img)

            if verbose and decision == "replaced":
                logging.debug(
                    "[%s / %s] IoP=%.8f < %s, replace silhouette.",
                    sinfo,
                    frame_name,
                    score,
                    REPLACE_THRESHOLD,
                )

            # An empty parsing foreground has no valid IoP reference.
            # In that case repair_silhouette returns the original silhouette.
            if decision == "replaced" and img_sil.shape != img.shape:
                # Do not rescale to force equality: the original pipeline
                # performs its later GPS alignment independently.
                counts["replaced_different_shape"] += 1

            # ----------------------------------------------------------
            # 3. Save the selected original-resolution images.
            # ----------------------------------------------------------
            # Preserve the original view-prefixed file naming.
            dst_file_parsing = output_path_parsing / f"{sinfo[2]}-{frame_name}"
            dst_file_sil = output_path_sil / f"{sinfo[2]}-{frame_name}"

            # Save the original GaitParsing map (preserving semantic labels).
            # Save either the original silhouette or the binary repair mask.
            # No final cut_and_resize is applied.
            write_gray_image(dst_file_parsing, img)
            write_gray_image(dst_file_sil, final_sil)

            counts["written"] += 1
            counts[decision] += 1

        except Exception as exc:
            warnings.append(
                f"处理 {sinfo} 的第 {frame_idx} 帧 ({img_file}) 时出错: {exc}"
            )
            counts["failed"] += 1

    return warnings, counts


# =====================================================================
# Main data dispatch: keep the original sequence-based multiprocessing
# =====================================================================

def pretreat(
        input_path: Path,
        output_path: Path,
        sil_root_path: str,
        img_size: int = 64,
        workers: int = 4,
        verbose: bool = False,
        debug_serial: bool = False,
) -> Counter:
    """Scan, group and process the dataset using a fixed PGMI threshold."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    sil_root = Path(sil_root_path)

    for root in (input_path, sil_root):
        if not root.is_dir():
            raise FileNotFoundError(f"找不到输入目录: {root}")

    # A separate output root preserves every source file.
    resolved_output = output_path.resolve()
    for root in (input_path.resolve(), sil_root.resolve()):
        if (
            resolved_output == root
            or root in resolved_output.parents
            or resolved_output in root.parents
        ):
            raise ValueError(
                f"输出目录不能与输入目录重叠: {resolved_output} / {root}"
            )

    img_groups = defaultdict(list)
    logging.info("正在列出主模态输入目录中的 .png 文件: %s", input_path)

    file_list = sorted(input_path.rglob("*.png"))
    logging.info("发现 %d 个 .png 文件，开始分组...", len(file_list))

    # Match original path convention: .../<sid>/<seq>/<view>/<frame>.png.
    # Avoid overwriting an output if the input has duplicate frame keys.
    seen_frame_keys = set()
    totals = Counter()
    for img_path in tqdm(file_list, desc="分组文件"):
        if img_path.name.lower() == "gei.png":
            continue

        parts = img_path.relative_to(input_path).parts
        if len(parts) < 4:
            logging.warning("路径 %s 不符合 .../sid/seq/view/*.png，已跳过。", img_path)
            totals["invalid_path"] += 1
            continue

        sid, seq, view = parts[-4], parts[-3], parts[-2]
        frame_key = (sid, seq, view, img_path.name)
        if frame_key in seen_frame_keys:
            logging.warning("重复输入帧 %s，已跳过。", img_path)
            totals["duplicate_frame"] += 1
            continue
        seen_frame_keys.add(frame_key)

        img_groups[(sid, seq, view)].append(img_path)

    logging.info("总共发现 %d 个序列。", len(img_groups))
    if not img_groups:
        logging.warning("未找到任何有效序列，程序退出。")
        return totals

    totals["input_frames"] = sum(len(paths) for paths in img_groups.values())
    sorted_groups = sorted(img_groups.items())
    all_warnings = []

    p_process_func = partial(
        process_image_group_robust,
        output_path=output_path,
        sil_root_path=str(sil_root),
        img_size=img_size,
        verbose=verbose,
    )

    def collect(worker_result):
        worker_warnings, worker_counts = worker_result
        all_warnings.extend(worker_warnings)
        totals.update(worker_counts)

    with tqdm(total=len(sorted_groups), desc="预处理", unit="sequence") as progress:
        if debug_serial or workers <= 1:
            logging.info("串行调试模式。")
            for group in sorted_groups:
                collect(p_process_func(group))
                progress.update(1)
        else:
            logging.info("使用 %d 个工作进程。", workers)
            with mp.Pool(workers) as pool:
                for result in pool.imap_unordered(p_process_func, sorted_groups):
                    collect(result)
                    progress.update(1)

    logging.info("预处理计算完成。")

    if all_warnings:
        logging.warning("从工作进程收集到 %d 条警告。", len(all_warnings))
        for message in sorted(set(all_warnings)):
            logging.warning("%s", message)

    # Statistics cover frames that were actually written; keep the exact tau.
    written = totals["written"]
    replaced = totals["replaced"]
    replacement_ratio = 100.0 * replaced / written if written else 0.0

    assert written == (
        totals["replaced"] + totals["retained"] + totals["empty_parsing"]
    )

    logging.info("=" * 70)
    logging.info("PGMI summary")
    logging.info("Fixed threshold: %s", REPLACE_THRESHOLD)
    logging.info("IoP target size (W, H): %s", SCORE_TARGET_SIZE)
    logging.info("Input parsing frames: %d", totals["input_frames"])
    logging.info("Output pairs: %d", written)
    logging.info("Replaced: %d (%.1f%% of written pairs)", replaced, replacement_ratio)
    logging.info("Retained (IoP >= tau): %d", totals["retained"])
    logging.info("Empty parsing, original silhouette retained: %d", totals["empty_parsing"])
    logging.info("Empty input silhouette: %d", totals["empty_silhouette"])
    logging.info("Replaced, source shapes differ: %d", totals["replaced_different_shape"])
    logging.info("Missing exact silhouette match: %d", totals["missing_silhouette"])
    logging.info("Unreadable image pairs: %d", totals["unreadable_pair"])
    logging.info("Failed frames: %d", totals["failed"])
    logging.info("Duplicate input frame keys: %d", totals["duplicate_frame"])
    logging.info("Invalid input paths: %d", totals["invalid_path"])
    logging.info("=" * 70)

    return totals


# =====================================================================
# Original command-line interface
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SUSTech1K PGMI pretreatment with a fixed training threshold."
    )
    parser.add_argument(
        "-i", "--input_path",
        required=True,
        type=str,
        help="GaitParsing 目录。",
    )
    parser.add_argument(
        "-o", "--output_path",
        required=True,
        type=str,
        help="处理后数据的输出根目录。",
    )
    parser.add_argument(
        "-s", "--sil_root_path",
        required=True,
        type=str,
        help="原始剪影根目录。",
    )
    parser.add_argument(
        "-l", "--log_file",
        default="./pretreatment_robust.log",
        type=str,
        help="日志文件路径。",
    )
    parser.add_argument(
        "-n", "--n_workers",
        default=8,
        type=int,
        help="工作进程数量。",
    )
    parser.add_argument(
        "-r", "--img_size",
        default=64,
        type=int,
        help="保留原版兼容参数。PGMI 输出仍使用原始分辨率。",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="启用详细调试日志。",
    )
    parser.add_argument(
        "--debug-serial",
        action="store_true",
        help="禁用多进程，便于检查个别序列。",
    )
    args = parser.parse_args()

    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        filename=str(log_path),
        filemode="w",
        encoding="utf-8",
        format="[%(asctime)s | %(levelname)s | %(processName)s]: %(message)s",
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(
        logging.Formatter("[%(asctime)s | %(levelname)s]: %(message)s")
    )
    logging.getLogger("").addHandler(console)

    print("\n" + "=" * 60)
    print("PGMI pretreatment")
    print(f"  Workers: {1 if args.debug_serial else max(args.n_workers, 1)}")
    print(f"  IoP normalization (W, H): {SCORE_TARGET_SIZE}")
    print(f"  Fixed threshold: {REPLACE_THRESHOLD}")
    print("  Final image size: original resolution")
    print(f"  GaitParsing: {args.input_path}")
    print(f"  Silhouette: {args.sil_root_path}")
    print(f"  Output: {args.output_path}")
    print(f"  Log: {log_path.resolve()}")
    print("=" * 60 + "\n")

    pretreat(
        input_path=Path(args.input_path),
        output_path=Path(args.output_path),
        sil_root_path=args.sil_root_path,
        img_size=args.img_size,
        workers=args.n_workers,
        verbose=args.verbose,
        debug_serial=args.debug_serial,
    )


if __name__ == "__main__":
    mp.freeze_support()  # Support Windows multiprocessing.
    main()
