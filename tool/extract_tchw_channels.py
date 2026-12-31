#!/usr/bin/env python3
"""从 pickle 中的 T×C×H×W 数组提取指定通道并保持目录结构保存。"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np


@dataclass
class Stats:
    processed: int = 0
    skipped: int = 0
    failed: int = 0


def parse_channel_list(values: Sequence[str]) -> list[int]:
    """同时支持 --channels 0 2 5 和 --channels 0,2,5。"""
    channels: list[int] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                channel = int(part)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(
                    f"通道必须是整数，收到：{part!r}"
                ) from exc
            if channel < 0:
                raise argparse.ArgumentTypeError(
                    f"通道编号必须大于等于 0，收到：{channel}"
                )
            channels.append(channel)

    if not channels:
        raise argparse.ArgumentTypeError("至少需要指定一个通道")
    if len(set(channels)) != len(channels):
        raise argparse.ArgumentTypeError("通道编号不能重复")
    return channels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "递归读取输入目录中的 .pkl 文件，从 T×C×H×W 数组提取指定通道，"
            "并在输出目录中保留 id/type/view/文件名.pkl 结构。"
        )
    )
    parser.add_argument("input_dir", type=Path, help="合并后 pickle 数据的根目录")
    parser.add_argument("output_dir", type=Path, help="提取结果的输出根目录")
    parser.add_argument(
        "--channels",
        nargs="+",
        required=True,
        metavar="INDEX",
        help="通道编号，从 0 开始；例如：--channels 0 2 5 或 --channels 0,2,5",
    )
    parser.add_argument(
        "--mode",
        choices=("multi", "single"),
        default="multi",
        help=(
            "multi：输出 T×C_selected×H×W；"
            "single：只允许一个通道并输出 T×H×W（默认：multi）"
        ),
    )
    parser.add_argument(
        "--file-selection",
        choices=("view", "fixed", "all"),
        default="view",
        help=(
            "选择每个 view 目录中的 pickle："
            "view 表示只处理与 view 目录同名的文件；"
            "fixed 表示只处理 --fixed-name 指定的文件；"
            "all 表示处理全部 .pkl（默认：view）"
        ),
    )
    parser.add_argument(
        "--fixed-name",
        type=str,
        default=None,
        help="fixed 模式下使用的固定文件名，例如 feature.pkl 或 feature",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已经存在的输出文件（默认跳过）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="打印每个文件的输入和输出形状",
    )

    args = parser.parse_args()
    try:
        args.channels = parse_channel_list(args.channels)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    if args.mode == "single" and len(args.channels) != 1:
        parser.error("single 模式必须且只能指定一个通道")

    if args.file_selection == "fixed":
        if not args.fixed_name:
            parser.error("fixed 文件选择模式必须提供 --fixed-name")
        fixed_path = Path(args.fixed_name)
        if fixed_path.name != args.fixed_name or args.fixed_name in {".", ".."}:
            parser.error("--fixed-name 只能是文件名，不能包含目录路径")
        if fixed_path.suffix.lower() != ".pkl":
            args.fixed_name = f"{args.fixed_name}.pkl"
    elif args.fixed_name is not None:
        parser.error("--fixed-name 只能与 --file-selection fixed 一起使用")
    return args


def is_relative_to(path: Path, parent: Path) -> bool:
    """兼容 Python 3.8 的 Path.is_relative_to。"""
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def iter_pickle_files(
    input_dir: Path,
    output_dir: Path,
    file_selection: str,
    fixed_name: str | None,
) -> Iterator[Path]:
    """按指定规则流式选择 pickle；输出目录位于输入目录内时剪掉输出子树。"""
    for current_dir, dir_names, file_names in os.walk(input_dir, topdown=True):
        current_path = Path(current_dir)
        dir_names[:] = [
            name
            for name in dir_names
            if not is_relative_to((current_path / name).resolve(), output_dir)
        ]

        if file_selection == "all":
            for file_name in file_names:
                if file_name.lower().endswith(".pkl"):
                    yield current_path / file_name
            continue

        expected_name = (
            f"{current_path.name}.pkl"
            if file_selection == "view"
            else fixed_name
        )
        if expected_name is None:
            continue

        # Windows 文件名通常不区分大小写，这里在其他系统上也保持同样行为。
        actual_names = {name.casefold(): name for name in file_names}
        actual_name = actual_names.get(expected_name.casefold())
        if actual_name is not None:
            yield current_path / actual_name


def extract_channels(
    array: np.ndarray,
    channels: Sequence[int],
    mode: str,
) -> np.ndarray:
    """从 T×C×H×W 中提取通道。"""
    if not isinstance(array, np.ndarray):
        raise TypeError(f"pickle 内容不是 numpy.ndarray，而是 {type(array).__name__}")
    if array.ndim != 4:
        raise ValueError(f"期望输入维度为 T×C×H×W，实际形状为 {array.shape}")

    channel_count = array.shape[1]
    invalid = [channel for channel in channels if channel >= channel_count]
    if invalid:
        raise IndexError(
            f"通道 {invalid} 超出范围；当前数组共有 {channel_count} 个通道，"
            f"有效范围为 0～{channel_count - 1}"
        )

    if mode == "single":
        # T×C×H×W -> T×H×W
        return array[:, channels[0], :, :]

    # T×C×H×W -> T×C_selected×H×W，并按 --channels 给定顺序排列。
    return array[:, list(channels), :, :]


def save_pickle_atomic(data: np.ndarray, destination: Path) -> None:
    """先写临时文件，再原子替换，避免中断时留下损坏的 pickle。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.tmp"
    )
    try:
        with temporary.open("wb") as file:
            pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def process_file(
    source: Path,
    destination: Path,
    channels: Sequence[int],
    mode: str,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    with source.open("rb") as file:
        array = pickle.load(file)

    input_shape = tuple(array.shape) if isinstance(array, np.ndarray) else ()
    result = extract_channels(array, channels, mode)
    output_shape = tuple(result.shape)
    save_pickle_atomic(result, destination)
    return input_shape, output_shape


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not input_dir.is_dir():
        print(f"错误：输入目录不存在或不是文件夹：{input_dir}", file=sys.stderr)
        return 2
    if input_dir == output_dir:
        print("错误：输入目录和输出目录不能相同。", file=sys.stderr)
        return 2

    stats = Stats()
    print(f"输入目录：{input_dir}")
    print(f"输出目录：{output_dir}")
    print(f"选择通道：{args.channels}")
    if args.file_selection == "view":
        print("文件选择：view 同名模式，例如 000/000.pkl")
    elif args.file_selection == "fixed":
        print(f"文件选择：固定文件名 {args.fixed_name}")
    else:
        print("文件选择：当前目录中的全部 .pkl")
    print(
        "输出格式：T×H×W"
        if args.mode == "single"
        else f"输出格式：T×{len(args.channels)}×H×W"
    )

    found = False
    for source in iter_pickle_files(
        input_dir,
        output_dir,
        args.file_selection,
        args.fixed_name,
    ):
        found = True
        relative_path = source.relative_to(input_dir)
        destination = output_dir / relative_path

        if destination.exists() and not args.overwrite:
            stats.skipped += 1
            if args.verbose:
                print(f"[跳过] {relative_path}")
            continue

        try:
            input_shape, output_shape = process_file(
                source,
                destination,
                args.channels,
                args.mode,
            )
            stats.processed += 1
            if args.verbose:
                print(f"[完成] {relative_path}: {input_shape} -> {output_shape}")
        except Exception as exc:
            stats.failed += 1
            print(f"[失败] {relative_path}：{exc}", file=sys.stderr)

    if not found:
        print(f"没有找到 .pkl 文件：{input_dir}")
        return 0

    print(
        f"处理完成：成功 {stats.processed}，"
        f"跳过 {stats.skipped}，失败 {stats.failed}"
    )
    return 1 if stats.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())


# python extract_tchw_channels.py ./data/S_Sils_HF_SPT_merged ./data/S_HF_merged\
#   --channels 0 2 \
#   --mode multi \
#   --file-selection view \
#   --overwrite
#
# python extract_tchw_channels.py INPUT_DIR OUTPUT_DIR ^
#   --channels 0 1 ^
#   --mode multi ^
#   --file-selection fixed ^
#   --fixed-name feature.pkl
#
# python extract_tchw_channels.py INPUT_DIR OUTPUT_DIR ^
#   --channels 0 1 ^
#   --mode multi ^
#   --file-selection all
#
# python extract_tchw_channels.py ./data/S_Sils_HF_SPT_merged ./data/Sils \
#   --channels 1 \
#   --mode single \
#   --file-selection view
