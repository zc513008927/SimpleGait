"""Convert every parsing PNG to a 0/255 silhouette, preserving relative paths."""
from pathlib import Path
import argparse
import cv2
import numpy as np
from PGMI import overlaps, write_png


def convert_to_silhouette(img_path, save_path):
    # Indexed PNGs decode through their palette. Background must be black.
    path = Path(img_path)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unreadable input: {path}")
    mask = image > 0 if image.ndim == 2 else np.any(image[..., :3] > 0, axis=2)
    write_png(Path(save_path), mask.astype(np.uint8) * 255)
    return bool(mask.any())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.is_dir() or overlaps(args.input, args.output):
        parser.error("Provide an existing input and a separate output directory")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be empty")
    written = empty = 0
    for path in args.input.rglob("*.png"):
        if path.name.lower() == "gei.png":
            continue
        valid = convert_to_silhouette(path, args.output / path.relative_to(args.input))
        written += 1
        empty += int(not valid)
    if not written:
        parser.error("No parsing PNG frames found")
    print(f"Written {written} masks, including {empty} empty masks")


if __name__ == "__main__":
    main()
