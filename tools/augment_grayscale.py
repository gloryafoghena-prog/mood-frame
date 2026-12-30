"""Offline grayscale + CLAHE augmentation tool for training emotion datasets (e.g., FER-2013).

Removes skin-tone color bias and equalizes shadows before model fine-tuning.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def augment_folder(src_dir: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    written = 0

    for img_path in src_dir.rglob("*"):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        rel = img_path.relative_to(src_dir).parent
        out_folder = dst_dir / rel
        out_folder.mkdir(parents=True, exist_ok=True)

        eq = clahe.apply(gray)
        flipped = cv2.flip(eq, 1)
        bright = cv2.convertScaleAbs(eq, alpha=1.12, beta=10)

        stem = img_path.stem
        cv2.imwrite(str(out_folder / f"{stem}_clahe.png"), eq)
        cv2.imwrite(str(out_folder / f"{stem}_flip.png"), flipped)
        cv2.imwrite(str(out_folder / f"{stem}_bright.png"), bright)
        written += 3

    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Apply grayscale + CLAHE augmentation to face datasets.")
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    count = augment_folder(args.input_dir, args.output_dir)
    print(f"Created {count} augmented grayscale images in {args.output_dir}")
