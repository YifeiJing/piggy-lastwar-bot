# -*- coding: utf-8 -*-
import argparse
import os
import sys

import cv2 as cv

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    from config import DUMP_DIR
except ImportError:
    DUMP_DIR = os.path.join(_ROOT, 'dumps')

DEFAULT_OUT_PATH = os.path.join(DUMP_DIR, 'annotated_image.png')


def annotate_photo(image_path, pos, out_path=DEFAULT_OUT_PATH):
    img = cv.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return False

    annotated_img = img.copy()
    cv.rectangle(annotated_img, (pos[0], pos[1]), (pos[0] + 50, pos[1] + 50), (0, 255, 0), 2)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if not cv.imwrite(out_path, annotated_img):
        print(f"Error: Could not save annotated image to {out_path}")
        return False
    print(f"[+] Saved annotated image to {out_path}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Draw a 50x50 marker rectangle on an image')
    parser.add_argument('image_path', help='Input image path')
    parser.add_argument('x', type=int, help='Top-left X coordinate')
    parser.add_argument('y', type=int, help='Top-left Y coordinate')
    parser.add_argument('--out', default=DEFAULT_OUT_PATH, help='Output image path (default in config.DUMP_DIR)')
    args = parser.parse_args()

    if not annotate_photo(args.image_path, (args.x, args.y), out_path=args.out):
        sys.exit(1)