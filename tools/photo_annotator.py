# -*- coding: utf-8 -*-
import os
import sys

import cv2 as cv


def annotate_photo(image_path, pos, out_path='dumps/annotated_image.png'):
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
    if len(sys.argv) != 4:
        print("Usage: python photo_annotator.py <image_path> <x> <y>")
        sys.exit(1)

    image_path = sys.argv[1]
    x = int(sys.argv[2])
    y = int(sys.argv[3])

    if not annotate_photo(image_path, (x, y)):
        sys.exit(1)