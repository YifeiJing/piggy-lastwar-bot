# -*- coding: utf-8 -*-
import argparse
import os
import sys
import time

import cv2

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import MODEL_DIR
from vision.detector import GameObjectDetector

DEFAULT_DIG_MODEL = os.path.join(MODEL_DIR, 'dig_model.onnx')


def detect_dig_existence(img, detector=None, model_path: str = DEFAULT_DIG_MODEL):
    if img is None:
        return False
    if detector is None:
        detector = GameObjectDetector(model_path)
    res = detector.detect(img)
    return len(res) > 0


def determine_dig_type(img, detector):
    if img is None:
        print('[-] Input image is None')
        return -1
    start = time.perf_counter()
    res = detector.detect(img)
    end = time.perf_counter()
    print(f'Detection cost: {end - start:.6f} seconds')
    if len(res) == 0:
        return -1
    class_id = res[0]['class_id']
    box = res[0]['box']
    if class_id == 0:
        print(f'Drone found: {box}')
    elif class_id == 1:
        print(f'Excavator found: {box}')
    return class_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run ONNX dig object detector on an image or CSV list')
    parser.add_argument('--model', default=DEFAULT_DIG_MODEL, help='Path to dig_model.onnx (default from config.MODEL_DIR)')
    parser.add_argument('target', nargs='+', help='<image_path> OR list <csv_path>')
    args = parser.parse_args()

    detector = GameObjectDetector(args.model)

    if len(args.target) == 1:
        img = cv2.imread(args.target[0])
        if img is None:
            print(f'[-] Failed to read image: {args.target[0]}')
            sys.exit(1)
        determine_dig_type(img, detector)
    elif len(args.target) == 2 and args.target[0] == 'list':
        with open(args.target[1], 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                buf = [part.strip() for part in line.split(',')]
                if len(buf) < 2:
                    continue
                try:
                    label = int(buf[1])
                except (ValueError, IndexError):
                    continue
                img = cv2.imread(buf[0])
                if img is None:
                    print(f'[-] Failed to read image: {buf[0]}')
                    continue
                determine_dig_type(img, detector)
                expected = 'drone' if label == 0 else 'excavator'
                print(f'file: {buf[0]}, type: {expected}')
    else:
        parser.error('Expected <image_path> or: list <csv_path>')