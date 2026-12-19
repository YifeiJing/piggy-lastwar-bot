# -*- coding: utf-8 -*-
import os
import sys
import time

import cv2

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vision.detector import GameObjectDetector


def detect_dig_existence(img, detector=None):
    if img is None:
        return False
    if detector is None:
        detector = GameObjectDetector(os.path.join('models', 'dig_model.onnx'))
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
    detector = GameObjectDetector(os.path.join('models', 'dig_model.onnx'))

    if len(sys.argv) == 2:
        img = cv2.imread(sys.argv[1])
        if img is None:
            print(f'[-] Failed to read image: {sys.argv[1]}')
            sys.exit(1)
        determine_dig_type(img, detector)
    elif len(sys.argv) == 3 and sys.argv[1] == 'list':
        with open(sys.argv[2], 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                buf = [part.strip() for part in line.split(',')]
                if len(buf) < 2:
                    continue
                img = cv2.imread(buf[0])
                if img is None:
                    print(f'[-] Failed to read image: {buf[0]}')
                    continue
                determine_dig_type(img, detector)
                expected = 'drone' if int(buf[1]) == 0 else 'excavator'
                print(f'file: {buf[0]}, type: {expected}')
    else:
        print('Usage: python tools/detect_dig.py <image_path> | list <csv_path>')