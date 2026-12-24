import os
import threading

import cv2
import numpy as np
import onnxruntime as ort


class GameObjectDetector:
    _session_cache = {}
    _cache_lock = threading.Lock()

    def __init__(self, model_path, conf_thres=0.5, iou_thres=0.45):
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.session, self._infer_lock = self._get_or_create_session(model_path)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        raw_shape = inp.shape[2:]
        if (
            len(raw_shape) == 2
            and isinstance(raw_shape[0], int) and raw_shape[0] > 0
            and isinstance(raw_shape[1], int) and raw_shape[1] > 0
        ):
            self.input_shape = (raw_shape[0], raw_shape[1])
        else:
            self.input_shape = (640, 640)

    @classmethod
    def _get_or_create_session(cls, model_path: str):
        key = os.path.abspath(model_path)
        with cls._cache_lock:
            cached = cls._session_cache.get(key)
            if cached is not None:
                return cached

            available = ort.get_available_providers()
            preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
            providers = [p for p in preferred if p in available] or available

            if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception as exc:
                    print(f"[!] onnxruntime preload_dlls skipped: {exc}")

            try:
                session = ort.InferenceSession(model_path, providers=providers)
            except Exception as exc:
                if providers != ["CPUExecutionProvider"] and "CPUExecutionProvider" in available:
                    print(
                        f"[!] ONNX session init failed with {providers} ({exc}); "
                        "falling back to CPUExecutionProvider"
                    )
                    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
                else:
                    raise
            entry = (session, threading.Lock())
            cls._session_cache[key] = entry
            return entry

    def preprocess(self, img_bgr):
        if img_bgr.ndim == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        elif img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

        h, w = img_bgr.shape[:2]
        in_h, in_w = self.input_shape
        # 等比缩放并 Padding (Letterbox)
        scale = min(in_h / h, in_w / w)
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

        pad_x = (in_w - nw) // 2
        pad_y = (in_h - nh) // 2
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

        # 归一化并转置为 NCHW
        blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        return np.expand_dims(blob, axis=0), scale, pad_x, pad_y

    def detect(self, screenshot_bgr):
        if (
            screenshot_bgr is None
            or getattr(screenshot_bgr, "ndim", 0) < 2
            or getattr(screenshot_bgr, "size", 0) == 0
        ):
            return []

        orig_h, orig_w = screenshot_bgr.shape[:2]
        if orig_h <= 0 or orig_w <= 0:
            return []

        blob, scale, pad_x, pad_y = self.preprocess(screenshot_bgr)
        with self._infer_lock:
            outputs = self.session.run(None, {self.input_name: blob})[0]

        # 解析输出并转换回原始图像坐标系
        # outputs shape: [1, num_classes + 4, num_anchors]
        if outputs.ndim == 3:
            predictions = outputs[0].T
        elif outputs.ndim == 2:
            predictions = outputs.T
        else:
            predictions = np.squeeze(outputs).T

        if predictions.ndim != 2 or predictions.shape[1] <= 4 or predictions.shape[0] == 0:
            return []

        boxes = predictions[:, :4]
        scores = predictions[:, 4:]

        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)

        mask = confidences >= self.conf_thres
        boxes, confidences, class_ids = boxes[mask], confidences[mask], class_ids[mask]
        if len(boxes) == 0:
            return []

        xyxy_boxes = []
        nms_boxes = []
        nms_scores = []
        kept_class_ids = []
        for box, conf, cls_id in zip(boxes, confidences, class_ids):
            # 将 (cx, cy, w, h) 转为原始图像坐标
            cx, cy, bw, bh = box
            x1 = max(0, min(orig_w, int((cx - bw / 2 - pad_x) / scale)))
            y1 = max(0, min(orig_h, int((cy - bh / 2 - pad_y) / scale)))
            x2 = max(0, min(orig_w, int((cx + bw / 2 - pad_x) / scale)))
            y2 = max(0, min(orig_h, int((cy + bh / 2 - pad_y) / scale)))
            if x2 <= x1 or y2 <= y1:
                continue
            xyxy_boxes.append([x1, y1, x2, y2])
            nms_boxes.append([x1, y1, x2 - x1, y2 - y1])
            nms_scores.append(float(conf))
            kept_class_ids.append(int(cls_id))

        if not nms_boxes:
            return []

        indices = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, self.conf_thres, self.iou_thres)
        if indices is None or len(indices) == 0:
            return []

        results = []
        for idx in np.asarray(indices).flatten().tolist():
            results.append({
                "class_id": kept_class_ids[idx],
                "confidence": nms_scores[idx],
                "box": xyxy_boxes[idx],
            })

        results.sort(key=lambda item: item["confidence"], reverse=True)
        return results