# -*- coding: utf-8 -*-
"""OCR wrapper: a lazy, shared rapidocr engine for on-screen text checks.

rapidocr 3.x API: RapidOCR() (bundled PP-OCRv6 models, CPU onnxruntime),
callable with an image, returns RapidOCROutput with .txts/.boxes/.scores."""
import threading
import time
from typing import Iterable, List, Optional, Tuple

import numpy as np
from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR


def _crop_image(
    image,
    scan_area: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[Optional[np.ndarray], int, int]:
    """Clamp scan_area to image bounds and return (cropped, off_x, off_y)."""
    if image is None or getattr(image, 'size', 0) == 0:
        return None, 0, 0
    if scan_area is None:
        return image, 0, 0
    h, w = image.shape[:2]
    x1 = max(0, min(w, int(scan_area[0])))
    y1 = max(0, min(h, int(scan_area[1])))
    x2 = max(0, min(w, int(scan_area[2])))
    y2 = max(0, min(h, int(scan_area[3])))
    if x2 <= x1 or y2 <= y1:
        return None, 0, 0
    return image[y1:y2, x1:x2], x1, y1


def _box_to_xyxy(box, off_x: int = 0, off_y: int = 0) -> Optional[List[int]]:
    """Normalize a 4-point polygon [[x,y], ...] or flat [x1,y1,x2,y2] to [min_x, min_y, max_x, max_y]."""
    arr = np.asarray(box)
    if arr.ndim == 2 and arr.shape[0] >= 1 and arr.shape[1] >= 2:
        min_x = int(np.min(arr[:, 0])) + off_x
        min_y = int(np.min(arr[:, 1])) + off_y
        max_x = int(np.max(arr[:, 0])) + off_x
        max_y = int(np.max(arr[:, 1])) + off_y
        return [min_x, min_y, max_x, max_y]
    if arr.ndim == 1 and arr.size == 4:
        x1, y1, x2, y2 = int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3])
        return [
            min(x1, x2) + off_x,
            min(y1, y2) + off_y,
            max(x1, x2) + off_x,
            max(y1, y2) + off_y,
        ]
    return None


def _format_texts_preview(texts: List[str], max_chars: int = 200) -> str:
    preview = repr(texts)
    if len(preview) > max_chars:
        return preview[:max_chars - 3] + '...'
    return preview


def _parse_score(value) -> Optional[float]:
    """Return a finite float score, or None for None/bool/non-numeric/non-finite values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(parsed):
        return None
    return parsed


class OCREngine:
    """Shared, lazily-loaded rapidocr engine.

    The model load takes a few seconds, so the engine is created on first
    use and shared by every task and the engine loop."""

    _instance = None
    _korean_instance = None
    _instance_lock = threading.Lock()
    verbose: bool = False

    def __init__(self, verbose: Optional[bool] = None, params: Optional[dict] = None):
        self._ocr = None
        self._params = dict(params) if params is not None else {'Global.use_cls': False}
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        if verbose is not None:
            self.verbose = bool(verbose)

    @classmethod
    def shared(cls) -> 'OCREngine':
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def shared_korean(cls) -> 'OCREngine':
        """Lazy shared RapidOCR engine with Korean Hangul recognition (PP-OCRv5 mobile)."""
        with cls._instance_lock:
            if cls._korean_instance is None:
                cls._korean_instance = cls(
                    params={
                        'Global.use_cls': False,
                        'Rec.ocr_version': OCRVersion.PPOCRV5,
                        'Rec.lang_type': LangRec.KOREAN,
                        'Rec.model_type': ModelType.MOBILE,
                    }
                )
            return cls._korean_instance

    def _engine(self) -> RapidOCR:
        if self._ocr is None:
            with self._load_lock:
                if self._ocr is None:
                    # Game UI text is always upright; disable 180-deg angle cls
                    # so short timers like "00:00:46" aren't flipped to "97:00:00".
                    self._ocr = RapidOCR(params=self._params)
        return self._ocr

    def _run_ocr(self, image):
        engine = self._engine()
        with self._infer_lock:
            return engine(image)

    def extract_texts(
        self,
        image,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        min_score: float = 0.0,
        debug: bool = False,
    ) -> List[str]:
        """All recognized text fragments in the image (empty if none/None)."""
        start_time = time.perf_counter()
        cropped, _, _ = _crop_image(image, scan_area)
        if cropped is None:
            return []
        try:
            result = self._run_ocr(cropped)
        except Exception as exc:
            print(f'[-] OCR failed (area={scan_area}): {exc}')
            return []
        end_time = time.perf_counter()
        txts = getattr(result, 'txts', None) if result is not None else None
        scores = getattr(result, 'scores', None) if result is not None else None
        threshold = _parse_score(min_score)
        if threshold is None or threshold < 0.0:
            threshold = 0.0
        if txts is None:
            texts: List[str] = []
        elif threshold > 0.0 and scores is not None:
            texts = []
            for t, s in zip(txts, scores):
                if not isinstance(t, str) or not t:
                    continue
                parsed = _parse_score(s)
                if parsed is not None and parsed >= threshold:
                    texts.append(t)
        else:
            texts = [t for t in txts if isinstance(t, str) and t]
        if debug or self.verbose:
            print(f'[OCR] area={scan_area} ({end_time - start_time:.2f}s) -> {_format_texts_preview(texts)}')
        return texts

    def extract_items(
        self,
        image,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        min_score: float = 0.0,
        debug: bool = False,
    ) -> List[Tuple[str, List[int], float]]:
        """Run OCR once and return [(text, [x1, y1, x2, y2], score), ...] in full-image coordinates."""
        start_time = time.perf_counter()
        cropped, off_x, off_y = _crop_image(image, scan_area)
        if cropped is None:
            return []
        try:
            result = self._run_ocr(cropped)
        except Exception as exc:
            print(f'[-] OCR failed (area={scan_area}): {exc}')
            return []
        end_time = time.perf_counter()
        txts = getattr(result, 'txts', None) if result is not None else None
        boxes = getattr(result, 'boxes', None) if result is not None else None
        scores = getattr(result, 'scores', None) if result is not None else None
        if txts is None or boxes is None:
            if debug or self.verbose:
                print(f'[OCR] area={scan_area} ({end_time - start_time:.2f}s) -> []')
            return []
        threshold = _parse_score(min_score)
        if threshold is None or threshold < 0.0:
            threshold = 0.0
        scores_list = None
        if scores is not None:
            try:
                scores_list = list(scores)
            except TypeError:
                scores_list = None
        items: List[Tuple[str, List[int], float]] = []
        for idx, (text, box) in enumerate(zip(txts, boxes)):
            if not isinstance(text, str) or not text:
                continue
            if scores_list is not None and idx < len(scores_list):
                parsed = _parse_score(scores_list[idx])
                if parsed is None:
                    if threshold > 0.0:
                        continue
                    score = 0.0
                else:
                    if threshold > 0.0 and parsed < threshold:
                        continue
                    score = parsed
            else:
                score = 1.0
                if threshold > 0.0 and score < threshold:
                    continue
            xyxy = _box_to_xyxy(box, off_x, off_y)
            if xyxy is None:
                continue
            items.append((text, xyxy, score))
        if debug or self.verbose:
            preview_texts = [t for t, _, _ in items]
            print(f'[OCR] area={scan_area} ({end_time - start_time:.2f}s) -> {_format_texts_preview(preview_texts)}')
        return items

    def find_any_keyword_center(
        self,
        image,
        keywords: Iterable[str],
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        case_sensitive: bool = False,
        min_score: float = 0.0,
        debug: bool = False,
    ) -> Optional[Tuple[int, int]]:
        """Run OCR once and return the (cx, cy) center of the first matching keyword.

        Strictly preserves keyword priority order: outer loop over ``keywords``,
        inner loop over extracted OCR items.
        """
        if keywords is None:
            return None
        valid_keywords = [kw for kw in keywords if isinstance(kw, str) and kw]
        if not valid_keywords:
            return None
        items = self.extract_items(image, scan_area=scan_area, min_score=min_score, debug=debug)
        if not items:
            return None
        if case_sensitive:
            for kw in valid_keywords:
                for text, box, _ in items:
                    if kw in text:
                        return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        else:
            lowered_items = [(text.lower(), box) for text, box, _ in items]
            for kw in valid_keywords:
                needle = kw.lower()
                for haystack, box in lowered_items:
                    if needle in haystack:
                        return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        return None

    def check_text_exists(
        self,
        image,
        target_text: str,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        min_score: float = 0.0,
        debug: bool = False,
    ) -> bool:
        """True if target_text appears (as a substring) on the screen."""
        if not isinstance(target_text, str) or not target_text:
            return False
        return any(
            target_text in text
            for text in self.extract_texts(image, scan_area=scan_area, min_score=min_score, debug=debug)
        )

    def get_text_position(
        self,
        image,
        target_text: str,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        min_score: float = 0.0,
        debug: bool = False,
        case_sensitive: bool = True,
    ) -> Optional[List[int]]:
        """Returns [min_x, min_y, max_x, max_y] of target_text in full-image coordinates, else None."""
        if not isinstance(target_text, str) or not target_text:
            return None
        start_time = time.perf_counter()
        cropped, off_x, off_y = _crop_image(image, scan_area)
        if cropped is None:
            return None
        try:
            result = self._run_ocr(cropped)
        except Exception as exc:
            print(f'[-] OCR failed (target={target_text!r}, area={scan_area}): {exc}')
            return None
        end_time = time.perf_counter()
        txts = getattr(result, 'txts', None) if result is not None else None
        boxes = getattr(result, 'boxes', None) if result is not None else None
        scores = getattr(result, 'scores', None) if result is not None else None
        texts = [t for t in txts if isinstance(t, str) and t] if txts is not None else []
        if debug or self.verbose:
            print(f'[OCR] target={target_text!r} area={scan_area} ({end_time - start_time:.2f}s) -> {_format_texts_preview(texts)}')
        if txts is None or boxes is None:
            return None
        threshold = _parse_score(min_score)
        if threshold is None or threshold < 0.0:
            threshold = 0.0
        scores_list = None
        if threshold > 0.0 and scores is not None:
            try:
                scores_list = list(scores)
            except TypeError:
                scores_list = None
        use_scores = scores_list is not None
        needle = target_text if case_sensitive else target_text.lower()
        for idx, (text, box) in enumerate(zip(txts, boxes)):
            if not isinstance(text, str) or not text:
                continue
            if use_scores:
                if idx >= len(scores_list):
                    continue
                parsed = _parse_score(scores_list[idx])
                if parsed is None or parsed < threshold:
                    continue
            haystack = text if case_sensitive else text.lower()
            if needle in haystack:
                xyxy = _box_to_xyxy(box, off_x, off_y)
                if xyxy is not None:
                    return xyxy
        return None


def measure_ocr_performance(image, iterations: int = 10) -> float:
    """Measures the average time taken for OCR over a number of iterations."""
    if image is None or iterations <= 0:
        return 0.0
    ocr_engine = OCREngine.shared()
    total_time = 0.0
    for _ in range(iterations):
        start_time = time.perf_counter()
        ocr_engine.extract_texts(image)
        end_time = time.perf_counter()
        total_time += (end_time - start_time)
    return total_time / iterations