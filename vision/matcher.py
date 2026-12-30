# -*- coding: utf-8 -*-
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def _read_image(path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """Read an image via np.fromfile + cv2.imdecode so non-ASCII Windows paths work."""
    try:
        raw = np.fromfile(path, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if raw.size == 0:
        return None
    try:
        return cv2.imdecode(raw, flags)
    except cv2.error:
        return None


def _to_gray(img: np.ndarray) -> Optional[np.ndarray]:
    if img is None or getattr(img, 'size', 0) == 0:
        return None
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        if img.shape[2] == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return None


def _clamp_roi(
    shape: Tuple[int, ...],
    scan_area: Tuple[int, int, int, int],
    scale: float = 1.0,
) -> Optional[Tuple[int, int, int, int]]:
    img_h, img_w = shape[:2]
    x1 = max(0, min(img_w, int(scan_area[0] * scale)))
    y1 = max(0, min(img_h, int(scan_area[1] * scale)))
    x2 = max(0, min(img_w, int(scan_area[2] * scale)))
    y2 = max(0, min(img_h, int(scan_area[3] * scale)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


class TemplateMatcher:
    _template_cache: Dict[Tuple[str, object], Tuple[float, object]] = {}
    _cache_lock = threading.Lock()

    @classmethod
    def _load_template(cls, template_path: str, grayscale: bool = True) -> Optional[np.ndarray]:
        if not template_path:
            return None
        try:
            mtime = os.path.getmtime(template_path)
        except OSError:
            mtime = None

        cache_key = (os.path.normcase(os.path.abspath(template_path)), grayscale)
        if mtime is not None:
            with cls._cache_lock:
                cached = cls._template_cache.get(cache_key)
                if cached is not None and cached[0] == mtime:
                    return cached[1]

        template = _read_image(template_path, cv2.IMREAD_COLOR)
        if template is None or getattr(template, 'size', 0) == 0:
            if mtime is not None:
                with cls._cache_lock:
                    cls._template_cache.pop(cache_key, None)
            return None

        if grayscale:
            template = _to_gray(template)
            if template is None:
                return None

        if mtime is not None:
            with cls._cache_lock:
                cls._template_cache[cache_key] = (mtime, template)
        return template

    @classmethod
    def _load_masked_template(cls, template_path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Load a 4-channel BGRA PNG and return (gray_template, alpha_mask)."""
        if not template_path:
            return None
        try:
            mtime = os.path.getmtime(template_path)
        except OSError:
            mtime = None

        cache_key = (os.path.normcase(os.path.abspath(template_path)), 'masked')
        if mtime is not None:
            with cls._cache_lock:
                cached = cls._template_cache.get(cache_key)
                if cached is not None and cached[0] == mtime:
                    return cached[1]

        raw = _read_image(template_path, cv2.IMREAD_UNCHANGED)
        if raw is None or getattr(raw, 'size', 0) == 0 or raw.ndim != 3 or raw.shape[2] != 4:
            if mtime is not None:
                with cls._cache_lock:
                    cls._template_cache.pop(cache_key, None)
            return None

        gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        mask = np.where(raw[:, :, 3] > 0, np.uint8(255), np.uint8(0))
        if int(np.count_nonzero(mask)) == 0:
            return None

        pair = (gray, mask)
        if mtime is not None:
            with cls._cache_lock:
                cls._template_cache[cache_key] = (mtime, pair)
        return pair

    @classmethod
    def clear_cache(cls) -> None:
        with cls._cache_lock:
            cls._template_cache.clear()

    @staticmethod
    def find_template_img(
        screen: np.ndarray,
        template_img: np.ndarray,
        threshold: float = 0.82,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        scale: float = 1.0,
        min_brightness_ratio: Optional[float] = None,
    ) -> Optional[Tuple[int, int]]:
        if screen is None or getattr(screen, 'size', 0) == 0 or scale <= 0:
            return None
        if template_img is None or getattr(template_img, 'size', 0) == 0:
            return None

        template = _to_gray(template_img)
        if template is None or template.size == 0:
            return None

        offset_x, offset_y = 0, 0
        screen_crop = screen
        if scan_area is not None:
            # scan_area is specified in reference 900x1600 coordinates
            roi = _clamp_roi(screen.shape, scan_area, scale=scale)
            if roi is None:
                return None
            x1, y1, x2, y2 = roi
            screen_crop = screen[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1

        screen_gray = _to_gray(screen_crop)
        if screen_gray is None or screen_gray.size == 0:
            return None

        if scale != 1.0:
            t_h, t_w = template.shape[:2]
            new_w, new_h = int(t_w * scale), int(t_h * scale)
            if new_w <= 0 or new_h <= 0:
                return None
            template = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_AREA)

        t_h, t_w = template.shape[:2]
        s_h, s_w = screen_gray.shape[:2]
        if s_h < t_h or s_w < t_w:
            return None

        res = cv2.matchTemplate(screen_gray, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if np.isfinite(max_val) and max_val >= threshold:
            if min_brightness_ratio is not None and min_brightness_ratio > 0:
                tpl_mean = float(template.mean())
                if tpl_mean > 0:
                    x0, y0 = max_loc
                    patch = screen_gray[y0:y0 + t_h, x0:x0 + t_w]
                    if float(patch.mean()) / tpl_mean < float(min_brightness_ratio):
                        return None
            center_x = max_loc[0] + t_w // 2 + offset_x
            center_y = max_loc[1] + t_h // 2 + offset_y
            return center_x, center_y
        return None

    @staticmethod
    def find_template(
        screen: np.ndarray,
        template_path: str,
        threshold: float = 0.82,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        scale: float = 1.0,
        min_brightness_ratio: Optional[float] = None,
    ) -> Optional[Tuple[int, int]]:
        if screen is None or getattr(screen, 'size', 0) == 0 or scale <= 0:
            return None

        template = TemplateMatcher._load_template(template_path, grayscale=True)
        if template is None:
            return None

        return TemplateMatcher.find_template_img(
            screen,
            template,
            threshold=threshold,
            scan_area=scan_area,
            scale=scale,
            min_brightness_ratio=min_brightness_ratio,
        )

    @staticmethod
    def find_template_color(
        screen: np.ndarray,
        template_path: str,
        threshold: float = 0.82,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        scale: float = 1.0,
    ) -> Optional[Tuple[int, int]]:
        """Match template in BGR color space (distinguishes same-shape buttons of different colors)."""
        if screen is None or getattr(screen, 'size', 0) == 0 or scale <= 0:
            return None

        template = TemplateMatcher._load_template(template_path, grayscale=False)
        if template is None or getattr(template, 'size', 0) == 0:
            return None

        offset_x, offset_y = 0, 0
        screen_crop = screen
        if scan_area is not None:
            roi = _clamp_roi(screen.shape, scan_area, scale=scale)
            if roi is None:
                return None
            x1, y1, x2, y2 = roi
            screen_crop = screen[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1

        if screen_crop.size == 0:
            return None

        if screen_crop.ndim != template.ndim or (
            screen_crop.ndim == 3 and screen_crop.shape[2] != template.shape[2]
        ):
            if (
                screen_crop.ndim == 3
                and screen_crop.shape[2] == 4
                and template.ndim == 3
                and template.shape[2] == 3
            ):
                screen_crop = cv2.cvtColor(screen_crop, cv2.COLOR_BGRA2BGR)
            else:
                screen_crop = _to_gray(screen_crop)
                template = _to_gray(template)
                if screen_crop is None or template is None:
                    return None

        if scale != 1.0:
            t_h, t_w = template.shape[:2]
            new_w, new_h = int(t_w * scale), int(t_h * scale)
            if new_w <= 0 or new_h <= 0:
                return None
            template = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_AREA)

        t_h, t_w = template.shape[:2]
        s_h, s_w = screen_crop.shape[:2]
        if s_h < t_h or s_w < t_w:
            return None

        res = cv2.matchTemplate(screen_crop, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if np.isfinite(max_val) and max_val >= threshold:
            center_x = max_loc[0] + t_w // 2 + offset_x
            center_y = max_loc[1] + t_h // 2 + offset_y
            return center_x, center_y
        return None

    @staticmethod
    def find_all_templates(
        screen: np.ndarray,
        template_path: str,
        threshold: float = 0.82,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[Tuple[int, int]]:
        if screen is None or getattr(screen, 'size', 0) == 0:
            return []

        template = TemplateMatcher._load_template(template_path, grayscale=False)
        if template is None or getattr(template, 'size', 0) == 0:
            return []

        offset_x, offset_y = 0, 0
        screen_crop = screen
        if scan_area is not None:
            roi = _clamp_roi(screen.shape, scan_area, scale=1.0)
            if roi is None:
                return []
            x1, y1, x2, y2 = roi
            screen_crop = screen[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1

        if screen_crop.size == 0:
            return []

        if screen_crop.ndim != template.ndim or (
            screen_crop.ndim == 3 and screen_crop.shape[2] != template.shape[2]
        ):
            if (
                screen_crop.ndim == 3
                and screen_crop.shape[2] == 4
                and template.ndim == 3
                and template.shape[2] == 3
            ):
                screen_crop = cv2.cvtColor(screen_crop, cv2.COLOR_BGRA2BGR)
            else:
                screen_crop = _to_gray(screen_crop)
                template = _to_gray(template)
                if screen_crop is None or template is None:
                    return []

        t_h, t_w = template.shape[:2]
        s_h, s_w = screen_crop.shape[:2]
        if s_h < t_h or s_w < t_w:
            return []

        res = cv2.matchTemplate(screen_crop, template, cv2.TM_CCOEFF_NORMED)
        loc = np.where(np.isfinite(res) & (res >= threshold))

        points = []
        for pt in zip(*loc[::-1]):
            points.append((int(pt[0]) + t_w // 2 + offset_x, int(pt[1]) + t_h // 2 + offset_y))
        return points

    @staticmethod
    def find_all_masked(
        screen: np.ndarray,
        template_path: str,
        threshold: float = 0.82,
        scan_area: Optional[Tuple[int, int, int, int]] = None,
        min_distance: int = 50,
    ) -> List[Tuple[int, int, int, int, float]]:
        """Find all non-overlapping matches of a BGRA masked template.

        Returns [(center_x, center_y, top_left_x, top_left_y, score), ...] in
        full-screen coordinates, sorted by descending score with greedy NMS.
        """
        if screen is None or getattr(screen, 'size', 0) == 0:
            return []

        loaded = TemplateMatcher._load_masked_template(template_path)
        if loaded is None:
            return []
        tmpl_gray, mask = loaded

        screen_gray = _to_gray(screen)
        if screen_gray is None:
            return []

        offset_x, offset_y = 0, 0
        screen_crop = screen_gray
        if scan_area is not None:
            roi = _clamp_roi(screen_gray.shape, scan_area, scale=1.0)
            if roi is None:
                return []
            x1, y1, x2, y2 = roi
            screen_crop = screen_gray[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1

        t_h, t_w = tmpl_gray.shape[:2]
        s_h, s_w = screen_crop.shape[:2]
        if s_h < t_h or s_w < t_w:
            return []

        res = cv2.matchTemplate(screen_crop, tmpl_gray, cv2.TM_CCOEFF_NORMED, mask=mask)
        finite = np.isfinite(res)
        ys, xs = np.where(finite & (res >= threshold))
        if ys.size == 0:
            return []

        scores = res[ys, xs]
        order = np.argsort(scores)[::-1]
        min_dist_sq = max(0, int(min_distance)) ** 2
        hits: List[Tuple[int, int, int, int, float]] = []
        for idx in order:
            lx = int(xs[idx]) + offset_x
            ly = int(ys[idx]) + offset_y
            cx = lx + t_w // 2
            cy = ly + t_h // 2
            if any((cx - ox) ** 2 + (cy - oy) ** 2 < min_dist_sq for ox, oy, _, _, _ in hits):
                continue
            hits.append((cx, cy, lx, ly, float(scores[idx])))
        return hits

    @staticmethod
    def match_masked_portrait(
        portrait_img: np.ndarray,
        template_img: np.ndarray,
        visible_mask: np.ndarray,
        min_visible_pixels: int = 150,
    ) -> float:
        """Compute best masked NCC of ``template_img`` inside ``portrait_img`` over
        pixels where ``visible_mask > 0`` (e.g., excluding a center skull overlay).

        Supports both learned 58x40 upper-face templates and full ~69x69 portraits.
        Returns a score in [-1.0, 1.0], or -1.0 if matching is not possible.
        """
        p_gray = _to_gray(portrait_img)
        t_gray = _to_gray(template_img)
        if p_gray is None or t_gray is None or visible_mask is None:
            return -1.0

        p_h, p_w = p_gray.shape[:2]
        if visible_mask.shape[:2] != (p_h, p_w):
            return -1.0

        t_h, t_w = t_gray.shape[:2]
        if t_h > p_h or t_w > p_w:
            # Resize slightly larger legacy portraits (e.g. 71x71 -> 70x70) to fit
            if t_h <= p_h + 4 and t_w <= p_w + 4:
                t_gray = cv2.resize(t_gray, (min(t_w, p_w), min(t_h, p_h)), interpolation=cv2.INTER_AREA)
                t_h, t_w = t_gray.shape[:2]
            else:
                return -1.0

        max_dx = p_w - t_w
        max_dy = min(8, p_h - t_h)
        mask_bool = visible_mask > 0
        best = -1.0
        for dy in range(0, max_dy + 1):
            for dx in range(0, max_dx + 1):
                m_slice = mask_bool[dy:dy + t_h, dx:dx + t_w]
                if int(np.count_nonzero(m_slice)) < min_visible_pixels:
                    continue
                p_vals = p_gray[dy:dy + t_h, dx:dx + t_w][m_slice].astype(np.float32)
                t_vals = t_gray[m_slice].astype(np.float32)
                p_vals -= p_vals.mean()
                t_vals -= t_vals.mean()
                denom = float(np.linalg.norm(p_vals) * np.linalg.norm(t_vals))
                if denom <= 1e-6:
                    continue
                score = float(np.dot(p_vals, t_vals) / denom)
                if np.isfinite(score) and score > best:
                    best = score
        return best


def measure_template_matching_performance(
    screen: np.ndarray,
    template_path: str,
    threshold: float = 0.82,
    iterations: int = 10,
    scan_range=None,
) -> float:
    if screen is None or getattr(screen, 'size', 0) == 0 or iterations <= 0:
        return 0.0

    screen_to_use = screen
    if scan_range is not None:
        roi = _clamp_roi(screen.shape, scan_range, scale=1.0)
        if roi is None:
            return 0.0
        x1, y1, x2, y2 = roi
        screen_to_use = screen[y1:y2, x1:x2]

    total_time = 0.0
    for _ in range(iterations):
        start_time = time.perf_counter()
        TemplateMatcher.find_template(screen_to_use, template_path, threshold)
        end_time = time.perf_counter()
        total_time += (end_time - start_time)
    return total_time / iterations
