"""Screen capture via mss, plus one-time play-region calibration."""

import cv2
import mss
import numpy as np

from bootbreaker import detect


def _to_bgr(shot) -> np.ndarray:
    arr = np.asarray(shot)  # BGRA
    return arr[:, :, :3]  # drop alpha -> BGR (channel order matches OpenCV)


_CANON_WIDTH = 830  # reference region width all detection thresholds + the
#                     key-icon template were tuned at (see tests/conftest.py)


def normalize(image: np.ndarray) -> np.ndarray:
    """Resize a play-region crop to the canonical width so every detector runs
    at the scale it was tuned at, making detection resolution-independent.
    Returns the input unchanged when it is already canonical width."""
    w = image.shape[1]
    if w == _CANON_WIDTH:
        return image
    scale = _CANON_WIDTH / w
    h = round(image.shape[0] * scale)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, (_CANON_WIDTH, h), interpolation=interp)


def grab(region: dict, sct=None) -> np.ndarray:
    box = {
        "left": region["left"],
        "top": region["top"],
        "width": region["width"],
        "height": region["height"],
    }
    if sct is not None:
        return _to_bgr(sct.grab(box))
    with mss.mss() as s:
        return _to_bgr(s.grab(box))


def grab_play(region: dict, sct=None) -> np.ndarray:
    """Grab the play region and normalize it to canonical width so all
    detection runs at the tuned scale regardless of screen resolution."""
    return normalize(grab(region, sct))


def grab_fullscreen(sct=None) -> np.ndarray:
    if sct is not None:
        return _to_bgr(sct.grab(sct.monitors[1]))
    with mss.mss() as s:
        return _to_bgr(s.grab(s.monitors[1]))


def detect_region(grabber=grab_fullscreen) -> dict:
    """Auto-detect the play region from a fullscreen grab and return it.
    Detected fresh each run (no persistence), so it never goes stale across
    resolution / DPI / UI-scale changes. Raises if the region can't be found."""
    image = grabber()
    region = detect.detect_play_region(image)
    if region is None:
        raise RuntimeError(
            "Could not find the Bootbreaker play area. Make sure Dota is "
            "visible and windowed, then press F8 again."
        )
    return region
