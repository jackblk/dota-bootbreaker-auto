import os

import cv2
import numpy as np
import pytest

from bootbreaker import capture, detect
from tests.conftest import DOCS, PLAY_REGION


def _region(name):
    img = cv2.imread(os.path.join(DOCS, name))
    assert img is not None, name
    r = PLAY_REGION
    return img[r["top"]:r["top"] + r["height"], r["left"]:r["left"] + r["width"]]


def _rescale(crop, factor):
    """Simulate capturing the region at a different resolution."""
    w = int(round(crop.shape[1] * factor))
    h = int(round(crop.shape[0] * factor))
    interp = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    return cv2.resize(crop, (w, h), interpolation=interp)


# --- normalize() unit behavior ---

def test_normalize_is_noop_at_canonical_width():
    crop = _region("main.png")
    assert crop.shape[1] == 830
    out = capture.normalize(crop)
    assert out.shape[1] == 830
    assert out is crop  # unchanged, same object (fast path)


def test_normalize_resizes_to_canonical_width():
    crop = _rescale(_region("main.png"), 1.3)
    assert crop.shape[1] != 830
    out = capture.normalize(crop)
    assert out.shape[1] == 830
    # aspect preserved
    assert abs(out.shape[0] - round(crop.shape[0] * 830 / crop.shape[1])) <= 1


# --- scale-robustness: detection works at other resolutions after normalize ---
# Coords/expectations are region-local at width 830; normalize brings any scale
# back to 830, so they are directly comparable. Tolerances are a touch looser
# than the native-scale tests to absorb double-resize interpolation jitter.

_SCALES = [0.75, 1.3]


@pytest.mark.parametrize("factor", _SCALES)
@pytest.mark.parametrize("name", [
    "main.png",                                 # LOCK CART POSITION
    "locked-place-before-throw.png",            # THROW BOOT
    "playing-choosing-direction-to-throw.png",  # THROW BOOT + aim sweep
])
def test_prethrow_true_at_other_scales(name, factor):
    frame = capture.normalize(_rescale(_region(name), factor))
    assert detect.detect_prethrow(frame) is True, (name, factor)


@pytest.mark.parametrize("factor", _SCALES)
@pytest.mark.parametrize("name", [
    "playing-boot-visible.png",
    "playing-boot-visible-6.png",
])
def test_prethrow_false_midplay_at_other_scales(name, factor):
    frame = capture.normalize(_rescale(_region(name), factor))
    assert detect.detect_prethrow(frame) is False, (name, factor)


@pytest.mark.parametrize("factor", _SCALES)
@pytest.mark.parametrize("name,expected", [
    ("playing-boot-visible.png", (626, 339)),
    ("playing-boot-visible-3.png", (200, 814)),
    ("playing-boot-visible-6.png", (356, 220)),
])
def test_ball_detected_at_other_scales(name, expected, factor):
    frame = capture.normalize(_rescale(_region(name), factor))
    pos = detect.detect_ball(frame, detect.detect_cart(frame))
    assert pos is not None, (name, factor)
    assert abs(pos[0] - expected[0]) <= 40, (name, factor, pos)
    assert abs(pos[1] - expected[1]) <= 40, (name, factor, pos)


@pytest.mark.parametrize("factor", _SCALES)
def test_cart_centered_at_other_scales(factor):
    frame = capture.normalize(_rescale(_region("main.png"), factor))
    pos = detect.detect_cart(frame)
    assert pos is not None, factor
    assert abs(pos[0] - 418) <= 25, (factor, pos)


def test_grab_play_normalizes_capture():
    class FakeSct:
        def grab(self, box):
            # BGRA frame at a non-canonical width (simulates another resolution)
            return np.zeros((1000, 1245, 4), dtype="uint8")

    region = {"left": 0, "top": 0, "width": 1245, "height": 1000}
    frame = capture.grab_play(region, sct=FakeSct())
    assert frame.shape[1] == 830
