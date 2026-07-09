import os

import cv2
import numpy as np
import pytest

from bootbreaker import capture
from tests.conftest import DOCS


def test_detect_region_returns_region():
    # A real full-screen grab (modal floating over the client): detect_region
    # must return a plausible in-frame region. main.png is a tight modal crop
    # with no margin around the corner dots, so it can't be used here.
    frame = cv2.imread(os.path.join(DOCS, "full-game-with-ui.png"))
    h, w = frame.shape[:2]

    def fake_grabber(sct=None):
        return frame

    region = capture.detect_region(grabber=fake_grabber)
    assert 0 <= region["left"] and region["left"] + region["width"] <= w, region
    assert 0 <= region["top"] and region["top"] + region["height"] <= h, region


def test_detect_region_raises_when_no_region():
    def black_grabber(sct=None):
        return np.zeros((100, 100, 3), dtype="uint8")

    with pytest.raises(RuntimeError):
        capture.detect_region(grabber=black_grabber)
