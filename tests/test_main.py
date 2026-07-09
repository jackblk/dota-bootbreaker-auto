import pytest

from bootbreaker import main
from bootbreaker.main import build_parser, _ensure_region, _Toggle


def test_debug_flag_default_false():
    args = build_parser().parse_args([])
    assert args.debug is False


def test_debug_flag_can_be_set():
    args = build_parser().parse_args(["--debug"])
    assert args.debug is True


def test_recalibrate_flag_removed():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--recalibrate"])


def test_ensure_region_retries_until_found(monkeypatch):
    # Detection can fail transiently (Dota not foregrounded, loading frame).
    # _ensure_region must keep retrying instead of crashing.
    region = {"left": 1, "top": 2, "width": 3, "height": 4}
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("not found")
        return region

    monkeypatch.setattr(main.capture, "detect_region", flaky)
    monkeypatch.setattr(main.time, "sleep", lambda _s: None)
    toggle = _Toggle()
    toggle.running = True

    assert _ensure_region(toggle) == region
    assert calls["n"] == 3  # failed twice, then succeeded


def test_ensure_region_bails_when_paused(monkeypatch):
    # If the user pauses (F8) before the region is found, stop retrying and
    # return None so the main loop idles until F8 resumes.
    monkeypatch.setattr(
        main.capture, "detect_region",
        lambda: (_ for _ in ()).throw(RuntimeError("not found")),
    )
    monkeypatch.setattr(main.time, "sleep", lambda _s: None)
    toggle = _Toggle()  # running defaults to False

    assert _ensure_region(toggle) is None
