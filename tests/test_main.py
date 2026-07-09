import pytest

from bootbreaker.main import build_parser


def test_debug_flag_default_false():
    args = build_parser().parse_args([])
    assert args.debug is False


def test_debug_flag_can_be_set():
    args = build_parser().parse_args(["--debug"])
    assert args.debug is True


def test_recalibrate_flag_removed():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--recalibrate"])
