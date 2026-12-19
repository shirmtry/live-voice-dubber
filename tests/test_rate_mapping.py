"""Tests for the speed -> edge-tts rate mapping."""
from __future__ import annotations

import pytest

from app.constants import speed_to_rate
from app.pipeline import tts as tts_module


@pytest.mark.parametrize(
    "speed,expected",
    [
        (1.2, "+20%"),
        (0.9, "-10%"),
        (1.0, "+0%"),
        (1.5, "+50%"),
        (0.8, "-20%"),
        (1.05, "+5%"),
        (0.85, "-15%"),
        (1.25, "+25%"),
        (1.35, "+35%"),
        (0.95, "-5%"),
    ],
)
def test_speed_to_rate(speed: float, expected: str) -> None:
    assert speed_to_rate(speed) == expected


def test_rate_mapping_is_reexported_by_tts_module() -> None:
    assert tts_module.speed_to_rate(1.2) == "+20%"


def test_rate_has_no_float_artifacts() -> None:
    # (1.2 - 1.0) * 100 == 19.999999999999996 in binary floating point.
    assert speed_to_rate(1.2) == "+20%"
    assert speed_to_rate(0.9) == "-10%"
    assert speed_to_rate(1.1) == "+10%"
    assert speed_to_rate(1.15) == "+15%"
    assert speed_to_rate(0.85) == "-15%"
