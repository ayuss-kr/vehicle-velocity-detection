"""Unit tests for shared helpers."""

from __future__ import annotations

import pytest

from utils.helpers import clamp, format_speed, moving_average, resolve_device


def test_moving_average_empty():
    assert moving_average([], 5) == 0.0


def test_moving_average_window():
    values = [10.0, 20.0, 30.0, 40.0]
    assert moving_average(values, 2) == pytest.approx(35.0)
    assert moving_average(values, 10) == pytest.approx(25.0)


def test_clamp():
    assert clamp(5, 0, 10) == 5
    assert clamp(-1, 0, 10) == 0
    assert clamp(99, 0, 10) == 10


def test_format_speed():
    assert format_speed(None) == "..."
    assert format_speed(62.4) == "62 km/h"


def test_resolve_device_cpu():
    assert resolve_device("cpu") == "cpu"
