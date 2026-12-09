"""Style file draft: round trip and lenient reading."""

from __future__ import annotations

import json

import pytest

from xstars import style_file
from xstars.config import ChartType, FigureStyle, PrismConfig


def test_round_trip_keeps_the_look_only():
    source = PrismConfig(figure_style=FigureStyle.SOLID, frame=True, chart_type=ChartType.BOX,
                         palette=["#112233", "#445566"], title="Not a style", paired=True)
    restored, skipped = style_file.loads(style_file.dumps(source), PrismConfig())
    assert skipped == []
    assert restored.figure_style is FigureStyle.SOLID and restored.frame
    assert restored.chart_type is ChartType.BOX
    assert restored.palette == ["#112233", "#445566"]
    assert restored.title == "" and restored.paired is False


def test_unknown_and_invalid_values_are_skipped():
    document = style_file.style_from_config(PrismConfig())
    document["figure"]["figure_style"] = "glitter"
    document["figure"]["fig_width"] = 99
    document["figure"]["new_thing"] = 1
    document["colors"]["palette"] = ["red"]
    document["extra_section"] = {}
    config, skipped = style_file.apply_style(document, PrismConfig())
    assert set(skipped) == {"figure.figure_style", "figure.fig_width", "figure.new_thing", "colors.palette"}
    assert config.figure_style is PrismConfig().figure_style


def test_not_a_style_file():
    with pytest.raises(ValueError):
        style_file.loads(json.dumps({"format": "other"}), PrismConfig())
    with pytest.raises(ValueError):
        style_file.loads("not json", PrismConfig())
