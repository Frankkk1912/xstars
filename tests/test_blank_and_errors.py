"""CCK-8 / LDH Blank columns and n < 3 errors (v1.9.0 M2, M3)."""

from __future__ import annotations

import pandas as pd
import pytest

from xstars import api
from xstars.application.analysis import (
    first_column_is_labels,
    split_labels,
    validate_analysis_frame,
    validate_dialog_frame,
)
from xstars.config import ANALYSIS_VERSION, ExperimentPreset, PrismConfig

# Same table as tests/test_mcp_server.py DOSES. The IC50 below is the 1.8.1
# value on this tree; iterative 3PL fits use the contract tolerance 1e-6
# because they differ slightly between platforms.
DOSES = [
    ["Blank", "Control", "0.1 uM", "0.3 uM", "1 uM", "3 uM", "10 uM", "30 uM"],
    [0.081, 1.452, 1.391, 1.302, 1.051, 0.702, 0.348, 0.171],
    [0.079, 1.498, 1.402, 1.276, 1.021, 0.688, 0.331, 0.182],
    [0.083, 1.420, 1.368, 1.334, 1.077, 0.655, 0.362, 0.165],
]
DOSES_IC50 = 2.3658288587139777

CCK8_BLANK_ONE = [
    ["Blank", "Control", "1 uM", "10 uM"],
    [0.08, 1.45, 1.05, 0.41],
    [None, 1.50, 1.02, 0.39],
    [None, 1.42, 1.08, 0.40],
]
CCK8_BLANK_NONE = [
    ["Blank", "Control", "1 uM", "10 uM"],
    [None, 1.45, 1.05, 0.41],
    [None, 1.50, 1.02, 0.39],
    [None, 1.42, 1.08, 0.40],
]
CCK8_TREATMENT_TWO = [
    ["Blank", "Control", "1 uM", "10 uM"],
    [0.08, 1.45, 1.05, 0.41],
    [0.09, 1.50, 1.02, 0.39],
    [0.07, 1.42, None, 0.40],
]
LDH_BLANK_ONE = [
    ["Spontaneous", "Drug", "Maximum", "Blank"],
    [0.20, 0.50, 1.20, 0.05],
    [0.22, 0.55, 1.22, None],
    [0.24, 0.60, 1.24, None],
]


def test_cck8_blank_with_one_value_is_accepted():
    labels, frame = split_labels(CCK8_BLANK_ONE)
    assert labels is None
    assert list(frame.columns)[0] == "Blank"
    assert not first_column_is_labels(pd.Series([0.08, None, None]))

    result = api.analyze(CCK8_BLANK_ONE, "cck8", plot=False)
    assert result.settings.preset_blank_group == "Blank"
    assert "Blank" not in result.data.columns
    assert list(result.data.columns) == ["Control", "1 uM", "10 uM"]
    blank_mean = 0.08
    control_mean = (1.45 + 1.50 + 1.42) / 3 - blank_mean
    expected = (1.45 - blank_mean) / control_mean * 100
    assert result.data["Control"].iloc[0] == pytest.approx(expected)


def test_cck8_blank_with_zero_values_fails():
    with pytest.raises(ValueError, match="Group 'Blank'") as caught:
        api.analyze(CCK8_BLANK_NONE, "cck8", plot=False)
    text = str(caught.value)
    assert "only 0 valid values" in text
    assert "minimum 1" in text
    assert "Optional next steps" in text


def test_cck8_treatment_group_with_two_values_fails():
    with pytest.raises(ValueError, match="Group '1 uM'") as caught:
        api.analyze(CCK8_TREATMENT_TWO, "cck8", plot=False)
    text = str(caught.value)
    assert "only 2 valid values" in text
    assert "minimum 3" in text
    assert "does not rewrite the table" in text


def test_existing_cck8_ic50_is_unchanged():
    result = api.analyze(DOSES, "cck8", plot=False, preset_fit_ic50=True)
    assert result.dose_response["ic50"] == pytest.approx(DOSES_IC50, rel=1e-6)
    assert result.dose_response["method"] == "three_pl"
    assert ANALYSIS_VERSION == "1.8"


def test_ldh_blank_with_one_value_is_accepted():
    result = api.analyze(LDH_BLANK_ONE, "ldh", plot=False)
    assert result.settings.preset_blank_group == "Blank"
    assert "Blank" not in result.data.columns
    assert "Maximum" not in result.data.columns


def test_ldh_spontaneous_or_maximum_still_need_three_values():
    spontaneous_two = [
        ["Spontaneous", "Drug", "Maximum", "Blank"],
        [0.20, 0.50, 1.20, 0.05],
        [0.22, 0.55, 1.22, 0.06],
        [None, 0.60, 1.24, 0.07],
    ]
    with pytest.raises(ValueError, match="Group 'Spontaneous'"):
        api.analyze(spontaneous_two, "ldh", plot=False)

    maximum_two = [
        ["Spontaneous", "Drug", "Maximum", "Blank"],
        [0.20, 0.50, 1.20, 0.05],
        [0.22, 0.55, 1.22, 0.06],
        [0.24, 0.60, None, 0.07],
    ]
    with pytest.raises(ValueError, match="Group 'Maximum'"):
        api.analyze(maximum_two, "ldh", plot=False)


def test_dialog_accepts_a_custom_named_blank_with_one_value():
    table = [
        ["Medium", "Control", "1 uM", "10 uM"],
        [0.08, 1.45, 1.05, 0.41],
        [None, 1.50, 1.02, 0.39],
        [None, 1.42, 1.08, 0.40],
    ]
    _, frame = split_labels(table)
    validate_dialog_frame(frame)
    config = PrismConfig(experiment_preset=ExperimentPreset.CCK8)
    with pytest.raises(ValueError, match="Group 'Medium'"):
        validate_analysis_frame(frame, config, guess_when_unset=True)

    result = api.analyze(table, "cck8", plot=False, preset_blank_group="Medium")
    assert result.settings.preset_blank_group == "Medium"
    assert "Medium" not in result.data.columns
    with pytest.raises(ValueError, match="Group 'Medium'"):
        api.analyze(table, "cck8", plot=False)


def test_dialog_accepts_sparse_blank_after_another_preset_was_saved():
    _, frame = split_labels(CCK8_BLANK_ONE)
    saved = PrismConfig(experiment_preset=ExperimentPreset.WB)
    with pytest.raises(ValueError, match="Group 'Blank'"):
        validate_analysis_frame(frame, saved, guess_when_unset=True)
    validate_dialog_frame(frame)
    result = api.analyze(CCK8_BLANK_ONE, "cck8", plot=False)
    assert result.settings.preset_blank_group == "Blank"


def test_dialog_still_requires_three_values_in_compared_groups():
    two_sparse = [
        ["Medium", "Control", "1 uM"],
        [0.08, 1.45, 1.05],
        [None, 1.50, None],
        [None, 1.42, 1.08],
    ]
    _, frame = split_labels(two_sparse)
    with pytest.raises(ValueError, match="Groups 'Medium', '1 uM'") as caught:
        validate_dialog_frame(frame)
    text = str(caught.value)
    assert "minimum 3" not in text.split("every other group")[0]
    assert "possible Blank" not in text
    assert "Group 'Medium' has only 1 valid values (minimum 3)" not in text

    hidden_empty = [
        ["Blank", "Control", "Drug"],
        [0.08, 1.45, None],
        [None, 1.50, None],
        [None, 1.42, None],
    ]
    _, frame = split_labels(hidden_empty)
    with pytest.raises(ValueError, match="Group 'Drug'") as caught:
        validate_dialog_frame(frame)
    empty_text = str(caught.value)
    assert "only 0 valid values" in empty_text
    assert "minimum 1" in empty_text
    assert "Group 'Blank'" not in empty_text

    treatment_two = [
        ["Control", "Drug"],
        [1.0, 2.0],
        [1.1, 2.1],
        [1.2, None],
    ]
    _, frame = split_labels(treatment_two)
    validate_dialog_frame(frame)
    with pytest.raises(ValueError, match="Group 'Drug'"):
        api.analyze(treatment_two, "none", plot=False)
    with pytest.raises(ValueError, match="Group '1 uM'"):
        api.analyze(CCK8_TREATMENT_TWO, "cck8", plot=False)


def test_other_presets_still_need_three_values_in_a_blank_named_column():
    table = [
        ["Blank", "Control", "Drug"],
        [0.08, 1.45, 1.05],
        [None, 1.50, 1.02],
        [None, 1.42, 1.08],
    ]
    with pytest.raises(ValueError, match="Group 'Blank'"):
        api.analyze(table, "none", plot=False)
