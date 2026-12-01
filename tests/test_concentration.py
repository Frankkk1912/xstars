"""Reading dose concentrations from column headers."""

import pytest

from xstars.tools.concentration import parse_dose_headers


@pytest.mark.parametrize(
    ("headers", "expected", "unit"),
    [
        (["0.1uM", "1uM", "10uM", "100uM"], [0.1, 1, 10, 100], "µM"),
        (["1 µM", "2 μM", "3 (µM)"], [1, 2, 3], "µM"),  # both micro signs
        (["1e-3", "0.5", "10.0"], [0.001, 0.5, 10], ""),  # Excel numeric headers
        (["5 ug/ml", "10 µg/mL", "20 μg/mL"], [5, 10, 20], "µg/mL"),
        (["１ µM", "5 umol/L", "1,000 µM"], [1, 5, 1000], "µM"),
        (["H2O2 100 µM", "H2O2 200 µM", "H2O2 400 µM"], [100, 200, 400], "µM"),
        (["5-FU_1uM", "5-FU_2uM", "5-FU_4uM"], [1, 2, 4], "µM"),
        (["100 nM", "500 nM", "1 µM"], [100, 500, 1000], "nM"),
        (["100 nM", "1 µM", "10 µM"], [0.1, 1, 10], "µM"),
    ],
)
def test_headers_are_read_in_order(headers, expected, unit):
    doses = parse_dose_headers(headers)
    assert doses.columns == headers
    assert doses.concentrations == expected
    assert doses.unit == unit


def test_control_blank_zero_and_vehicle_stay_out_of_the_fit():
    doses = parse_dose_headers(
        ["Blank", "Ctrl 1", "DMSO", "0 µM", "1 µM", "10 µM", "100 µM"],
        exclude=["Blank", "Ctrl 1"],
    )
    assert doses.concentrations == [1, 10, 100]
    assert doses.skipped == ["DMSO", "0 µM"]
    assert doses.summary() == "1, 10, 100 µM"


@pytest.mark.parametrize(
    ("headers", "reason"),
    [
        (["Dose_1", "Dose_2", "Dose_3"], "'Dose_1' is not a concentration"),
        (["siRNA-1", "1 µM", "2 µM"], "'siRNA-1' is not a concentration"),
        (["24h", "48h", "72h"], "'24h' is not a concentration"),
        (["Day 1", "Day 2", "Day 3"], "'Day 1' is not a concentration"),
        (["0,1 µM", "1 µM", "10 µM"], "'0,1 µM' is not a concentration"),
        (["-1 µM", "1 µM", "10 µM"], "'-1 µM' is not a concentration"),
        (["1 uMM", "2 µM", "3 µM"], "'1 uMM' is not a concentration"),
        (["1", "2 µM", "3 µM"], "some do not"),
        (["1 µM", "2 µM", "3 mg/mL"], "cannot be converted"),
        (["1000 nM", "1 µM", "10 µM"], "same concentration"),
        (["A 1 µM", "A 2 µM", "B 1 µM"], "more than one compound"),
        (["1 µM", "2 µM"], "Found 2 concentration"),
        (["siRNA", "OE"], "Found 0 concentration"),
    ],
)
def test_unclear_headers_are_refused_with_a_reason(headers, reason):
    with pytest.raises(ValueError, match=reason):
        parse_dose_headers(headers)
