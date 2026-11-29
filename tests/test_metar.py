import math

import pytest

from fogseg.metar import (
    ceiling_amount,
    ceiling_m,
    ceiling_range_m,
    has_shallow_fog,
    is_auto,
    prevailing_visibility_m,
)


def test_visibility_from_main_body():
    metar = "EDDM 280450Z AUTO 05002KT 7000 1300 R08L/P2000N BR NCD M04/M04 Q1034 NOSIG"
    assert prevailing_visibility_m(metar) == 7000


def test_visibility_ignores_rvr_and_trend():
    metar = "LOWW 010050Z 00000KT 0400 R29/1200N FG VV002 01/01 Q1030 TEMPO 2000 BR"
    assert prevailing_visibility_m(metar) == 400


def test_minimum_visibility_with_direction_does_not_replace_prevailing():
    metar = "EDDM 280450Z 05002KT 4000 2800NE BR NCD M04/M04 Q1034"
    assert prevailing_visibility_m(metar) == 4000


def test_cavok_and_9999_mean_10_km():
    cavok = "EDDF 010050Z 22005KT CAVOK 05/02 Q1020"
    assert prevailing_visibility_m(cavok) == 10000
    assert ceiling_m(cavok) == math.inf

    unlimited = "EDDF 010050Z 22005KT 9999 FEW030 05/02 Q1020"
    assert prevailing_visibility_m(unlimited) == 10000


def test_missing_visibility_is_nan():
    metar = "EDDM 010050Z AUTO 22005KT //// NCD 05/02 Q1020"
    assert math.isnan(prevailing_visibility_m(metar))


def test_ceiling_is_lowest_broken_layer():
    metar = "EDDF 010050Z 22005KT 9999 FEW005 SCT008 BKN012 OVC030 05/02 Q1020"
    assert ceiling_m(metar) == pytest.approx(12 * 100 * 0.3048)


def test_vertical_visibility_is_a_ceiling():
    metar = "LOWW 010050Z 00000KT 0100 FG VV001 01/01 Q1030"
    assert ceiling_m(metar) == pytest.approx(30.48)


def test_few_and_scattered_are_no_ceiling():
    metar = "EDDF 010050Z 22005KT 9999 FEW005 SCT008 05/02 Q1020"
    assert ceiling_m(metar) == math.inf


@pytest.mark.parametrize("no_cloud_code", ["NSC", "NCD", "SKC", "CLR"])
def test_no_cloud_codes_are_no_ceiling(no_cloud_code):
    metar = f"EDDF 010050Z 22005KT 9999 {no_cloud_code} 05/02 Q1020"
    assert ceiling_m(metar) == math.inf


def test_unknown_layer_height_is_nan():
    broken = "EDDF 010050Z 22005KT 9999 BKN/// 05/02 Q1020"
    assert math.isnan(ceiling_m(broken))

    unknown_cumulonimbus = "EDDF 010050Z 22005KT 9999 //////CB 05/02 Q1020"
    assert math.isnan(ceiling_m(unknown_cumulonimbus))


@pytest.mark.parametrize(
    ("layers", "expected"),
    [
        ("FEW005 //////CB", math.nan),
        ("FEW005 //////", math.nan),
        ("//////CB", math.nan),
        ("BKN004 //////CB", 4 * 100 * 0.3048),
        ("FEW005", math.inf),
    ],
)
def test_unknown_layer_makes_the_ceiling_unknown_unless_a_known_one_lies_below(layers, expected):
    metar = f"EDDF 010050Z 22005KT 9999 {layers} 05/02 Q1020"
    assert ceiling_m(metar) == pytest.approx(expected, nan_ok=True)


def test_missing_cloud_information_is_nan():
    metar = "EDDM 010050Z AUTO 22005KT 9999 05/02 Q1020"
    assert math.isnan(ceiling_m(metar))


def test_trend_layers_are_ignored():
    metar = "EDDF 010050Z 22005KT 9999 SCT040 05/02 Q1020 BECMG BKN005"
    assert ceiling_m(metar) == math.inf


def test_remark_layers_are_ignored():
    metar = "KJFK 010051Z 22005KT 9999 FEW030 05/02 Q1020 RMK BKN005"
    assert ceiling_m(metar) == math.inf


def test_correction_prefix():
    metar = "COR EDDM 280650Z AUTO VRB01KT 4400 BR NCD M04/M05 Q1035"
    assert prevailing_visibility_m(metar) == 4400


def test_is_auto():
    assert is_auto("EDDF 202050Z AUTO 24005KT 0300 FG VV001 04/04 Q1020")
    assert not is_auto("EDDF 202050Z 24005KT 9999 FEW040 04/02 Q1020 RMK AUTO")


def test_ceiling_amount_is_the_layer_of_the_ceiling():
    assert ceiling_amount("LOWW 202050Z 0800 BR SCT002 BKN004 OVC010 03/03 Q1025") == "BKN"
    assert ceiling_amount("LOWW 202050Z 0100 FG VV001 03/03 Q1025") == "VV"
    assert ceiling_amount("LOWW 202050Z CAVOK 03/01 Q1025") == ""


@pytest.mark.parametrize("layers", ["FEW005", "FEW005 //////CB", "//////"])
def test_ceiling_amount_is_empty_without_a_known_ceiling_layer(layers):
    assert ceiling_amount(f"EDDF 010050Z 22005KT 9999 {layers} 05/02 Q1020") == ""


@pytest.mark.parametrize("layer", ["BKN///", "VV///"])
def test_ceiling_amount_is_empty_when_the_ceiling_base_is_unknown(layer):
    # The diagnosis and the score table then agree: neither counts it as a known ceiling
    metar = f"EDDF 010050Z 22005KT 9999 {layer} 05/02 Q1020"
    assert math.isnan(ceiling_m(metar))
    assert ceiling_amount(metar) == ""


def test_ceiling_amount_agrees_with_ceiling_m():
    with_known_layer_below = "EDDF 010050Z 22005KT 9999 BKN004 //////CB 05/02 Q1020"
    assert ceiling_amount(with_known_layer_below) == "BKN"
    assert ceiling_m(with_known_layer_below) == pytest.approx(4 * 100 * 0.3048)


def test_a_ceiling_layer_after_an_unknown_layer_still_gives_the_ceiling():
    metar = "EDDF 010050Z 22005KT 9999 //////CB BKN004 05/02 Q1020"
    assert ceiling_m(metar) == pytest.approx(4 * 100 * 0.3048)
    assert ceiling_amount(metar) == "BKN"


@pytest.mark.parametrize(
    "layers",
    [
        "///003",  # cloud of unknown amount at 300 ft and nothing else
        "FEW030 ///003",  # it lies below the known layers, which hold no ceiling
        "///003 BKN008",  # it lies below the known ceiling, so it may be the ceiling itself
        "///003CB OVC020",
    ],
)
def test_a_layer_of_unknown_amount_below_the_known_ceiling_makes_the_ceiling_unknown(layers):
    # Automatic stations write ///hhh when they measure a cloud base but not its amount
    metar = f"EHAM 010050Z AUTO 22004KT 9999 {layers} 08/07 Q1019"
    assert math.isnan(ceiling_m(metar))
    assert ceiling_amount(metar) == ""


FT = 100 * 0.3048  # metres per hundred feet


@pytest.mark.parametrize(
    ("layers", "low", "high"),
    [
        ("BKN004", 4 * FT, 4 * FT),  # known ceiling
        ("FEW040", math.inf, math.inf),  # cloud but no ceiling
        ("///040", 40 * FT, math.inf),  # the unknown layer may be the ceiling, or there is none
        ("FEW010 ///040", 40 * FT, math.inf),
        ("///003 BKN008", 3 * FT, 8 * FT),  # the ceiling is the unknown layer or the BKN above it
        ("BKN002 ///010", 2 * FT, 2 * FT),  # an unknown layer above the ceiling does not matter
        ("BKN///", math.nan, math.nan),  # nothing bounds a ceiling of unknown base
        ("//////", math.nan, math.nan),
    ],
)
def test_ceiling_range_bounds_the_ceiling(layers, low, high):
    metar = f"EHAM 010050Z AUTO 22004KT 9999 {layers} 08/07 Q1019"
    assert ceiling_range_m(metar) == (pytest.approx(low, nan_ok=True), pytest.approx(high, nan_ok=True))


def test_ceiling_range_without_cloud_information_is_unknown():
    low, high = ceiling_range_m("EDDF 010050Z 22005KT 9999 05/02 Q1020")
    assert math.isnan(low)
    assert math.isnan(high)


def test_a_layer_of_unknown_amount_above_the_ceiling_does_not_hide_it():
    metar = "EHAM 010050Z AUTO 22004KT 9999 BKN002 ///010 08/07 Q1019"
    assert ceiling_m(metar) == pytest.approx(2 * 100 * 0.3048)
    assert ceiling_amount(metar) == "BKN"


def test_shallow_fog():
    assert has_shallow_fog("EBBR 202050Z 4000 MIFG SKC 01/01 Q1030")
    assert has_shallow_fog("EBBR 202050Z 3000 BCFG FEW003 01/01 Q1030")
    assert has_shallow_fog("EBBR 202050Z 3000 -BCFG FEW003 01/01 Q1030")
    assert has_shallow_fog("EBBR 202050Z 3000 VCBCFG FEW003 01/01 Q1030")
    assert not has_shallow_fog("EBBR 202050Z 3000 VCFG FEW003 01/01 Q1030")
    assert not has_shallow_fog("EBBR 202050Z 0200 FG VV001 01/01 Q1030")
    assert not has_shallow_fog("EBBR 202050Z 9999 FEW040 01/01 Q1030 RMK MIFG")
