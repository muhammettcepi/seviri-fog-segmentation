"""Decode prevailing visibility, cloud ceiling, AUTO and shallow fog from raw METAR messages."""

from __future__ import annotations

import math
import re

FEET_TO_METRES = 0.3048
UNLIMITED_VISIBILITY_M = 10000.0

TIME_GROUP = re.compile(r"\d{6}Z")
TREND_OR_REMARK_TOKENS = {"TEMPO", "BECMG", "NOSIG", "RMK"}
NO_CLOUD_TOKENS = {"NSC", "NCD", "SKC", "CLR", "CAVOK"}

VISIBILITY_GROUP = re.compile(r"\d{4}(NDV)?")
CLOUD_LAYER = re.compile(r"(?P<amount>FEW|SCT|BKN|OVC)(?P<height>\d{3}|///)(CB|TCU|///)?")
VERTICAL_VISIBILITY = re.compile(r"(?P<amount>VV)(?P<height>\d{3}|///)")
UNKNOWN_LAYER = re.compile(r"/{6}(CB|TCU|///)?")
# Automatic stations write ///hhh for a cloud base they measured without knowing its amount
UNKNOWN_AMOUNT_LAYER = re.compile(r"///(?P<height>\d{3})(CB|TCU|///)?")
CEILING_AMOUNTS = {"BKN", "OVC", "VV"}
SHALLOW_FOG = re.compile(r"(\+|-|VC)?(MIFG|BCFG)")


def main_body(metar: str) -> list[str]:
    """Tokens between the time group and the first trend or remark token; empty without a time group."""
    tokens = metar.split()
    time_group_index = next((i for i, token in enumerate(tokens) if TIME_GROUP.fullmatch(token)), None)
    if time_group_index is None:
        return []

    body = []
    for token in tokens[time_group_index + 1 :]:
        if token in TREND_OR_REMARK_TOKENS:
            break
        body.append(token)
    return body


def prevailing_visibility_m(metar: str) -> float:
    """Visibility in m from the first visibility group of the main body; NaN when it is missing or `////`."""
    for token in main_body(metar):
        if token == "CAVOK":
            return UNLIMITED_VISIBILITY_M
        if token == "////":
            return math.nan
        if VISIBILITY_GROUP.fullmatch(token):
            visibility = float(token[:4])
            return UNLIMITED_VISIBILITY_M if visibility == 9999 else visibility
    return math.nan


def ceiling_m(metar: str) -> float:
    """Base in m of the first (lowest) BKN, OVC or VV layer of the main body.

    A layer of unknown amount and height (`//////`) does not hide such a layer, wherever it stands; a layer
    of unknown amount with a known base (`///003`) below it does, since it may be the ceiling itself.
    Infinite when the body reports cloud but no such layer. NaN when the base is `///`, when a layer of
    unknown amount may be the ceiling, or when the body has no cloud information; `ceiling_range_m` then
    still bounds it where it can.
    """
    low, high = ceiling_range_m(metar)
    return low if low == high else math.nan


def ceiling_range_m(metar: str) -> tuple[float, float]:
    """Lowest and highest base in m the ceiling can have; both equal `ceiling_m` when it is known.

    A layer of unknown amount with a known base (`///003`) below the ceiling, or with no ceiling at all,
    may be the ceiling itself: the ceiling then lies between that base and the known ceiling (infinite
    without one). Both are NaN when nothing bounds the ceiling: a `///` base of the ceiling layer, a
    `//////` layer and no ceiling layer, or no cloud information.
    """
    body = main_body(metar)
    layer = _ceiling_layer(metar)
    unknown_bases = [
        _base_m(match["height"]) for token in body if (match := UNKNOWN_AMOUNT_LAYER.fullmatch(token))
    ]
    if layer is not None:
        high = _base_m(layer["height"])
        if math.isnan(high):
            return math.nan, math.nan
    elif any(UNKNOWN_LAYER.fullmatch(token) for token in body):
        return math.nan, math.nan
    else:
        has_cloud_information = bool(unknown_bases) or any(
            token in NO_CLOUD_TOKENS or _layer(token) for token in body
        )
        high = math.inf if has_cloud_information else math.nan
    return min([high, *unknown_bases]), high


def ceiling_amount(metar: str) -> str:
    """Amount (`BKN`, `OVC` or `VV`) of the layer `ceiling_m` takes its base from; empty when there is none.

    Also empty when the base of that layer is unknown (`BKN///`, `VV///`), since `ceiling_m` is then unknown too,
    and when a layer of unknown amount below it may be the ceiling instead.
    """
    layer = _ceiling_layer(metar)
    if layer is None or layer["height"] == "///" or _unknown_amount_below(metar, layer):
        return ""
    return layer["amount"]


def is_auto(metar: str) -> bool:
    """Whether the main body marks the report as fully automated."""
    return "AUTO" in main_body(metar)


def has_shallow_fog(metar: str) -> bool:
    """Whether the main body reports shallow (`MIFG`) or patchy (`BCFG`) fog."""
    return any(SHALLOW_FOG.fullmatch(token) for token in main_body(metar))


def _layer(token: str) -> re.Match | None:
    return CLOUD_LAYER.fullmatch(token) or VERTICAL_VISIBILITY.fullmatch(token)


def _ceiling_layer(metar: str) -> re.Match | None:
    for token in main_body(metar):
        layer = _layer(token)
        if layer is not None and layer["amount"] in CEILING_AMOUNTS:
            return layer
    return None


def _unknown_amount_below(metar: str, layer: re.Match | None) -> bool:
    """Whether a layer of unknown amount but known base lies below `layer`, or anywhere if there is none."""
    heights = [
        int(match["height"]) for token in main_body(metar) if (match := UNKNOWN_AMOUNT_LAYER.fullmatch(token))
    ]
    if not heights:
        return False
    if layer is None or layer["height"] == "///":
        return True
    return min(heights) < int(layer["height"])


def _base_m(height_hundreds_of_feet: str) -> float:
    if height_hundreds_of_feet == "///":
        return math.nan
    return int(height_hundreds_of_feet) * 100 * FEET_TO_METRES
