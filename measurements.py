"""Parse customer measurements and compare like-for-like verified specifications."""

import re
from fractions import Fraction


ALIASES = {
    "thread_diameter": r"thread (?:outside |outer )?diameter|across (?:the )?(?:male )?thread(?:s| crests)?",
    "thread_pitch": r"thread pitch|pitch",
    "connection_diameter": r"(?:connection|connector)(?: diameter)?",
    "mounting_centres": r"(?:mounting |hole )?cent(?:res|ers)|hole spacing",
    "diameter": r"diameter|across",
    "length": r"(?:hose )?length|long|(?:shower )?hose",
    "width": r"width|wide",
}
FIELDS = (*ALIASES, "thread_size")
NUMBER = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:[.,]\d+)?)"
UNIT = r'(?:millimet(?:re|er)s?|centimet(?:re|er)s?|met(?:re|er)s?|inches|inch|mm|cm|m|in\.?|["″])'
MEASURE = rf"(?P<number>{NUMBER})\s*(?P<unit>{UNIT})(?![a-z])"
LABEL = "|".join(f"(?P<{key}>{value})" for key, value in ALIASES.items())
NAMED = re.compile(rf"(?<!\w)(?:{LABEL})\b\s*(?:is\s+|of\s+|[:=]\s*)?{MEASURE}"
                   rf"|(?<![\w./-]){MEASURE.replace('number>', 'after_number>').replace('unit>', 'after_unit>')}"
                   rf"\s*(?:in\s+)?(?P<after_label>{'|'.join(ALIASES.values())})\b", re.I)
THREAD = re.compile(r"\b(?P<g>G)\s*(?P<g_size>\d+/\d+)\b"
                    r"|\b(?P<size>\d+/\d+)\s*(?:inch(?:es)?|[\"″])?\s*(?P<standard>BSPP|BSPT|BSP|NPT)\b", re.I)


def to_mm(value, unit):
    whole = sum((Fraction(part.replace(",", ".")) for part in str(value).split()), Fraction())
    unit = unit.casefold().rstrip(".")
    factor = (1 if unit == "mm" or unit.startswith("milli") else
              10 if unit == "cm" or unit.startswith("centi") else
              1000 if unit == "m" or re.fullmatch(r"met(?:re|er)s?", unit) else
              Fraction("25.4") if unit in {"in", "inch", "inches", '"', "″"} else None)
    if factor is None or whole <= 0:
        raise ValueError("A positive measurement and a recognised length unit are required.")
    return float(whole * factor)


def extract_measurements(text, expected=None):
    values = {}
    for hit in NAMED.finditer(text):
        context = text[max(0, hit.start()-16):hit.start()] + " " + text[hit.end():hit.end()+12]
        if re.search(r"(?:\b(?:about|approx(?:imately)?|roughly|around)\b|[~≈])", context, re.I):
            continue
        key = next((key for key in ALIASES if hit[key]), None)
        if not key:
            key = next(field for field, alias in ALIASES.items() if re.fullmatch(alias, hit["after_label"], re.I))
        try:
            values[key] = to_mm(hit["number"] or hit["after_number"], hit["unit"] or hit["after_unit"])
        except (ValueError, ZeroDivisionError):
            continue
    if expected in ALIASES and not values:
        hit = re.fullmatch(rf"\s*{MEASURE}[.! ]*", text, re.I)
        if hit:
            try:
                values[expected] = to_mm(hit["number"], hit["unit"])
            except (ValueError, ZeroDivisionError):
                pass
    if hit := THREAD.search(text):
        size = hit["g_size"] or hit["size"]
        standard = "G" if hit["g"] or hit["standard"].upper() == "BSPP" else hit["standard"].upper()
        values["thread_size"] = f"{standard} {size}"
    return values


def compare_measurements(requested, product):
    """Return statuses. Only a sourced, explicitly verified value can exclude a product."""
    results = {}
    for key, value in requested.items():
        spec = (product.get("measurements") or {}).get(key)
        if not isinstance(spec, dict) or spec.get("verified") is not True or not spec.get("source"):
            results[key] = "unavailable"
            continue
        actual = spec.get("value")
        if isinstance(value, (int, float)):
            try:
                actual = to_mm(actual, spec["unit"])
                tolerance = float(spec.get("tolerance_mm", 0))
                results[key] = "matching" if abs(actual - value) <= tolerance + 1e-9 else "conflicting"
            except (ValueError, TypeError, KeyError, ZeroDivisionError):
                results[key] = "unavailable"
        elif key == "thread_size" and isinstance(actual, str):
            parsed = extract_measurements(actual).get("thread_size")
            # BSP alone does not establish a parallel or tapered standard.
            results[key] = ("unavailable" if not parsed or any(
                item.startswith("BSP ") for item in (value, parsed)
            ) else
                            "matching" if value == parsed else "conflicting")
        else:
            results[key] = "unavailable"
    return results


def measurement_notes(requested, product):
    statuses = compare_measurements(requested, product)
    return [f"{key.replace('_', ' ').title()} ({value:g} mm): {statuses[key]} in catalogue."
            if isinstance(value, (int, float)) else
            f"{key.replace('_', ' ').title()} ({value}): {statuses[key]} in catalogue."
            for key, value in requested.items()]
