"""Conservative attribute checks against catalogue records, independent of inventory."""

import json
from dataclasses import dataclass, field

from retrieval import CATALOGUE, search_terms
from measurements import compare_measurements, measurement_notes


FIELDS = ("type", "shape", "profile", "colour", "finish", "spray_adjustment", "brand",
          "model", "connection", "dimensions", "features")
LABELS = {"colour": "colour", "spray_adjustment": "spray adjustment"}


def normalize(value):
    value = " ".join(value.casefold().replace("-", " ").split())
    return {"circular": "round", "silver coloured": "silver", "hand held": "handheld",
            "shiny": "reflective", "shiny silver": "silver"}.get(value, value)


@dataclass
class Coverage:
    kind: str
    message: str
    next_question: str
    products: list[dict] = field(default_factory=list)


def attribute_status(field, actual, requested):
    if not actual:
        return "unavailable"
    actual, requested = normalize(actual), normalize(requested)
    if actual == requested:
        return "matching"
    descriptive = {"reflective", "matte", "brushed", "polished"}
    if field == "finish" and (actual in descriptive) != (requested in descriptive):
        return "unavailable"
    return "conflicting"


def check_catalogue(details, path=CATALOGUE, *, measurements=None, excluded_ids=(), partial_limit=1):
    measurements = measurements or {}
    category = details.get("category", "")
    if not category:
        return Coverage("no match", "I don’t have enough detail to confirm a catalogue match.",
                        "Would you like help preparing the details for a human adviser?")
    _, categories = search_terms(category, [])
    if set(categories) == {"handheld shower head", "fixed shower head"}:
        part_type = normalize(details.get("type", ""))
        if part_type in {"fixed", "handheld"}:
            categories = [f"{part_type} shower head"]
    products = [p for p in json.loads(path.read_bytes())
                if p["category"] in categories or p["category"].casefold() == category.casefold()]
    if not products:
        return Coverage("no match", f"The current catalogue doesn’t list {category}.",
                        "Would you like help preparing the details for a human adviser?")
    products = [p for p in products if p["product_id"] not in excluded_ids]
    if not products:
        return Coverage("no match", "I don’t have another catalogue option for this part.",
                        "Would you like a specialist to look at your requirements?")
    original_count = len(products)
    products = [p for p in products if "conflicting" not in compare_measurements(measurements, p).values()]
    if not products:
        return Coverage("no match", "The verified catalogue dimensions conflict with your measurements.",
                        "Would you like help preparing the measurements for a human adviser?")

    requested = {field: details[field] for field in FIELDS
                 if details.get(field) and (field != "dimensions" or not measurements)}
    comparisons = []
    for product in products:
        attributes = product.get("attributes", {})
        confirmed, different, unknown = [], [], []
        for field, value in requested.items():
            actual = attributes.get(field)
            status = attribute_status(field, actual, value)
            if status == "unavailable":
                unknown.append(field)
            elif status == "matching":
                confirmed.append(field)
            else:
                different.append(field)
        comparisons.append((product, confirmed, different, unknown))

    exact = [{**p, "confirmed_attributes": [f"{key}: {p['attributes'][key]}" for key in confirmed],
              "measurement_notes": measurement_notes(measurements, p)}
             for p, confirmed, different, unknown in comparisons if (requested or measurements)
             and not different and not unknown
             and "unavailable" not in compare_measurements(measurements, p).values()]
    if exact:
        name = exact[0]["product_name"]
        excluded = (" I ruled out other options with conflicting verified dimensions."
                    if len(products) < original_count else "")
        return Coverage("exact match", f"Exact match on the recorded requirements: {name}.{excluded}",
                        "Would you like to check what details you’ll need to verify fit?",
                        exact[:3])

    # Prefer candidates without a known conflict, then those confirming more requested details.
    ordered = sorted(comparisons, key=lambda row: (
        len(row[2]), -list(compare_measurements(measurements, row[0]).values()).count("matching"), -len(row[1])
    ))
    def partial_card(row):
        product, confirmed, different, unknown = row
        notes = []
        if different:
            differences = [f"{requested[field]} requested, {product['attributes'][field]} listed "
                           f"({LABELS.get(field, field)})" for field in different]
            notes.append("Differences: " + ", ".join(differences) + ".")
        if unknown:
            notes.append("The catalogue doesn’t confirm " + ", ".join(LABELS.get(field, field) for field in unknown) + ".")
        if not requested and not measurements:
            notes.append("Only the part category is known so far.")
        if "unavailable" in compare_measurements(measurements, product).values():
            notes.append("Some requested measurements aren’t verified in this catalogue.")
        return {**product, "match_notes": " ".join(notes),
                "measurement_notes": measurement_notes(measurements, product),
                "confirmed_attributes": [f"{key}: {product['attributes'][key]}" for key in confirmed]}

    product, confirmed, different, unknown = ordered[0]
    differences = []
    for field in different:
        value = product["attributes"][field]
        differences.append(f"{requested[field]} requested, {value} listed ({LABELS.get(field, field)})")
    notes = []
    if differences:
        notes.append("The current catalogue doesn’t show a full match. Differences: "
                     + ", ".join(differences) + ".")
    if unknown:
        notes.append("The catalogue doesn’t confirm " + ", ".join(LABELS.get(field, field) for field in unknown) + ".")
    if not requested and not measurements:
        notes.append("Only the part category is known so far.")
    if "unavailable" in compare_measurements(measurements, product).values():
        notes.append("Some requested measurements aren’t verified in this catalogue.")
    if len(products) < original_count:
        notes.append("Other options were ruled out because their verified dimensions conflict.")
    return Coverage("partial match",
                    f"The closest catalogue option is a partial match: {product['product_name']}. " + " ".join(notes),
                    "Would you consider that alternative, or would you prefer help from a human adviser?",
                    [partial_card(row) for row in ordered if len(row[2]) == len(different)][:partial_limit])
