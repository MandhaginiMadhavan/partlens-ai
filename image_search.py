"""Local, image-only CLIP retrieval. Uploaded bytes never enter the cache."""

import hashlib
import io
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps, ImageStat

from catalogue_check import FIELDS, attribute_status
from measurements import compare_measurements, measurement_notes
from retrieval import CATALOGUE, search_terms, unit_vector
from runtime import storage_dir


MODEL = "openai/clip-vit-base-patch32"
CACHE_DIR = (Path(os.environ["PARTLENS_CACHE_DIR"]).expanduser().resolve()
             if os.getenv("PARTLENS_CACHE_DIR") else
             storage_dir() / "clip" if os.getenv("RAILWAY_VOLUME_MOUNT_PATH") else
             CATALOGUE.parent.parent / ".clip-cache")
CACHE = CACHE_DIR / "catalogue-vectors.json"
MIN_SIMILARITY = 0.75
MIN_CATEGORY_SCORE = 0.19
MIN_CATEGORY_MARGIN = 0.009
MIN_UNSUPPORTED_SIMILARITY = 0.86
NEAR_IDENTICAL_SIMILARITY = 0.95
CATEGORY_BONUS = 0.015
TAP_CATEGORY_MARGIN = 0.04
TAP_CATEGORIES = {"basin mixer tap", "bath tap"}
MAX_BYTES = 8_000_000
MAX_PIXELS = 16_000_000
PHOTO_LABELS = {
    "handheld shower head": ("a handheld shower head with a long handle",
                             "a bathroom shower handset that attaches to a flexible hose"),
    "fixed shower head": ("a wide rainfall shower head mounted overhead",
                          "a fixed ceiling or wall mounted shower head without a handle"),
    "shower hose": ("a coiled flexible shower hose with threaded ends", "a flexible metal shower hose"),
    "basin waste": ("a bathroom sink drain waste with a stopper", "a basin plug and drain fitting"),
    "control handle": ("a detached shower control lever", "a replacement shower diverter handle"),
    "tap handle": ("a detached replacement lever handle for a bathroom faucet",
                   "a single loose tap handle without the faucet body"),
    "basin mixer tap": ("a complete bathroom sink faucet with a spout and lever",
                        "a basin mixer tap with a body and water outlet",
                        "a one-hole single lever washbasin faucet next to a small bathroom sink"),
    "bath tap": ("a tub-mounted bathtub filler with two separate handles and a central spout",
                 "a wide bath mixer fixture installed on a bathtub rim, with a bath shower hose"),
    "toilet flush valve": ("a toilet cistern flush valve assembly", "a toilet tank flush mechanism"),
    "other": ("an unrelated household object", "a room scene without a clear bathroom spare part"),
}


class InvalidImage(ValueError):
    pass


class ImageClarification(ValueError):
    """The photo cannot safely be matched to a catalogue category."""


def decode_image(data):
    if not data or len(data) > MAX_BYTES:
        raise InvalidImage("Choose a JPG, JPEG or PNG image under 8 MB.")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"} or source.width * source.height > MAX_PIXELS:
                raise InvalidImage("Choose a JPG, JPEG or PNG image under 16 megapixels.")
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1024, 1024))
            return image
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise InvalidImage("That image couldn’t be opened. Try another JPG, JPEG or PNG.") from error


def clip_source():
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = {"cache_dir": str(CACHE_DIR / "hub")}
    try:
        snapshot = Path(snapshot_download(MODEL, local_files_only=True, **options))
        configs = ("config.json", "preprocessor_config.json", "vocab.json", "merges.txt")
        if all((snapshot / filename).is_file() for filename in configs) and any(
            (snapshot / filename).is_file() for filename in ("model.safetensors", "pytorch_model.bin")
        ):
            return str(snapshot)
    except LocalEntryNotFoundError:
        pass
    return MODEL


@lru_cache(maxsize=1)
def load_clip():
    import torch
    from transformers import CLIPImageProcessor, CLIPModel

    threads = max(1, min(8, int(os.getenv("PARTLENS_CLIP_THREADS", "2"))))
    torch.set_num_threads(threads)
    source = clip_source()
    return (CLIPModel.from_pretrained(source, cache_dir=str(CACHE_DIR / "hub")).to("cpu").eval(),
            CLIPImageProcessor.from_pretrained(source, cache_dir=str(CACHE_DIR / "hub")))


def embed_images(images):
    import torch

    model, processor = load_clip()
    vectors = []
    with torch.inference_mode():
        for offset in range(0, len(images), 8):
            pixels = processor(images=images[offset:offset+8], return_tensors="pt")["pixel_values"]
            features = model.get_image_features(pixel_values=pixels)
            vectors.extend(unit_vector(vector) for vector in features.tolist())
    return vectors


@lru_cache(maxsize=1)
def category_vectors():
    import torch
    from transformers import CLIPTokenizerFast

    model, _ = load_clip()
    tokenizer = CLIPTokenizerFast.from_pretrained(clip_source(), cache_dir=str(CACHE_DIR / "hub"))
    labels = [(category, f"A photo of {label}.")
              for category, examples in PHOTO_LABELS.items() for label in examples]
    inputs = tokenizer([label for _, label in labels], padding=True, return_tensors="pt")
    with torch.inference_mode():
        features = model.get_text_features(**inputs).tolist()
    return [(category, unit_vector(vector)) for (category, _), vector in zip(labels, features, strict=True)]


def classify_category(query, *, include_other=False):
    """Abstain on weak or close image-to-text scores. These are similarity heuristics."""
    scores = {}
    for category, vector in category_vectors():
        score = math.fsum(a * b for a, b in zip(query, vector, strict=True))
        scores[category] = max(score, scores.get(category, -1.0))
    (category, best), (_, second) = sorted(scores.items(), key=lambda item: -item[1])[:2]
    if category == "other":
        return "other" if include_other else None
    if best < MIN_CATEGORY_SCORE or best - second < MIN_CATEGORY_MARGIN:
        return None
    return category


@lru_cache(maxsize=256)
def catalogue_digest(path, mtime_ns, size):
    data = path.read_bytes()
    decode_image(data)
    return hashlib.sha256(data).hexdigest()


def catalogue_images(catalogue):
    products = json.loads(catalogue.read_bytes())
    root = catalogue.parent.parent
    image_dir = (catalogue.parent / "images").resolve()
    entries = []
    for product in products:
        relative = Path(product["image_path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(image_dir) or not path.is_file():
            continue
        try:
            stat = path.stat()
            digest = catalogue_digest(path, stat.st_mtime_ns, stat.st_size)
        except (InvalidImage, OSError):
            continue
        entries.append((product, digest, path))
    return entries


def catalogue_vectors(entries, cache, embedder):
    keys = [f"{product['product_id']}:{digest}" for product, digest, _ in entries]
    signature = hashlib.sha256(json.dumps([MODEL, 1, keys]).encode()).hexdigest()
    try:
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["signature"] == signature and len(saved["vectors"]) == len(entries):
            vectors = [unit_vector(row) for row in saved["vectors"]]
            if len({len(row) for row in vectors}) == 1:
                return vectors
    except (OSError, ValueError, KeyError, TypeError):
        pass
    vectors = [unit_vector(row) for row in embedder([
        decode_image(image.read_bytes()) if isinstance(image, Path) else image for _, _, image in entries
    ])]
    temporary = None
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump({"signature": signature, "vectors": vectors}, file)
        os.replace(temporary, cache)
    except OSError:
        pass
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return vectors


def search_image(data, details, *, catalogue=CATALOGUE, cache=CACHE, embedder=embed_images,
                 classifier=None, measurements=None, excluded_ids=()):
    measurements = measurements or {}
    uploaded = decode_image(data)
    if max(ImageStat.Stat(uploaded).stddev) < 2:
        return []
    entries = catalogue_images(catalogue)
    if not entries:
        return []
    query = unit_vector(embedder([uploaded])[0])
    detected = classify_category(query, include_other=True) if classifier is None else classifier(query)
    if detected == "other":
        return []
    category = details.get("category", "").casefold()
    part_type = details.get("type", "").casefold()
    terms, expected = search_terms(category, [])
    if "handheld shower head" in expected or category == "fixed shower head":
        description = terms + part_type
        if any(word in description for word in ("fixed", "rainfall", "overhead", "ceiling")):
            expected = ["fixed shower head"]
        elif any(word in description for word in ("handheld", "hand held", "handset")):
            expected = ["handheld shower head"]
        else:
            expected = ["handheld shower head", "fixed shower head"]
    expected = set(expected or ([category] if category else []))
    vectors = catalogue_vectors(entries, cache, embedder)
    visual = sorted(
        ((min(1.0, math.fsum(a * b for a, b in zip(query, vector, strict=True))), product)
         for (product, _, _), vector in zip(entries, vectors, strict=True)),
        key=lambda item: (-item[0], item[1]["product_id"]),
    )
    best, best_product = visual[0]
    if best < MIN_SIMILARITY:
        return []
    best_category = best_product["category"]
    eligible = [(score, product) for score, product in visual
                if score >= MIN_SIMILARITY and (not expected or product["category"] in expected)]
    if not eligible or (expected and best_category not in expected
                        and best - eligible[0][0] >= TAP_CATEGORY_MARGIN):
        raise ImageClarification("The closest image matches don’t line up with the part described in chat. "
                                 "Which part are you looking to replace?")
    eligible = [(score, product) for score, product in eligible
                if "conflicting" not in compare_measurements(measurements, product).values()]
    if not eligible:
        raise ImageClarification("The visually similar parts have conflicting verified dimensions. "
                                 "Would you like help checking the measurement or asking a human adviser?")
    eligible = [(score, product) for score, product in eligible if product["product_id"] not in excluded_ids]
    if not eligible:
        return []

    # Score categories by their strongest image, with a small zero-shot bonus.
    scores = {}
    for score, product in eligible:
        label = product["category"]
        scores.setdefault(label, score)
    if (best_category in TAP_CATEGORIES and not expected.intersection(TAP_CATEGORIES)
            and best < NEAR_IDENTICAL_SIMILARITY):
        rival = "bath tap" if best_category == "basin mixer tap" else "basin mixer tap"
        if detected == rival or best - scores.get(rival, 0) < TAP_CATEGORY_MARGIN:
            raise ImageClarification("Is this tap fitted to a washbasin or to a bathtub?")

    # A model hint cannot replace good image evidence or an explicit customer requirement.
    winner = max(scores, key=lambda label: scores[label] + CATEGORY_BONUS * (label == detected))
    similarity = scores[winner]
    if similarity < MIN_UNSUPPORTED_SIMILARITY and winner != detected and winner not in expected:
        if detected and detected not in {product["category"] for product, _, _ in entries}:
            raise ImageClarification(
                f"The photo may show a {detected}, which isn’t listed in the catalogue. "
                "Could you share the brand or any markings you can see?"
            )
        raise ImageClarification("I couldn’t narrow this down to a reliable match. What type of part is it?")
    ranked = []
    for similarity, product in eligible:
        if product["category"] != winner:
            continue
        attributes = product.get("attributes", {})
        conflicts, unknown, confirmed = [], [], []
        for key in FIELDS:
            requested = details.get(key)
            if not requested or key == "dimensions" and measurements:
                continue
            actual = attributes.get(key)
            label = key.replace("_", " ")
            status = attribute_status(key, actual, requested)
            if status == "unavailable":
                unknown.append(label)
            elif status == "conflicting":
                conflicts.append(f"{label}: {requested} requested, {actual} listed")
            else:
                confirmed.append(f"{label}: {actual}")
        score = (similarity + 0.025 * len(confirmed) - 0.12 * len(conflicts)
                 + 0.04 * list(compare_measurements(measurements, product).values()).count("matching"))
        notes = []
        if conflicts:
            notes.append("Differences: " + ", ".join(conflicts) + ".")
        if unknown:
            notes.append("Catalogue does not verify: " + ", ".join(unknown) + ".")
        ranked.append((score, {**product, "visual_similarity": similarity,
                               "visual_rank_score": score,
                               "measurement_notes": measurement_notes(measurements, product),
                               "confirmed_attributes": confirmed, "match_notes": " ".join(notes)}))
    ranked.sort(key=lambda item: (-item[0], -item[1]["visual_similarity"], item[1]["product_id"]))
    return [product for _, product in ranked[:3]]
