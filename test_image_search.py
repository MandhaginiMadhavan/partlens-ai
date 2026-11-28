import io
import json
import tempfile
import unittest
from test_optional_images import requires_catalogue_images
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from app import image_match_reply
from conversation import Requirements
from image_search import PHOTO_LABELS, ImageClarification, InvalidImage, classify_category, decode_image, search_image
from retrieval import CATALOGUE


def png(colour):
    with io.BytesIO() as output:
        image = Image.new("RGB", (20, 20), colour)
        image.paste("white", (0, 0, 8, 8))
        image.save(output, format="PNG")
        return output.getvalue()


class ImageSearchTests(unittest.TestCase):
    @requires_catalogue_images()
    def test_expanded_catalogue_categories_and_images(self):
        groups = {
            "fixed shower head": range(101, 108),
            "handheld shower head": range(201, 206),
            "basin mixer tap": range(301, 308),
            "bath tap": (401, 402, 405),
            "shower hose": range(501, 507),
            "basin waste": range(601, 607),
        }
        products = json.loads(CATALOGUE.read_bytes())
        records = {product["product_id"]: product for product in products}
        self.assertEqual(len(records), len(products))
        self.assertEqual(len(records), 44)
        for category, ids in groups.items():
            self.assertIn(category, PHOTO_LABELS)
            for product_id in ids:
                product = records[str(product_id)]
                self.assertEqual(product["category"], category)
                self.assertEqual(product["image_path"], f"data/images/{product_id}.jpg")
                image = CATALOGUE.parent.parent / product["image_path"]
                self.assertEqual(decode_image(image.read_bytes()).mode, "RGB")
                for field in ("manufacturer", "sku", "product_url", "compatibility"):
                    self.assertIsNone(product[field])

    def test_rejects_invalid_or_disallowed_images(self):
        with self.assertRaises(InvalidImage):
            decode_image(b"not an image")
        output = io.BytesIO()
        Image.new("RGB", (20, 20)).save(output, format="GIF")
        with self.assertRaises(InvalidImage):
            decode_image(output.getvalue())
        self.assertEqual(decode_image(png("red")).mode, "RGB")

    def test_ranking_cache_and_known_requirements(self):
        products = json.loads(CATALOGUE.read_bytes())
        selected = [p for p in products if p["product_id"] in {"BP001", "BP002", "SH001", "TH001"}]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            directory = root / "data" / "images"
            directory.mkdir(parents=True)
            catalogue = directory.parent / "products.json"
            for product in selected:
                (root / product["image_path"]).write_bytes(png("red"))
            catalogue.write_text(json.dumps(selected), encoding="utf-8")
            cache = root / "cache" / "vectors.json"
            embed = Mock(side_effect=[[[1, 0]], [[1, 0], [0.99, 0.14], [0.8, 0.6], [0, 1]],
                                      [[1, 0]], [[0, -1]]])
            classify = Mock(return_value="basin waste")
            query = png("green")
            first = search_image(query, {}, catalogue=catalogue, cache=cache, embedder=embed, classifier=classify)
            self.assertEqual([row["product_id"] for row in first], ["BP001", "BP002"])
            square = search_image(query, {"category": "basin waste", "shape": "square", "dimensions": "40 mm"},
                                  catalogue=catalogue, cache=cache, embedder=embed, classifier=classify)
            self.assertEqual([row["product_id"] for row in square], ["BP002", "BP001"])
            self.assertIn("does not verify: dimensions", square[0]["match_notes"])
            self.assertIn("square requested, round listed", square[1]["match_notes"])
            self.assertEqual(search_image(query, {}, catalogue=catalogue, cache=cache,
                                          embedder=embed, classifier=classify), [])
            self.assertEqual([len(call.args[0]) for call in embed.call_args_list], [1, 4, 1, 1])
            self.assertEqual(set(json.loads(cache.read_bytes())), {"signature", "vectors"})
            (root / selected[0]["image_path"]).write_bytes(png("blue"))
            changed = Mock(side_effect=[[[1, 0]], [[1, 0]] * 4])
            search_image(query, {}, catalogue=catalogue, cache=cache, embedder=changed, classifier=classify)
            self.assertEqual(len(changed.call_args_list[1].args[0]), 4)

    def test_chat_handles_invalid_weak_and_unavailable_matches(self):
        self.assertEqual(image_match_reply(b"not an image", Requirements())[1], [])
        output = io.BytesIO()
        Image.new("RGB", (20, 20), "orange").save(output, format="PNG")
        embed = Mock()
        self.assertEqual(search_image(output.getvalue(), {}, embedder=embed), [])
        embed.assert_not_called()
        with patch("app.search_image", return_value=[]):
            reply, cards = image_match_reply(png("red"), Requirements())
        self.assertIn("strong visual match", reply)
        self.assertEqual(cards, [])
        with patch("app.search_image", side_effect=ImportError):
            reply, cards = image_match_reply(png("red"), Requirements())
        self.assertIn("unavailable", reply)
        self.assertEqual(cards, [])
        with patch("app.search_image", side_effect=ImageClarification("What kind of part is this?")):
            reply, cards = image_match_reply(png("red"), Requirements())
        self.assertEqual(reply, "What kind of part is this?")
        self.assertEqual(cards, [])

    @patch("image_search.category_vectors")
    def test_category_margin_and_background_abstain(self, vectors):
        vectors.return_value = [("fixed shower head", [0.23]), ("basin mixer tap", [0.225])]
        self.assertIsNone(classify_category([1]))
        vectors.return_value = [("other", [0.31]), ("basin mixer tap", [0.24])]
        self.assertIsNone(classify_category([1]))
        vectors.return_value = [("fixed shower head", [0.18]), ("basin mixer tap", [0.10])]
        self.assertIsNone(classify_category([1]))
        vectors.return_value = [("fixed shower head", [0.28]), ("basin mixer tap", [0.22])]
        self.assertEqual(classify_category([1]), "fixed shower head")

    @patch("image_search.catalogue_vectors")
    @patch("image_search.catalogue_images")
    def test_rainfall_category_never_falls_back_to_tap_at_point_79(self, entries, vectors):
        products = json.loads(CATALOGUE.read_bytes())
        tap = next(p for p in products if p["product_id"] == "TH002")
        handheld = next(p for p in products if p["product_id"] == "SH001")
        entries.return_value = [(tap, "tap", None), (handheld, "shower", None)]
        vectors.return_value = [[0.79, 0.613], [0.76, 0.65]]
        embedder = Mock(return_value=[[1, 0]])
        with self.assertRaisesRegex(ImageClarification, "isn’t listed"):
            search_image(png("red"), {}, embedder=embedder, classifier=lambda _: "fixed shower head")
        vectors.return_value = [[0.79, 0.613], [0.92, 0.392]]
        matches = search_image(png("red"), {}, embedder=embedder, classifier=lambda _: "handheld shower head")
        self.assertEqual([p["product_id"] for p in matches], ["SH001"])
        with self.assertRaisesRegex(ImageClarification, "Which part"):
            search_image(png("red"), {"category": "shower head", "type": "fixed"},
                         embedder=embedder, classifier=lambda _: "handheld shower head")
        vectors.return_value = [[0.79, 0.613], [0.76, 0.65]]
        with self.assertRaisesRegex(ImageClarification, "What type"):
            search_image(png("red"), {}, embedder=embedder, classifier=lambda _: None)

    @patch("image_search.catalogue_vectors")
    @patch("image_search.catalogue_images")
    def test_visual_evidence_leads_and_ambiguous_taps_prompt(self, entries, vectors):
        products = {p["product_id"]: p for p in json.loads(CATALOGUE.read_bytes())}
        entries.return_value = [(products["TH002"], "basin", None), (products["405"], "bath", None)]
        embedder = Mock(return_value=[[1, 0]])
        vectors.return_value = [[0.98, 0.199], [0.84, 0.543]]
        for hint in (None, "bath tap"):
            results = search_image(png("red"), {}, embedder=embedder, classifier=lambda _: hint)
            self.assertEqual([p["product_id"] for p in results], ["TH002"])

        vectors.return_value = [[0.91, 0.415], [0.89, 0.456]]
        with self.assertRaisesRegex(ImageClarification, "washbasin or to a bathtub"):
            search_image(png("red"), {}, embedder=embedder, classifier=lambda _: None)
        results = search_image(png("red"), {"category": "bath tap"},
                               embedder=embedder, classifier=lambda _: None)
        self.assertEqual([p["product_id"] for p in results], ["405"])

        vectors.reset_mock()
        self.assertEqual(search_image(png("red"), {}, embedder=embedder, classifier=lambda _: "other"), [])
        vectors.assert_not_called()
