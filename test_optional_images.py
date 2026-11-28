import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from app import respond_to_turn
from conversation import Requirements
from image_search import catalogue_images, search_image
from retrieval import CATALOGUE


def requires_catalogue_images(*paths):
    """Skip fixture-dependent tests when the optional private image pack is absent."""
    if not paths:
        paths = tuple(product["image_path"] for product in json.loads(CATALOGUE.read_bytes()))
    root = CATALOGUE.parent.parent
    missing = sum(not (root / path).is_file() for path in paths)
    return unittest.skipIf(missing > 0, f"Optional catalogue image fixtures missing ({missing})")


class OptionalImageTests(unittest.TestCase):
    def test_text_cards_and_selection_without_product_photos(self):
        state = Requirements(details={"category": "handheld shower head", "shape": "round"})
        messages = [{"role": "user", "content": "Show me matching products from the catalogue."}]
        with patch("app.verified_image", return_value=None):
            reply, cards = respond_to_turn(None, messages, state)
            self.assertTrue(cards)
            self.assertIn("potential matches", reply)
            messages.extend([
                {"role": "assistant", "content": reply, "requested_cards": cards},
                {"role": "user", "content": "The first one."},
            ])
            reply, _ = respond_to_turn(None, messages, state)
        self.assertEqual(state.selected_product_id, cards[0]["product_id"])
        self.assertIn("Fit still needs to be verified", reply)

    def test_optional_photo_appears_when_supplied_and_absence_does_not_load_clip(self):
        photo = Image.new("RGB", (32, 32), "white")
        photo.paste("black", (0, 0, 16, 32))
        data = io.BytesIO()
        photo.save(data, format="JPEG")
        embedder = Mock()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            catalogue = root / "data" / "products.json"
            image_path = root / "data" / "images" / "202.jpg"
            image_path.parent.mkdir(parents=True)
            catalogue.write_text(json.dumps([
                {"product_id": "202", "image_path": "data/images/202.jpg"}
            ]), encoding="utf-8")
            self.assertEqual(search_image(data.getvalue(), {}, catalogue=catalogue, embedder=embedder), [])
            embedder.assert_not_called()
            image_path.write_bytes(data.getvalue())
            self.assertEqual([product["product_id"] for product, _, _ in catalogue_images(catalogue)], ["202"])
