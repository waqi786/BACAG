import unittest

from PIL import Image

from bacag.compositor import compose_creative


class CompositorTests(unittest.TestCase):
    def test_exact_copy_is_preserved_and_assets_are_composited(self):
        background = Image.new("RGB", (320, 240), "navy")
        product = Image.new("RGBA", (80, 100), (255, 0, 0, 255))
        logo = Image.new("RGBA", (40, 20), (0, 255, 0, 255))
        layout = {
            "product": {"x": 0.55, "y": 0.25, "width": 0.4, "height": 0.65},
            "logo": {"x": 0.03, "y": 0.03, "width": 0.2, "height": 0.12},
            "headline": {"x": 0.05, "y": 0.2, "width": 0.45, "height": 0.25},
            "call_to_action": {"x": 0.05, "y": 0.72, "width": 0.4, "height": 0.18},
        }
        copy = {"headline": "Fresh ideas, every day!", "call_to_action": "Shop now"}
        image, report = compose_creative(
            background, layout, copy, product_asset=product, logo_asset=logo,
            max_font_size=28, min_font_size=8
        )
        self.assertEqual(image.size, (320, 240))
        self.assertEqual(report["rendered_text"], copy)
        self.assertTrue(report["copy_exact_input_preserved"])
        self.assertFalse(any(report["text_overflow"].values()))
        self.assertTrue(report["assets"]["product_supplied"])
        self.assertTrue(report["assets"]["logo_supplied"])

    def test_missing_text_region_is_reported_not_silently_dropped(self):
        _, report = compose_creative(
            Image.new("RGB", (100, 100), "white"), {},
            {"headline": "Exact supplied headline"}
        )
        self.assertIsNone(report["rendered_text"]["headline"])
        self.assertTrue(report["text_overflow"]["headline"])
        self.assertIn("copy_field_without_layout_region:headline", report["warnings"])

    def test_invalid_layout_region_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "inside normalized canvas"):
            compose_creative(
                Image.new("RGB", (100, 100), "white"),
                {"headline": {"x": 0.8, "y": 0.1, "width": 0.4, "height": 0.2}},
                {"headline": "Hello"}
            )

    def test_long_text_reports_overflow_when_region_is_too_small(self):
        _, report = compose_creative(
            Image.new("RGB", (120, 80), "white"),
            {"headline": {"x": 0.1, "y": 0.1, "width": 0.15, "height": 0.08}},
            {"headline": "An exceptionally long unbreakableword"},
            max_font_size=18, min_font_size=12
        )
        self.assertTrue(report["text_overflow"]["headline"])
        self.assertFalse(report["copy_exact_input_preserved"])


if __name__ == "__main__":
    unittest.main()
