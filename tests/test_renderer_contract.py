import unittest

import torch
from PIL import Image

from bacag.renderer_contract import rasterize_layout_boxes, validate_layout_boxes


class RendererContractTests(unittest.TestCase):
    def test_validation_clamps_boxes_to_image(self):
        boxes = torch.tensor([[[0.8, 0.7, 0.5, 0.6]]])
        checked = validate_layout_boxes(boxes)
        self.assertAlmostEqual(float(checked[0, 0, 2]), 0.2, places=5)
        self.assertAlmostEqual(float(checked[0, 0, 3]), 0.3, places=5)

    def test_invalid_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_layout_boxes(torch.zeros(2, 4))

    def test_nan_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_layout_boxes(torch.tensor([[[float("nan"), 0, 0.2, 0.2]]]))

    def test_rasterizer_returns_rgb_images(self):
        boxes = torch.tensor([[[0.1, 0.2, 0.4, 0.3], [0.0, 0.0, 0.0, 0.0]]])
        images = rasterize_layout_boxes(boxes, image_size=64)
        self.assertEqual(len(images), 1)
        self.assertIsInstance(images[0], Image.Image)
        self.assertEqual(images[0].mode, "RGB")
        self.assertEqual(images[0].size, (64, 64))
        self.assertGreater(images[0].getbbox()[2], 0)

    def test_zero_area_slot_is_ignored(self):
        boxes = torch.zeros(1, 2, 4)
        image = rasterize_layout_boxes(boxes, image_size=64)[0]
        self.assertEqual(image.getbbox(), None)


if __name__ == "__main__":
    unittest.main()
