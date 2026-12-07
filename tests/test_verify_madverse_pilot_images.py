import io, tempfile, unittest, zipfile
from pathlib import Path
from PIL import Image
from scripts.verify_madverse_pilot_images import verify_archive


def png_bytes(size=(12, 8)):
    buffer = io.BytesIO()
    Image.new("RGB", size).save(buffer, format="PNG")
    return buffer.getvalue()


class MadverseImageVerificationTests(unittest.TestCase):
    def test_verifies_unique_metadata_and_archive_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "ads.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("Advert_Gallery/brand_x/ad.png", png_bytes())
            metadata = [{"img_path": "../Advert_Gallery/brand_x/ad.png",
                         "hier_annot": ["a", "b", "brand_x"], "language": "english",
                         "source": "newspaper", "ad_type": "product"}]
            pilot = {"brand_x": [{"path": r"old\\brand_x\\ad.png"}]}
            rows = verify_archive(archive, metadata, pilot)
            self.assertEqual(rows[0]["status"], "verified")
            self.assertEqual((rows[0]["width"], rows[0]["height"]), (12, 8))
            self.assertEqual(rows[0]["leaf_label_matches_group"], True)
            self.assertEqual(len(rows[0]["sha256"]), 64)

    def test_duplicate_archive_basenames_are_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "ads.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("a/ad.png", png_bytes())
                z.writestr("b/ad.png", png_bytes())
            metadata = [{"img_path": "a/ad.png", "hier_annot": ["a", "b", "brand_x"]}]
            pilot = {"brand_x": [{"path": "ad.png"}]}
            rows = verify_archive(archive, metadata, pilot)
            self.assertEqual(rows[0]["status"], "ambiguous_archive")
            self.assertEqual(rows[0]["sha256"], "")

    def test_same_basename_with_different_source_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "ads.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("NewsPaperAds/Advert_Gallery/other/ad.png", png_bytes())
            metadata = [{"img_path": "../NewsPaperAds/Advert_Gallery/brand_x/ad.png",
                         "hier_annot": ["a", "b", "brand_x"]}]
            pilot = {"brand_x": [{"path": "legacy/ad.png"}]}
            rows = verify_archive(archive, metadata, pilot)
            self.assertEqual(rows[0]["status"], "path_mismatch")
            self.assertEqual(rows[0]["sha256"], "")


if __name__ == "__main__":
    unittest.main()
