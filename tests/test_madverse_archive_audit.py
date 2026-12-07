import io, tempfile, unittest, zipfile
from pathlib import Path
from PIL import Image
from scripts.audit_madverse_archive import audit_archive


def png(size=(12, 8), color=(10, 20, 30)):
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, format="PNG")
    return b.getvalue()


class MadverseArchiveAuditTests(unittest.TestCase):
    def test_full_path_reconciliation_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "gallery.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("NewsPaperAds/Advert_Gallery/brand/a.png", png())
                z.writestr("NewsPaperAds/Advert_Gallery/brand/b.png", png((20, 10)))
            metadata = [
                {"img_path": "../NewsPaperAds/Advert_Gallery/brand/a.png",
                 "hier_annot": ["cat", "sub", "brand"], "language": "english",
                 "source": "newspaper", "ad_type": "product"},
                {"img_path": "../NewsPaperAds/Advert_Gallery/brand/b.png",
                 "hier_annot": ["cat", "sub", "brand"], "language": "english",
                 "source": "newspaper", "ad_type": "brand"},
            ]
            summary, rows, extra = audit_archive(archive, metadata)
            self.assertEqual(summary["verified_images"], 2)
            self.assertEqual(summary["missing_archive_paths"], 0)
            self.assertEqual(rows[0]["width"], 12)
            self.assertEqual(len(rows[0]["sha256"]), 64)
            self.assertEqual(extra, [])

    def test_same_basename_different_folder_does_not_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "gallery.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("Advert_Gallery/other/ad.png", png())
            metadata = [{"img_path": "../NewsPaperAds/Advert_Gallery/brand/ad.png",
                         "hier_annot": ["cat", "sub", "brand"]}]
            summary, rows, extra = audit_archive(archive, metadata)
            self.assertEqual(summary["missing_archive_paths"], 1)
            self.assertEqual(rows[0]["status"], "missing_archive")
            self.assertEqual(extra, ["other/ad.png"])

    def test_exact_duplicate_content_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "gallery.zip"
            payload = png()
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("Advert_Gallery/brand/a.png", payload)
                z.writestr("Advert_Gallery/brand/b.png", payload)
            metadata = [
                {"img_path": "../Advert_Gallery/brand/a.png", "hier_annot": ["c", "s", "brand"]},
                {"img_path": "../Advert_Gallery/brand/b.png", "hier_annot": ["c", "s", "brand"]},
            ]
            summary, rows, extra = audit_archive(archive, metadata)
            self.assertEqual(summary["exact_duplicate_content_groups"], 1)
            self.assertEqual(summary["exact_duplicate_files_beyond_first"], 1)


if __name__ == "__main__":
    unittest.main()
