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
            summary, rows, extra, near = audit_archive(archive, metadata)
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
            summary, rows, extra, near = audit_archive(archive, metadata)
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
            summary, rows, extra, near = audit_archive(archive, metadata)
            self.assertEqual(summary["exact_duplicate_content_groups"], 1)
            self.assertEqual(summary["exact_duplicate_files_beyond_first"], 1)

    def test_dhash_finds_candidate_but_not_as_confirmed_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "gallery.zip"
            first = Image.new("RGB", (64, 64), (120, 120, 120))
            second = first.copy()
            second.putpixel((63, 63), (255, 0, 0))
            b1, b2 = io.BytesIO(), io.BytesIO()
            first.save(b1, format="PNG"); second.save(b2, format="PNG")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("Advert_Gallery/brand/a.png", b1.getvalue())
                z.writestr("Advert_Gallery/brand/b.png", b2.getvalue())
            metadata = [
                {"img_path": "../Advert_Gallery/brand/a.png", "hier_annot": ["c", "s", "brand"]},
                {"img_path": "../Advert_Gallery/brand/b.png", "hier_annot": ["c", "s", "brand"]},
            ]
            summary, rows, extra, near = audit_archive(archive, metadata, near_duplicate_threshold=4)
            self.assertNotEqual(rows[0]["sha256"], rows[1]["sha256"])
            self.assertEqual(len(near), 1)
            self.assertEqual(near[0]["review_status"], "candidate_requires_human_visual_review")


if __name__ == "__main__":
    unittest.main()
