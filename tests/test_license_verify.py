import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import license_verify as lv  # noqa: E402


def good(**over):
    r = {"image_id": "x1", "source_url": "https://example.org/a", "creator": "Jane", "license_id": "CC0-1.0",
         "license_name": "CC0 1.0", "license_url": lv.ALLOWED["CC0-1.0"]["url"], "download_date": "2026-12-09",
         "sha256": "a" * 64}
    r.update(over)
    return r


def test_cc0_record_passes():
    assert lv.verify(good()) == (True, [])


def test_unknown_license_rejected():
    ok, reasons = lv.verify(good(license_id="All-Rights-Reserved", license_url="https://example.org/terms"))
    assert not ok and any("allowlist" in r for r in reasons)


def test_missing_creator_rejected():
    ok, reasons = lv.verify(good(creator=""))
    assert not ok and "missing creator" in reasons


def test_wrong_license_url_rejected():
    ok, reasons = lv.verify(good(license_url="https://example.org/fake"))
    assert not ok and any("official license URL" in r for r in reasons)


def test_cc_by_needs_attribution():
    rec = good(license_id="CC-BY-4.0", license_url=lv.ALLOWED["CC-BY-4.0"]["url"])
    ok, reasons = lv.verify(rec)
    assert not ok and any("attribution" in r for r in reasons)
    assert lv.verify(dict(rec, attribution="Jane, CC BY 4.0"))[0]


def test_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc" * 1000)
    assert lv.sha256_file(p) == hashlib.sha256(b"abc" * 1000).hexdigest()
