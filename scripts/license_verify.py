import hashlib
import json
import sys
from pathlib import Path

ALLOWED = {
    "CC0-1.0": {"name": "Creative Commons Zero v1.0 Universal", "url": "https://creativecommons.org/publicdomain/zero/1.0/", "attribution": False},
    "PDM-1.0": {"name": "Public Domain Mark 1.0", "url": "https://creativecommons.org/publicdomain/mark/1.0/", "attribution": False},
    "CC-BY-4.0": {"name": "Creative Commons Attribution 4.0", "url": "https://creativecommons.org/licenses/by/4.0/", "attribution": True},
}

REQUIRED = ("image_id", "source_url", "creator", "license_name", "license_url", "download_date", "sha256")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(record):
    reasons = []
    for key in REQUIRED:
        if not str(record.get(key, "")).strip():
            reasons.append(f"missing {key}")
    lic = str(record.get("license_id", "")).strip()
    if lic not in ALLOWED:
        reasons.append(f"license not on the allowlist: {lic or 'none'}")
    else:
        if record.get("license_url") != ALLOWED[lic]["url"]:
            reasons.append("license_url does not match the official license URL")
        if ALLOWED[lic]["attribution"] and not str(record.get("attribution", "")).strip():
            reasons.append("attribution text required but missing")
    return (not reasons, reasons)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Verify source-image license records (JSONL). Exits 1 if any record fails.")
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args(argv)
    failed = 0
    total = 0
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        ok, reasons = verify(json.loads(line))
        if not ok:
            failed += 1
            print(json.dumps({"record": line[:120], "reasons": reasons}))
    print(f"checked {total}, failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
