#!/usr/bin/env python3
"""Acquire MAdVerse metadata from Zenodo with checksum verification.

Metadata-only is the default. Large copyrighted image archives are never
downloaded implicitly. Review source-site terms before image acquisition.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import requests

RECORD_API = "https://zenodo.org/api/records/10657763"
METADATA_KEYS = {
    "web": "web_annot_j.json",
    "adgal": "adgal_annot_j.json",
    "epaper1": "epaper1_annotation.json",
    "epaper2": "epaper2_annotation.json",
}
ARCHIVE_KEYS = {
    "online_ads": "OnlineAds.zip",
    "advert_gallery": "Advert_Gallery.zip",
}


def digest_file(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(session, item, output):
    links = item.get("links", {})
    url = links.get("content") or links.get("download") or links.get("self")
    if url and "/api/records/" in url and not url.endswith("/content"):
        url = url.rstrip("/") + "/content"
    if not url:
        raise RuntimeError(f"No download URL for {item['key']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".part")
    with session.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with tmp.open("wb") as stream:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    stream.write(chunk)
    expected = item.get("checksum", "")
    if ":" in expected:
        algorithm, expected_hash = expected.split(":", 1)
        actual = digest_file(tmp, algorithm)
        if actual.lower() != expected_hash.lower():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Checksum mismatch for {item['key']}: expected {expected}, got {algorithm}:{actual}")
    tmp.replace(output)
    return {"file": item["key"], "path": str(output), "bytes": output.stat().st_size, "checksum": expected}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="bacag_workspace/external/madverse")
    parser.add_argument("--metadata", nargs="+", choices=sorted(METADATA_KEYS), default=["web", "adgal"])
    parser.add_argument("--download-archives", nargs="*", choices=sorted(ARCHIVE_KEYS), default=[])
    parser.add_argument("--confirm-large-download", action="store_true")
    args = parser.parse_args()
    if args.download_archives and not args.confirm_large_download:
        parser.error("Archive downloads require --confirm-large-download; archives are hundreds of MB to multiple GB.")
    session = requests.Session()
    session.headers.update({"User-Agent": "BACAG-research-dataset-audit/1.1"})
    response = session.get(RECORD_API, timeout=(30, 120))
    response.raise_for_status()
    record = response.json()
    files = {item["key"]: item for item in record.get("files", [])}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "zenodo_record_metadata.json").write_text(json.dumps({
        "id": record.get("id"), "doi": record.get("doi"), "version": record.get("metadata", {}).get("version"),
        "created": record.get("created"), "modified": record.get("updated"),
        "license": record.get("metadata", {}).get("license"),
        "notes": "MAdVerse annotations are CC BY-NC 4.0; underlying image copyrights remain with original sources."
    }, indent=2), encoding="utf-8")
    results = []
    for key in args.metadata:
        filename = METADATA_KEYS[key]
        if filename not in files:
            raise RuntimeError(f"Zenodo record has no file named {filename}")
        results.append(download(session, files[filename], out / "metadata" / filename))
    for key in args.download_archives:
        filename = ARCHIVE_KEYS[key]
        if filename not in files:
            raise RuntimeError(f"Zenodo record has no file named {filename}")
        results.append(download(session, files[filename], out / "archives" / filename))
    (out / "acquisition_manifest.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"record_id": record.get("id"), "downloaded": results,
                      "warning": "Metadata download does not grant rights to redistribute source images."}, indent=2))


if __name__ == "__main__":
    main()
