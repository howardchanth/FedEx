"""Download the pinned public corpus files (data/sources.json) and the pinned OLMo-2 model, checking every sha256.

Usage:
  python scripts/download_sources.py --sources <sources_dir> [--hf-home <HF_HOME>]
Creates <sources_dir>/hf_cache (MedMentions and BC5CDR files at their pinned revisions) and <sources_dir>/genia (the two
official JNLPBA/GENIA archives). With --hf-home, also downloads allenai/OLMo-2-0425-1B-Instruct at its pinned revision
into <HF_HOME>/hub and points that cache's refs/main at it, so offline loading (HF_HUB_OFFLINE=1) resolves to exactly
that revision. Needs network access; run it before sourcing configs/env/base.env (which switches the hub offline).
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO = Path(__file__).resolve().parents[1]


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources", required=True)
    parser.add_argument("--hf-home", default=None)
    args = parser.parse_args()
    sources = json.loads((REPO / "data" / "sources.json").read_text())
    root = Path(args.sources).resolve()
    for site in ("medmentions", "bc5cdr"):
        entry = sources["sites"][site]
        for split, item in entry["files"].items():
            path = hf_hub_download(repo_id=entry["repo"], repo_type="dataset", filename=item["path"],
                                   revision=entry["revision"], cache_dir=str(root / "hf_cache"))
            if sha256(path) != item["sha256"]:
                raise SystemExit(f"sha256 mismatch: {site}/{split} {item['path']}")
            print(f"ok {site}/{split}: {item['path']}")
    genia = root / "genia"
    genia.mkdir(parents=True, exist_ok=True)
    for split, item in sources["sites"]["jnlpba"]["archives"].items():
        target = genia / item["url"].rsplit("/", 1)[1]
        if not target.exists():
            with urllib.request.urlopen(item["url"]) as response, open(target, "wb") as handle:
                handle.write(response.read())
        if sha256(target) != item["sha256"]:
            raise SystemExit(f"sha256 mismatch: jnlpba/{split} {target.name}")
        print(f"ok jnlpba/{split}: {target.name}")
    if args.hf_home:
        model = sources["model"]
        cache = Path(args.hf_home).resolve() / "hub"
        snapshot = snapshot_download(repo_id=model["repo"], revision=model["revision"], cache_dir=str(cache))
        refs = cache / ("models--" + model["repo"].replace("/", "--")) / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / "main").write_text(model["revision"])
        print(f"ok model {model['repo']}@{model['revision']}: {snapshot}")


if __name__ == "__main__":
    main()
