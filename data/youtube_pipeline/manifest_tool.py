"""Manifest tooling for data/youtube_pipeline/manifest.json (SLICE_PROMPTS Card 1).

Entries: {url, title, deck_match_count, resolution, verified_no_facecam}. Candidates are added
by a human or agent who actually watched the video; this tool never invents entries.

    python data/youtube_pipeline/manifest_tool.py add --url URL --title T --deck-match 6 \
        --resolution 1280x720 --verified-no-facecam
    python data/youtube_pipeline/manifest_tool.py check [--min 25]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

MANIFEST = Path(__file__).with_name("manifest.json")
YT = re.compile(r"^https://(www\.)?(youtube\.com/watch\?v=|youtu\.be/)[\w-]{11}")
RES = re.compile(r"^\d{3,4}x\d{3,4}$")
FIELDS = ("url", "title", "deck_match_count", "resolution", "verified_no_facecam")


def load(path: Path = MANIFEST) -> list:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def validate_entry(e: dict) -> list:
    errs = [f"missing {k}" for k in FIELDS if k not in e]
    if errs:
        return errs
    if not YT.match(str(e["url"])):
        errs.append("url is not a YouTube watch/short link")
    if not str(e["title"]).strip():
        errs.append("empty title")
    n = e["deck_match_count"]
    if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= 8:
        errs.append("deck_match_count must be int 0..8")
    if not RES.match(str(e["resolution"])):
        errs.append("resolution must look like 1280x720")
    if not isinstance(e["verified_no_facecam"], bool):
        errs.append("verified_no_facecam must be bool")
    return errs


def check(entries: list, minimum: int = 25) -> list:
    errs = []
    if len(entries) < minimum:
        errs.append(f"only {len(entries)} entries, need >= {minimum}")
    seen = set()
    for i, e in enumerate(entries):
        errs += [f"[{i}] {x}" for x in validate_entry(e)]
        if e.get("url") in seen:
            errs.append(f"[{i}] duplicate url")
        seen.add(e.get("url"))
        if e.get("verified_no_facecam") is not True:
            errs.append(f"[{i}] not verified_no_facecam")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add")
    add.add_argument("--url", required=True)
    add.add_argument("--title", required=True)
    add.add_argument("--deck-match", type=int, required=True)
    add.add_argument("--resolution", required=True)
    add.add_argument("--verified-no-facecam", action="store_true")
    chk = sub.add_parser("check")
    chk.add_argument("--min", type=int, default=25)
    chk.add_argument("--path", default=str(MANIFEST))
    a = ap.parse_args()
    if a.cmd == "add":
        e = {"url": a.url, "title": a.title, "deck_match_count": a.deck_match,
             "resolution": a.resolution, "verified_no_facecam": a.verified_no_facecam}
        errs = validate_entry(e)
        if any(x.get("url") == a.url for x in load()):
            errs.append("url already in manifest")
        if errs:
            print("\n".join(errs), file=sys.stderr)
            return 1
        m = load() + [e]
        MANIFEST.write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"added; {len(m)} entries")
        return 0
    errs = check(load(Path(a.path)), a.min)
    if errs:
        print("\n".join(errs), file=sys.stderr)
        return 1
    print("manifest OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
