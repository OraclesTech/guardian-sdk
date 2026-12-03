#!/usr/bin/env python3
"""Release guard for PyPI publishes. Standard library only.

Two checks from the AI-agent CI/CD checklist (oraclestechnologies.com/resources/
ai-agent-cicd-checklist/), applied to our own releases:

  contents  (item 18)  Inspect every wheel/sdist BEFORE upload. Fail on secrets or
                       credential files, and on anything the profile says must never
                       ship (paid assets in the community wheel, source code in the
                       compiled self-host wheel).
  snapshot             Record which files of this version are already on PyPI, so a
                       publish with skip-existing can be verified without false alarms.
  verify    (item 19)  AFTER upload, read PyPI's recorded SHA-256 for every file and
                       compare it with the artifact this workflow built. A mismatch
                       means what consumers download is not what CI produced.

Usage:
  release_guard.py contents DIST --profile {community,selfhost,mcp}
  release_guard.py snapshot DIST --out existing.json
  release_guard.py verify   DIST [--existing existing.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# Files that must never be inside any distribution we publish.
_SECRET_PATTERNS = [
    r"(^|/)\.env(\.[^/]*)?$",
    r"\.(pem|key|p12|pfx|jks|keystore)$",
    r"(^|/)id_(rsa|dsa|ecdsa|ed25519)(\.pub)?$",
    r"(^|/)\.(pypirc|npmrc|netrc|git-credentials|pgpass)$",
    r"(^|/)\.git/",
    r"(^|/)\.docker/config\.json$",
    r"(^|/)(credentials|secrets?)(\.(json|ya?ml|toml|txt))?$",
    r"signing_key",
]

# Paid / proprietary assets that are delivered sealed, never in a public artifact.
_PAID_ASSET_PATTERNS = [
    r"\.onnx(\.data)?$",
    r"(^|/)model_signatures\.json$",
    r"(^|/)threat_embeddings\.json$",
    r"threat_patterns_licensed",
]

PROFILES = {
    # Public community SDK (guardian-sdk). The engine (analyzers/, guardian.py) is a
    # gitignored runtime copy and must never ship here.
    "community": {
        "forbid": _PAID_ASSET_PATTERNS + [r"(^|/)ethicore_guardian/analyzers/", r"(^|/)ethicore_guardian/guardian\.py$"],
        "allow_sdist": True,
        "py_allow": None,  # any .py allowed
    },
    # Compiled self-host wheel: binaries only. The only Python source that may ship is
    # package __init__ stubs and the community-fallback pattern table.
    "selfhost": {
        "forbid": _PAID_ASSET_PATTERNS + [r"\.(c|cpp|pyx|pxd)$"],
        "allow_sdist": False,
        "py_allow": [r"/__init__\.py$", r"/_engine/data/threat_patterns\.py$"],
    },
    # MCP client: pure Python source is expected; no engine assets.
    "mcp": {
        "forbid": _PAID_ASSET_PATTERNS + [r"(^|/)analyzers/"],
        "allow_sdist": True,
        "py_allow": None,
    },
}


def _artifacts(dist: Path) -> list[Path]:
    files = sorted(p for p in dist.rglob("*") if p.is_file() and (p.suffix == ".whl" or p.name.endswith(".tar.gz")))
    if not files:
        sys.exit(f"release_guard: no wheels or sdists found under {dist}")
    return files


def _members(path: Path) -> list[str]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            return z.namelist()
    with tarfile.open(path, "r:gz") as t:
        # Drop the leading "<name>-<version>/" directory so patterns match package paths.
        return [m.name.split("/", 1)[1] if "/" in m.name else m.name for m in t.getmembers() if m.isfile()]


def cmd_contents(dist: Path, profile_name: str) -> int:
    profile = PROFILES[profile_name]
    forbid = [re.compile(p, re.IGNORECASE) for p in _SECRET_PATTERNS + profile["forbid"]]
    py_allow = [re.compile(p) for p in profile["py_allow"]] if profile["py_allow"] is not None else None
    problems: list[str] = []
    for art in _artifacts(dist):
        if art.name.endswith(".tar.gz") and not profile["allow_sdist"]:
            problems.append(f"{art.name}: sdist not allowed for profile '{profile_name}' (would ship source)")
            continue
        names = _members(art)
        for name in names:
            norm = "/" + name.replace("\\", "/")
            hit = next((p.pattern for p in forbid if p.search(norm)), None)
            if hit:
                problems.append(f"{art.name}: {name}  (matches {hit})")
            elif py_allow is not None and norm.endswith(".py") and not any(p.search(norm) for p in py_allow):
                problems.append(f"{art.name}: {name}  (Python source in a binary-only wheel)")
        print(f"checked {art.name}: {len(names)} files")
    if problems:
        print("\nRELEASE BLOCKED: unexpected files in the distribution:")
        print("\n".join(f"  - {p}" for p in problems))
        return 1
    print(f"contents OK (profile '{profile_name}')")
    return 0


def _name_version(art: Path) -> tuple[str, str]:
    stem = art.name[:-7] if art.name.endswith(".tar.gz") else art.name
    parts = stem.split("-")
    return re.sub(r"[-_.]+", "-", parts[0]).lower(), parts[1]


def _pypi_digests(project: str, version: str) -> dict[str, str]:
    url = f"https://pypi.org/pypi/{project}/{version}/json"
    req = urllib.request.Request(url, headers={"User-Agent": "release-guard", "Cache-Control": "no-cache"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {}
        raise
    return {u["filename"]: u["digests"]["sha256"] for u in data.get("urls", [])}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_snapshot(dist: Path, out: Path) -> int:
    existing: dict[str, str] = {}
    for key in {_name_version(a) for a in _artifacts(dist)}:
        existing.update(_pypi_digests(*key))
    out.write_text(json.dumps(existing, indent=2))
    print(f"{len(existing)} file(s) of this version already on PyPI")
    return 0


def cmd_verify(dist: Path, existing_path: Path | None) -> int:
    existing = json.loads(existing_path.read_text()) if existing_path and existing_path.exists() else {}
    arts = _artifacts(dist)
    pending = {a.name: a for a in arts}
    failures: list[str] = []
    for attempt in range(30):  # PyPI's JSON index can lag the upload by a minute or two
        remote: dict[str, str] = {}
        for key in {_name_version(a) for a in arts}:
            remote.update(_pypi_digests(*key))
        for name in list(pending):
            if name not in remote:
                continue
            local = _sha256(pending.pop(name))
            if remote[name] == local:
                print(f"OK        {name}  sha256={local}")
            elif name in existing:
                # Uploaded by an earlier run and skipped this time (skip-existing): the
                # registry copy predates this build, so a different hash is expected.
                print(f"PREEXIST  {name}  registry copy is from an earlier run; not compared")
            else:
                failures.append(f"{name}: PyPI sha256 {remote[name]} != built {local}")
        if not pending:
            break
        print(f"waiting for PyPI to list {len(pending)} file(s) (attempt {attempt + 1}/30)")
        time.sleep(10)
    failures += [f"{n}: not listed on PyPI after upload" for n in pending]
    if failures:
        print("\nPOST-PUBLISH VERIFICATION FAILED:")
        print("\n".join(f"  - {f}" for f in failures))
        return 1
    print("post-publish verification OK: registry matches the CI build")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("contents"); c.add_argument("dist", type=Path); c.add_argument("--profile", choices=sorted(PROFILES), required=True)
    s = sub.add_parser("snapshot"); s.add_argument("dist", type=Path); s.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("verify"); v.add_argument("dist", type=Path); v.add_argument("--existing", type=Path)
    a = ap.parse_args()
    if a.cmd == "contents":
        return cmd_contents(a.dist, a.profile)
    if a.cmd == "snapshot":
        return cmd_snapshot(a.dist, a.out)
    return cmd_verify(a.dist, a.existing)


if __name__ == "__main__":
    sys.exit(main())
