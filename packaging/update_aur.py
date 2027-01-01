#!/usr/bin/env python3
"""Sync and validate Arch Linux AUR packaging files (PKGBUILD and .SRCINFO).

Usage:
  python3 packaging/update_aur.py --version 0.3.34 --deb-sha256 <sha256> [--license-sha256 <sha256>] [--pkgrel 1]
  python3 packaging/update_aur.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shlex
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
AUR_DIR = REPO_ROOT / "packaging" / "aur"
PKGBUILD_PATH = AUR_DIR / "PKGBUILD"
SRCINFO_PATH = AUR_DIR / ".SRCINFO"
LICENSE_PATH = REPO_ROOT / "LICENSE"
SCOOP_PATH = REPO_ROOT / "bucket" / "retype.json"

VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,3}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SCALAR_FIELDS = ("pkgname", "pkgver", "pkgrel", "pkgdesc", "url", "install")
ARRAY_FIELDS = (
    "arch",
    "license",
    "depends",
    "optdepends",
    "provides",
    "conflicts",
    "options",
    "source",
    "sha256sums",
)


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_unquoted_close_paren(text: str, start: int) -> int:
    """Return index of the matching unquoted ')' starting at `start`, or -1."""
    quote: str | None = None
    in_comment = False
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if in_comment:
            if ch == "\n":
                in_comment = False
        elif quote == "'":
            if ch == "'":
                quote = None
        elif quote == '"':
            if ch == "\\" and i + 1 < n:
                i += 1
            elif ch == '"':
                quote = None
        else:
            if ch == "#":
                in_comment = True
            elif ch in ("'", '"'):
                quote = ch
            elif ch == "\\" and i + 1 < n:
                i += 1
            elif ch == ")":
                return i
        i += 1
    return -1


def parse_pkgbuild(text: str) -> dict[str, str | list[str]]:
    data: dict[str, str | list[str]] = {}
    i = 0
    n = len(text)
    while i < n:
        line_end = text.find("\n", i)
        if line_end == -1:
            line_end = n
        raw_line = text[i:line_end]
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("package()"):
            i = line_end + 1
            continue

        m_arr = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=\(", raw_line)
        if m_arr and m_arr.group(1) in ARRAY_FIELDS:
            key = m_arr.group(1)
            body_start = i + m_arr.end()
            close_idx = _find_unquoted_close_paren(text, body_start)
            if close_idx == -1:
                raise ValueError(f"Unterminated array in PKGBUILD: {key}")
            data[key] = shlex.split(text[body_start:close_idx], comments=True)
            next_nl = text.find("\n", close_idx)
            i = n if next_nl == -1 else next_nl + 1
            continue

        m_scalar = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", raw_line)
        if m_scalar and m_scalar.group(1) in SCALAR_FIELDS:
            key = m_scalar.group(1)
            val_tokens = shlex.split(m_scalar.group(2), comments=True)
            if len(val_tokens) != 1:
                raise ValueError(f"Expected single value for {key}, got {val_tokens!r}")
            data[key] = val_tokens[0]

        i = line_end + 1

    missing = [k for k in (*SCALAR_FIELDS, *ARRAY_FIELDS) if k not in data]
    if missing:
        raise ValueError(f"Missing required PKGBUILD fields: {', '.join(missing)}")
    return data


def expand_vars(value: str, pkgname: str, pkgver: str) -> str:
    return (
        value.replace("${pkgver}", pkgver)
        .replace("$pkgver", pkgver)
        .replace("${pkgname}", pkgname)
        .replace("$pkgname", pkgname)
    )


def render_srcinfo(meta: dict[str, str | list[str]]) -> str:
    pkgname = str(meta["pkgname"])
    pkgver = str(meta["pkgver"])
    pkgrel = str(meta["pkgrel"])
    pkgdesc = str(meta["pkgdesc"])
    url = expand_vars(str(meta["url"]), pkgname, pkgver)
    install = str(meta["install"])

    out = [
        f"pkgbase = {pkgname}",
        f"\tpkgdesc = {pkgdesc}",
        f"\tpkgver = {pkgver}",
        f"\tpkgrel = {pkgrel}",
        f"\turl = {url}",
        f"\tinstall = {install}",
    ]
    for field in (
        "arch",
        "license",
        "depends",
        "optdepends",
        "provides",
        "conflicts",
        "options",
        "source",
        "sha256sums",
    ):
        items = meta[field]
        assert isinstance(items, list)
        for item in items:
            rendered = expand_vars(item, pkgname, pkgver) if field == "source" else item
            out.append(f"\t{field} = {rendered}")

    out.extend(["", f"pkgname = {pkgname}", ""])
    return "\n".join(out)


def update_pkgbuild_text(
    text: str, version: str, pkgrel: int, deb_sha256: str, license_sha256: str
) -> str:
    text, n_ver = re.subn(r"(?m)^pkgver=.*$", f"pkgver={version}", text, count=1)
    text, n_rel = re.subn(r"(?m)^pkgrel=.*$", f"pkgrel={pkgrel}", text, count=1)
    new_sums = (
        "sha256sums=(\n"
        f"  '{deb_sha256}'\n"
        f"  '{license_sha256}'\n"
        ")"
    )
    text, n_sums = re.subn(
        r"(?ms)^sha256sums=\(.*?\n\)",
        new_sums,
        text,
        count=1,
    )
    if (n_ver, n_rel, n_sums) != (1, 1, 1):
        raise ValueError(
            f"Unexpected PKGBUILD replacement counts: pkgver={n_ver}, pkgrel={n_rel}, sha256sums={n_sums}"
        )
    return text


def check_aur() -> int:
    errors: list[str] = []
    for required in (PKGBUILD_PATH, SRCINFO_PATH):
        if not required.is_file():
            errors.append(f"Missing required file: {required}")
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    pkgbuild_text = PKGBUILD_PATH.read_text(encoding="utf-8")
    meta = parse_pkgbuild(pkgbuild_text)

    pkgname = str(meta["pkgname"])
    pkgver = str(meta["pkgver"])
    pkgrel = str(meta["pkgrel"])
    install_script = str(meta["install"])
    sources = meta["source"]
    sha256sums = meta["sha256sums"]
    assert isinstance(sources, list) and isinstance(sha256sums, list)

    if pkgname != "retype-bin":
        errors.append(f"Unexpected pkgname: {pkgname!r} (expected 'retype-bin')")
    if not VERSION_RE.fullmatch(pkgver):
        errors.append(f"Invalid pkgver: {pkgver!r}")
    if not pkgrel.isdigit() or int(pkgrel) < 1:
        errors.append(f"Invalid pkgrel: {pkgrel!r}")
    if not (AUR_DIR / install_script).is_file():
        errors.append(f"Missing install script referenced by PKGBUILD: {install_script}")

    expected_sources = [
        f"https://github.com/uriva/retype/releases/download/v{pkgver}/retype_{pkgver}_amd64.deb",
        f"LICENSE-v{pkgver}::https://raw.githubusercontent.com/uriva/retype/v{pkgver}/LICENSE",
    ]
    expanded_sources = [expand_vars(s, pkgname, pkgver) for s in sources]
    if expanded_sources != expected_sources:
        errors.append(
            f"Unexpected source entries: {expanded_sources!r} (expected {expected_sources!r})"
        )

    if len(sha256sums) != len(sources):
        errors.append(
            f"sha256sums length ({len(sha256sums)}) does not match source length ({len(sources)})"
        )
    for idx, digest in enumerate(sha256sums):
        if not SHA256_RE.fullmatch(digest):
            errors.append(f"Invalid sha256sums[{idx}]: {digest!r}")

    expected_srcinfo = render_srcinfo(meta)
    actual_srcinfo = SRCINFO_PATH.read_text(encoding="utf-8")
    if actual_srcinfo != expected_srcinfo:
        errors.append(
            "packaging/aur/.SRCINFO is out of sync with packaging/aur/PKGBUILD "
            "(regenerate with packaging/update_aur.py)"
        )

    # Compare against bucket/retype.json (the release-synced manifest committed alongside
    # Casks/retype.rb and packaging/aur/* on every release; site/version.json is a static
    # fallback overwritten dynamically at Cloudflare Worker deploy time).
    if SCOOP_PATH.is_file():
        scoop_ver = json.loads(SCOOP_PATH.read_text(encoding="utf-8")).get("version")
        if scoop_ver != pkgver:
            errors.append(
                f"PKGBUILD pkgver ({pkgver}) does not match bucket/retype.json version ({scoop_ver})"
            )

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(
        f"AUR check OK: {pkgname} {pkgver}-{pkgrel} "
        f"(deb={sha256sums[0][:12]}..., license={sha256sums[1][:12]}...)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Update or verify packaging/aur/PKGBUILD and packaging/aur/.SRCINFO"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate PKGBUILD and .SRCINFO consistency without modifying files",
    )
    parser.add_argument("--version", help="Release version (e.g. 0.3.34)")
    parser.add_argument(
        "--pkgrel", type=int, default=1, help="Arch pkgrel integer (default: 1)"
    )
    parser.add_argument("--deb-sha256", help="SHA256 hex digest of retype_<ver>_amd64.deb")
    parser.add_argument(
        "--license-sha256",
        help="SHA256 hex digest of LICENSE (defaults to repo root LICENSE)",
    )
    args = parser.parse_args()

    if args.check:
        return check_aur()

    if not args.version or not args.deb_sha256:
        parser.error("--version and --deb-sha256 are required unless --check is set")

    version = args.version.lstrip("v")
    if not VERSION_RE.fullmatch(version):
        parser.error(f"Invalid --version: {args.version!r}")
    if args.pkgrel < 1:
        parser.error(f"Invalid --pkgrel: {args.pkgrel}")

    deb_sha = args.deb_sha256.strip().lower()
    if not SHA256_RE.fullmatch(deb_sha):
        parser.error(f"Invalid --deb-sha256: {args.deb_sha256!r}")

    if args.license_sha256:
        license_sha = args.license_sha256.strip().lower()
        if not SHA256_RE.fullmatch(license_sha):
            parser.error(f"Invalid --license-sha256: {args.license_sha256!r}")
    else:
        license_sha = sha256_file(LICENSE_PATH)

    updated_pkgbuild = update_pkgbuild_text(
        PKGBUILD_PATH.read_text(encoding="utf-8"),
        version=version,
        pkgrel=args.pkgrel,
        deb_sha256=deb_sha,
        license_sha256=license_sha,
    )
    PKGBUILD_PATH.write_text(updated_pkgbuild, encoding="utf-8")

    meta = parse_pkgbuild(updated_pkgbuild)
    SRCINFO_PATH.write_text(render_srcinfo(meta), encoding="utf-8")
    print(f"Updated AUR package files to {meta['pkgname']} {version}-{args.pkgrel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
