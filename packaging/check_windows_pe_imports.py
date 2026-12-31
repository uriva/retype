#!/usr/bin/env python3
"""Verify a Windows PE executable does not dynamically import MSVC runtime DLLs.

Inspects both the standard PE Import Directory (DataDirectory[1]) and the
Delay-Load Import Directory (DataDirectory[13]) without any third-party
dependencies. Fails if the binary imports vcruntime*.dll, msvcp*.dll,
msvcr*.dll, concrt*.dll, or vcomp*.dll (which cause STATUS_DLL_NOT_FOUND /
0xC0000135 on clean Windows systems without VC++ Redistributable).
"""

from __future__ import annotations

import pathlib
import re
import struct
import sys

FORBIDDEN_DLL_RE = re.compile(
    r"^(?:vcruntime|msvcp|msvcr|concrt|vcomp).*\.dll$", re.IGNORECASE
)


def _read_c_string(data: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(data):
        raise ValueError(f"C-string offset out of bounds: {offset}")
    end = data.find(b"\x00", offset)
    if end == -1:
        raise ValueError(f"Unterminated C-string at offset {offset}")
    return data[offset:end].decode("ascii", errors="replace")


def parse_pe_imported_dlls(data: bytes) -> list[str]:
    """Return all DLL names imported (standard + delay-load) by a PE32/PE32+ image."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise ValueError("Not a valid MZ/PE executable")

    (pe_off,) = struct.unpack_from("<I", data, 0x3C)
    if pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\x00\x00":
        raise ValueError("Missing PE\\0\\0 signature")

    coff_off = pe_off + 4
    _, num_sections, _, _, _, opt_size, _ = struct.unpack_from(
        "<HHIIIHH", data, coff_off
    )
    opt_off = coff_off + 20
    if opt_off + opt_size > len(data) or opt_size < 2:
        raise ValueError("Truncated Optional Header")

    (magic,) = struct.unpack_from("<H", data, opt_off)
    if magic == 0x10B:  # PE32
        (image_base,) = struct.unpack_from("<I", data, opt_off + 28)
        num_rva_off = opt_off + 92
        dd_off = opt_off + 96
    elif magic == 0x20B:  # PE32+
        (image_base,) = struct.unpack_from("<Q", data, opt_off + 24)
        num_rva_off = opt_off + 108
        dd_off = opt_off + 112
    else:
        raise ValueError(f"Unsupported PE Optional Header magic: 0x{magic:x}")

    if num_rva_off + 4 > opt_off + opt_size:
        raise ValueError("Optional Header too small for NumberOfRvaAndSizes")
    (num_rva_and_sizes,) = struct.unpack_from("<I", data, num_rva_off)

    sec_off = opt_off + opt_size
    if sec_off + num_sections * 40 > len(data):
        raise ValueError("Truncated Section Table")

    sections: list[tuple[int, int, int]] = []
    for i in range(num_sections):
        entry_off = sec_off + i * 40
        _, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, entry_off + 8)
        if raw_size > 0 and raw_ptr > 0:
            sections.append((vaddr, raw_size, raw_ptr))

    def rva_to_offset(rva: int) -> int:
        for vaddr, raw_size, raw_ptr in sections:
            if vaddr <= rva < vaddr + raw_size:
                file_off = raw_ptr + (rva - vaddr)
                if file_off < len(data):
                    return file_off
        raise ValueError(f"RVA 0x{rva:x} does not map into any PE section")

    def data_dir(index: int) -> tuple[int, int]:
        if index >= num_rva_and_sizes:
            return (0, 0)
        entry_off = dd_off + index * 8
        if entry_off + 8 > opt_off + opt_size:
            return (0, 0)
        return struct.unpack_from("<II", data, entry_off)

    dlls: list[str] = []

    # DataDirectory[1]: Standard Import Table (20-byte IMAGE_IMPORT_DESCRIPTOR entries)
    import_rva, _ = data_dir(1)
    if import_rva:
        off = rva_to_offset(import_rva)
        while off + 20 <= len(data):
            orig_ft, ts, fwd, name_rva, ft = struct.unpack_from("<5I", data, off)
            if orig_ft == 0 and ts == 0 and fwd == 0 and name_rva == 0 and ft == 0:
                break
            if name_rva:
                dlls.append(_read_c_string(data, rva_to_offset(name_rva)))
            off += 20

    # DataDirectory[13]: Delay-Load Import Table (32-byte ImgDelayDescr entries)
    delay_rva, _ = data_dir(13)
    if delay_rva:
        off = rva_to_offset(delay_rva)
        while off + 32 <= len(data):
            attrs, name_val, phmod, iat, int_rva, biat, uiat, ts = struct.unpack_from(
                "<8I", data, off
            )
            if (
                attrs == 0
                and name_val == 0
                and phmod == 0
                and iat == 0
                and int_rva == 0
                and biat == 0
                and uiat == 0
                and ts == 0
            ):
                break
            if name_val:
                name_rva = name_val if (attrs & 1) else (name_val - image_base)
                dlls.append(_read_c_string(data, rva_to_offset(name_rva)))
            off += 32

    return dlls


def find_forbidden_dlls(dlls: list[str]) -> list[str]:
    return [dll for dll in dlls if FORBIDDEN_DLL_RE.match(pathlib.PureWindowsPath(dll).name)]


def _build_synthetic_pe(
    std_dlls: list[str],
    delay_dlls: list[str] | None = None,
    pe64: bool = True,
) -> bytes:
    """Build a minimal valid PE32/PE32+ image for unit self-tests."""
    delay_dlls = delay_dlls or []
    pe_off = 0x80
    opt_size = 240 if pe64 else 224
    sec_off = pe_off + 4 + 20 + opt_size
    raw_ptr = 0x200
    vaddr = 0x1000
    image_base = 0x140000000 if pe64 else 0x00400000

    rdata = bytearray()

    def append_cstr(text: str) -> int:
        rva = vaddr + len(rdata)
        rdata.extend(text.encode("ascii") + b"\x00")
        return rva

    std_name_rvas = [append_cstr(name) for name in std_dlls]
    delay_name_rvas = [append_cstr(name) for name in delay_dlls]

    while len(rdata) % 4:
        rdata.append(0)

    import_rva = 0
    import_size = 0
    if std_name_rvas:
        import_rva = vaddr + len(rdata)
        for name_rva in std_name_rvas:
            rdata.extend(struct.pack("<5I", 0, 0, 0, name_rva, 0))
        rdata.extend(b"\x00" * 20)
        import_size = (len(std_name_rvas) + 1) * 20

    delay_rva = 0
    delay_size = 0
    if delay_name_rvas:
        delay_rva = vaddr + len(rdata)
        for name_rva in delay_name_rvas:
            # grAttrs=1 means RVA-based descriptor
            rdata.extend(struct.pack("<8I", 1, name_rva, 0, 0, 0, 0, 0, 0))
        rdata.extend(b"\x00" * 32)
        delay_size = (len(delay_name_rvas) + 1) * 32

    header = bytearray(raw_ptr)
    header[0:2] = b"MZ"
    struct.pack_into("<I", header, 0x3C, pe_off)
    header[pe_off : pe_off + 4] = b"PE\x00\x00"
    coff_off = pe_off + 4
    machine = 0x8664 if pe64 else 0x014C
    struct.pack_into("<HHIIIHH", header, coff_off, machine, 1, 0, 0, 0, opt_size, 0x22)

    opt_off = coff_off + 20
    if pe64:
        struct.pack_into("<H", header, opt_off, 0x20B)
        struct.pack_into("<Q", header, opt_off + 24, image_base)
        struct.pack_into("<I", header, opt_off + 108, 16)
        dd_off = opt_off + 112
    else:
        struct.pack_into("<H", header, opt_off, 0x10B)
        struct.pack_into("<I", header, opt_off + 28, image_base)
        struct.pack_into("<I", header, opt_off + 92, 16)
        dd_off = opt_off + 96

    struct.pack_into("<II", header, dd_off + 1 * 8, import_rva, import_size)
    struct.pack_into("<II", header, dd_off + 13 * 8, delay_rva, delay_size)

    header[sec_off : sec_off + 8] = b".rdata\x00\x00"
    struct.pack_into(
        "<IIII", header, sec_off + 8, len(rdata), vaddr, len(rdata), raw_ptr
    )
    return bytes(header + rdata)


def run_self_test() -> int:
    # 1. Clean PE32+ static-CRT binary passes
    clean_pe64 = _build_synthetic_pe(
        ["KERNEL32.dll", "USER32.dll", "SHELL32.dll", "ADVAPI32.dll"], pe64=True
    )
    parsed = parse_pe_imported_dlls(clean_pe64)
    assert parsed == ["KERNEL32.dll", "USER32.dll", "SHELL32.dll", "ADVAPI32.dll"], parsed
    assert find_forbidden_dlls(parsed) == []

    # 2. PE32+ importing VCRUNTIME140.dll fails
    bad_vcruntime = _build_synthetic_pe(
        ["KERNEL32.dll", "VCRUNTIME140.dll", "VCRUNTIME140_1.dll"], pe64=True
    )
    parsed = parse_pe_imported_dlls(bad_vcruntime)
    assert find_forbidden_dlls(parsed) == ["VCRUNTIME140.dll", "VCRUNTIME140_1.dll"]

    # 3. PE32 importing MSVCP140.dll via delay-load fails
    bad_delay = _build_synthetic_pe(
        ["KERNEL32.dll"], delay_dlls=["msvcp140.dll"], pe64=False
    )
    parsed = parse_pe_imported_dlls(bad_delay)
    assert parsed == ["KERNEL32.dll", "msvcp140.dll"], parsed
    assert find_forbidden_dlls(parsed) == ["msvcp140.dll"]

    print("check_windows_pe_imports.py self-test passed (3/3 cases).")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[1] == "--self-test":
        return run_self_test()

    if len(argv) != 2:
        print(
            "Usage: check_windows_pe_imports.py <path-to-exe> | --self-test",
            file=sys.stderr,
        )
        return 2

    exe_path = pathlib.Path(argv[1])
    if not exe_path.is_file():
        print(f"Error: executable not found: {exe_path}", file=sys.stderr)
        return 1

    dlls = parse_pe_imported_dlls(exe_path.read_bytes())
    if not dlls:
        print(
            f"Error: parsed zero imported DLLs from {exe_path}; refusing to pass.",
            file=sys.stderr,
        )
        return 1

    unique_dlls = sorted(set(dlls), key=str.lower)
    print(f"PE imported DLLs for {exe_path} ({len(unique_dlls)}):")
    for dll in unique_dlls:
        print(f"  - {dll}")

    forbidden = sorted(set(find_forbidden_dlls(dlls)), key=str.lower)
    if forbidden:
        print(
            "ERROR: Windows binary dynamically imports MSVC runtime DLL(s): "
            + ", ".join(forbidden)
            + ". Ensure .cargo/config.toml sets +crt-static and RUSTFLAGS is not overriding it.",
            file=sys.stderr,
        )
        return 1

    print("OK: No dynamic MSVC runtime DLL imports (VCRUNTIME*/MSVCP*) found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
