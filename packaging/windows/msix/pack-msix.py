#!/usr/bin/env python3
"""Pure-stdlib ECMA-376 OPC / MSIX packager for unsigned Microsoft Store uploads.

Usage:
    python3 pack-msix.py <stage_dir> <out_msix>

Matches MakeAppx.exe structural requirements:
- Deterministic PKZIP layout without data descriptors (LfhSize = 30 + len(name_utf8)).
- 64 KiB Z_FULL_FLUSH raw DEFLATE blocks for compressed entries (STORED for .png and 0-byte files).
- AppxBlockMap.xml (SHA-256 block hashes) and [Content_Types].xml (including extensionless overrides).
- ZIP64 EOCD tail (version_made_by = 45) matching AppxSip.dll.
- Built-in post-write self-check including independent per-block decompression verification.
"""

from __future__ import annotations

import base64
import hashlib
import os
import posixpath
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import quoteattr

BLOCK_SIZE = 65_536
LFH_SIGNATURE = 0x0403_4B50
CDH_SIGNATURE = 0x0201_4B50
EOCD_SIGNATURE = 0x0605_4B50
ZIP64_EOCD_SIGNATURE = 0x0606_4B50
ZIP64_EOCD_LOCATOR_SIGNATURE = 0x0706_4B50

ZIP_VERSION_NEEDED_STANDARD = 20
ZIP_VERSION_MADE_BY_ZIP64 = 45
ZIP_FLAG_UTF8 = 0x0800
ZIP_MOD_TIME = 0
ZIP_MOD_DATE = 0x0021
ZIP_METHOD_STORED = 0
ZIP_METHOD_DEFLATED = 8

FOOTPRINT_SKIP = {
    "appxblockmap.xml",
    "[content_types].xml",
    "appxsignature.p7x",
}

CONTENT_TYPE_BY_EXT = {
    "xml": "application/xml",
    "exe": "application/x-msdownload",
    "dll": "application/x-msdownload",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "json": "application/json",
    "conf": "text/plain",
    "txt": "text/plain",
    "rpvnn": "application/octet-stream",
}

OPCODE_UNRESERVED = set(
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~/$!&'()*+,;=:@"
)


@dataclass
class CentralDirRecord:
    name: str
    method: int
    crc32: int
    compressed_size: int
    uncompressed_size: int
    local_header_offset: int


@dataclass
class BlockRecord:
    hash_b64: str
    size: int | None


@dataclass
class FileBlockMap:
    name_win: str
    size: int
    lfh_size: int
    blocks: list[BlockRecord]


def encode_opc_part_name(posix_path: str) -> str:
    clean = "/" + posix_path.replace("\\", "/").lstrip("/")
    raw = clean.encode("utf-8")
    out = bytearray()
    for b in raw:
        if b in OPCODE_UNRESERVED:
            out.append(b)
        else:
            out.extend(f"%{b:02X}".encode("ascii"))
    return out.decode("ascii")


def guess_content_type(ext: str) -> str:
    return CONTENT_TYPE_BY_EXT.get(ext.lower(), "application/octet-stream")


def pack_lfh(method: int, crc32: int, comp_size: int, uncomp_size: int, name_bytes: bytes) -> bytes:
    header = struct.pack(
        "<IHHHHHIIIHH",
        LFH_SIGNATURE,
        ZIP_VERSION_NEEDED_STANDARD,
        ZIP_FLAG_UTF8,
        method,
        ZIP_MOD_TIME,
        ZIP_MOD_DATE,
        crc32,
        comp_size,
        uncomp_size,
        len(name_bytes),
        0,
    )
    return header + name_bytes


def write_entry(
    fh,
    posix_name: str,
    raw: bytes,
    compress: bool,
    record_blocks: bool,
) -> tuple[CentralDirRecord, FileBlockMap | None]:
    if posix_name.lower().endswith(".png") or len(raw) == 0:
        compress = False

    name_bytes = posix_name.encode("utf-8")
    offset = fh.tell()
    if offset > 0xFFFF_FFFF or len(raw) > 0xFFFF_FFFF:
        raise ValueError(f"ZIP32 limit exceeded for entry {posix_name}")

    crc32 = zlib.crc32(raw) & 0xFFFF_FFFF
    blocks: list[BlockRecord] = []

    if compress:
        method = ZIP_METHOD_DEFLATED
        comp = zlib.compressobj(6, zlib.DEFLATED, -15)
        chunks_out: list[bytes] = []
        total = len(raw)
        pos = 0
        while pos < total:
            chunk = raw[pos : pos + BLOCK_SIZE]
            pos += len(chunk)
            is_last = pos >= total
            if is_last:
                cchunk = comp.compress(chunk) + comp.flush(zlib.Z_FINISH)
            else:
                cchunk = comp.compress(chunk) + comp.flush(zlib.Z_FULL_FLUSH)
            if len(cchunk) == 0:
                raise RuntimeError(f"Empty compressed block produced for {posix_name}")
            chunks_out.append(cchunk)
            if record_blocks:
                digest = base64.b64encode(hashlib.sha256(chunk).digest()).decode("ascii")
                blocks.append(BlockRecord(hash_b64=digest, size=len(cchunk)))
        payload = b"".join(chunks_out)
        if len(payload) != sum(len(c) for c in chunks_out):
            raise RuntimeError(f"Compressed block length mismatch for {posix_name}")
    else:
        method = ZIP_METHOD_STORED
        payload = raw
        if record_blocks:
            for pos in range(0, len(raw), BLOCK_SIZE):
                chunk = raw[pos : pos + BLOCK_SIZE]
                digest = base64.b64encode(hashlib.sha256(chunk).digest()).decode("ascii")
                blocks.append(BlockRecord(hash_b64=digest, size=None))

    if len(payload) > 0xFFFF_FFFF:
        raise ValueError(f"ZIP32 compressed size limit exceeded for entry {posix_name}")

    lfh = pack_lfh(method, crc32, len(payload), len(raw), name_bytes)
    fh.write(lfh)
    fh.write(payload)

    cdr = CentralDirRecord(
        name=posix_name,
        method=method,
        crc32=crc32,
        compressed_size=len(payload),
        uncompressed_size=len(raw),
        local_header_offset=offset,
    )
    fmap = None
    if record_blocks:
        fmap = FileBlockMap(
            name_win=posix_name.replace("/", "\\"),
            size=len(raw),
            lfh_size=30 + len(name_bytes),
            blocks=blocks,
        )
    return cdr, fmap


def build_block_map_xml(file_maps: list[FileBlockMap]) -> bytes:
    lines = [
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
        '<BlockMap xmlns="http://schemas.microsoft.com/appx/2010/blockmap" '
        'HashMethod="http://www.w3.org/2001/04/xmlenc#sha256">',
    ]
    for fm in file_maps:
        lines.append(
            f'  <File Name={quoteattr(fm.name_win)} Size="{fm.size}" LfhSize="{fm.lfh_size}">'
        )
        for blk in fm.blocks:
            if blk.size is None:
                lines.append(f'    <Block Hash={quoteattr(blk.hash_b64)} />')
            else:
                lines.append(f'    <Block Hash={quoteattr(blk.hash_b64)} Size="{blk.size}" />')
        lines.append("  </File>")
    lines.append("</BlockMap>")
    return ("\n".join(lines) + "\n").encode("utf-8")


def build_content_types_xml(all_posix_names: list[str]) -> bytes:
    exts: dict[str, str] = {}
    overrides: dict[str, tuple[str, str]] = {
        "/appxmanifest.xml": ("/AppxManifest.xml", "application/vnd.ms-appx.manifest+xml"),
        "/appxblockmap.xml": ("/AppxBlockMap.xml", "application/vnd.ms-appx.blockmap+xml"),
    }

    for name in all_posix_names:
        base = posixpath.basename(name)
        dot = base.rfind(".")
        if dot > 0 and dot < len(base) - 1:
            ext = base[dot + 1 :].lower()
            exts.setdefault(ext, guess_content_type(ext))
        else:
            part = encode_opc_part_name(name)
            overrides.setdefault(part.lower(), (part, "application/octet-stream"))

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
    ]
    for ext in sorted(exts):
        lines.append(
            f"  <Default Extension={quoteattr(ext)} ContentType={quoteattr(exts[ext])} />"
        )
    for key in sorted(overrides):
        part_name, ctype = overrides[key]
        lines.append(
            f"  <Override PartName={quoteattr(part_name)} ContentType={quoteattr(ctype)} />"
        )
    lines.append("</Types>")
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_central_dir_and_zip64_tail(fh, records: list[CentralDirRecord]) -> None:
    cd_start = fh.tell()
    for rec in records:
        name_bytes = rec.name.encode("utf-8")
        hdr = struct.pack(
            "<IHHHHHHIIIHHHHHII",
            CDH_SIGNATURE,
            ZIP_VERSION_MADE_BY_ZIP64,
            ZIP_VERSION_NEEDED_STANDARD,
            ZIP_FLAG_UTF8,
            rec.method,
            ZIP_MOD_TIME,
            ZIP_MOD_DATE,
            rec.crc32,
            rec.compressed_size,
            rec.uncompressed_size,
            len(name_bytes),
            0,
            0,
            0,
            0,
            0,
            rec.local_header_offset,
        )
        fh.write(hdr)
        fh.write(name_bytes)

    cd_end = fh.tell()
    cd_size = cd_end - cd_start
    count = len(records)

    # 56-byte ZIP64 EOCD Record (record size = 44 bytes after signature + size field).
    zip64_eocd = struct.pack(
        "<IQHHIIQQQQ",
        ZIP64_EOCD_SIGNATURE,
        44,
        ZIP_VERSION_MADE_BY_ZIP64,
        ZIP_VERSION_MADE_BY_ZIP64,
        0,
        0,
        count,
        count,
        cd_size,
        cd_start,
    )
    # 20-byte ZIP64 EOCD Locator.
    zip64_locator = struct.pack(
        "<IIQI",
        ZIP64_EOCD_LOCATOR_SIGNATURE,
        0,
        cd_end,
        1,
    )
    # 22-byte sentinel EOCD.
    eocd = struct.pack(
        "<IHHHHIIH",
        EOCD_SIGNATURE,
        0,
        0,
        0xFFFF,
        0xFFFF,
        0xFFFF_FFFF,
        0xFFFF_FFFF,
        0,
    )
    fh.write(zip64_eocd)
    fh.write(zip64_locator)
    fh.write(eocd)


def self_check(out_path: Path) -> None:
    with zipfile.ZipFile(out_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP integrity check failed on {bad}")

        manifest_xml = zf.read("AppxManifest.xml")
        blockmap_xml = zf.read("AppxBlockMap.xml")
        ct_xml = zf.read("[Content_Types].xml")

        ET.fromstring(manifest_xml)
        bm_root = ET.fromstring(blockmap_xml)
        ET.fromstring(ct_xml)

        ns = {"bm": "http://schemas.microsoft.com/appx/2010/blockmap"}
        with out_path.open("rb") as raw_fh:
            for file_el in bm_root.findall("bm:File", ns):
                win_name = file_el.attrib["Name"]
                posix_name = win_name.replace("\\", "/")
                want_size = int(file_el.attrib["Size"])
                want_lfh = int(file_el.attrib["LfhSize"])
                info = zf.getinfo(posix_name)
                if info.file_size != want_size:
                    raise RuntimeError(f"BlockMap Size mismatch for {posix_name}")
                actual_lfh = 30 + len(posix_name.encode("utf-8"))
                if actual_lfh != want_lfh:
                    raise RuntimeError(f"BlockMap LfhSize mismatch for {posix_name}")

                data = zf.read(posix_name)
                block_els = file_el.findall("bm:Block", ns)
                if want_size == 0:
                    if block_els:
                        raise RuntimeError(f"0-byte file {posix_name} must have 0 blocks")
                    continue

                raw_fh.seek(info.header_offset + actual_lfh)
                for idx, blk_el in enumerate(block_els):
                    want_hash = blk_el.attrib["Hash"]
                    chunk = data[idx * BLOCK_SIZE : (idx + 1) * BLOCK_SIZE]
                    got_hash = base64.b64encode(hashlib.sha256(chunk).digest()).decode("ascii")
                    if got_hash != want_hash:
                        raise RuntimeError(
                            f"BlockMap SHA-256 mismatch for {posix_name} block {idx}"
                        )
                    if "Size" in blk_el.attrib:
                        csize = int(blk_el.attrib["Size"])
                        cbytes = raw_fh.read(csize)
                        if len(cbytes) != csize:
                            raise RuntimeError(
                                f"Truncated compressed block for {posix_name} block {idx}"
                            )
                        decomp = zlib.decompressobj(-15)
                        out_chunk = decomp.decompress(cbytes) + decomp.flush()
                        if out_chunk != chunk:
                            raise RuntimeError(
                                f"Random-access inflate mismatch for {posix_name} block {idx}"
                            )
                    else:
                        sbytes = raw_fh.read(len(chunk))
                        if sbytes != chunk:
                            raise RuntimeError(
                                f"Stored block mismatch for {posix_name} block {idx}"
                            )


def pack_msix(stage_dir: Path, out_path: Path) -> None:
    if not stage_dir.is_dir():
        raise SystemExit(f"Stage directory does not exist: {stage_dir}")

    payload_files: list[tuple[str, Path]] = []
    manifest_entry: tuple[str, Path] | None = None
    for root, dirs, files in os.walk(stage_dir):
        dirs.sort()
        files.sort()
        for fname in files:
            full = Path(root) / fname
            rel = full.relative_to(stage_dir).as_posix()
            if rel.lower() in FOOTPRINT_SKIP:
                continue
            if rel.lower() == "appxmanifest.xml":
                manifest_entry = ("AppxManifest.xml", full)
            else:
                payload_files.append((rel, full))

    if manifest_entry is None:
        raise SystemExit(f"Missing AppxManifest.xml in {stage_dir}")

    payload_files.sort(key=lambda pair: pair[0])
    payload_files.append(manifest_entry)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    records: list[CentralDirRecord] = []
    file_maps: list[FileBlockMap] = []
    with tmp_path.open("wb") as fh:
        for rel, full in payload_files:
            cdr, fmap = write_entry(fh, rel, full.read_bytes(), compress=True, record_blocks=True)
            records.append(cdr)
            assert fmap is not None
            file_maps.append(fmap)

        block_map_xml = build_block_map_xml(file_maps)
        bm_cdr, _ = write_entry(
            fh, "AppxBlockMap.xml", block_map_xml, compress=True, record_blocks=False
        )
        records.append(bm_cdr)

        all_names = [r.name for r in records] + ["[Content_Types].xml"]
        content_types_xml = build_content_types_xml(all_names)
        ct_cdr, _ = write_entry(
            fh, "[Content_Types].xml", content_types_xml, compress=True, record_blocks=False
        )
        records.append(ct_cdr)

        write_central_dir_and_zip64_tail(fh, records)

    self_check(tmp_path)
    tmp_path.replace(out_path)
    print(f"Packed and verified {out_path} ({len(records)} entries, {out_path.stat().st_size} bytes)")


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"Usage: {argv[0]} <stage_dir> <out_msix>", file=sys.stderr)
        return 2
    pack_msix(Path(argv[1]), Path(argv[2]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
