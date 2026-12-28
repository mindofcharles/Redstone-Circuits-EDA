"""Zero-dependency Minecraft Java Edition Big-Endian NBT binary encoder and decoder."""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from typing import Any

TAG_END = 0
TAG_BYTE = 1
TAG_SHORT = 2
TAG_INT = 3
TAG_LONG = 4
TAG_FLOAT = 5
TAG_DOUBLE = 6
TAG_BYTE_ARRAY = 7
TAG_STRING = 8
TAG_LIST = 9
TAG_COMPOUND = 10
TAG_INT_ARRAY = 11
TAG_LONG_ARRAY = 12


@dataclass(frozen=True)
class NbtByte:
    value: int


@dataclass(frozen=True)
class NbtShort:
    value: int


@dataclass(frozen=True)
class NbtInt:
    value: int


@dataclass(frozen=True)
class NbtLong:
    value: int


@dataclass(frozen=True)
class NbtFloat:
    value: float


@dataclass(frozen=True)
class NbtDouble:
    value: float


@dataclass(frozen=True)
class NbtByteArray:
    value: bytes


@dataclass(frozen=True)
class NbtString:
    value: str


@dataclass(frozen=True)
class NbtList:
    element_type: int
    items: tuple[Any, ...]

    def __init__(self, element_type: int, items: list[Any] | tuple[Any, ...] = ()) -> None:
        object.__setattr__(self, "element_type", element_type)
        object.__setattr__(self, "items", tuple(items))


@dataclass(frozen=True)
class NbtCompound:
    entries: dict[str, Any]


@dataclass(frozen=True)
class NbtIntArray:
    value: tuple[int, ...]

    def __init__(self, values: list[int] | tuple[int, ...] = ()) -> None:
        object.__setattr__(self, "value", tuple(values))


@dataclass(frozen=True)
class NbtLongArray:
    value: tuple[int, ...]

    def __init__(self, values: list[int] | tuple[int, ...] = ()) -> None:
        object.__setattr__(self, "value", tuple(values))


_PACK_B = struct.Struct(">b").pack
_PACK_H = struct.Struct(">h").pack
_PACK_I = struct.Struct(">i").pack
_PACK_Q = struct.Struct(">q").pack
_PACK_F = struct.Struct(">f").pack
_PACK_D = struct.Struct(">d").pack
_PACK_UH = struct.Struct(">H").pack


def _tag_id(node: Any) -> int:
    if isinstance(node, NbtByte):
        return TAG_BYTE
    if isinstance(node, NbtShort):
        return TAG_SHORT
    if isinstance(node, NbtInt):
        return TAG_INT
    if isinstance(node, NbtLong):
        return TAG_LONG
    if isinstance(node, NbtFloat):
        return TAG_FLOAT
    if isinstance(node, NbtDouble):
        return TAG_DOUBLE
    if isinstance(node, NbtByteArray):
        return TAG_BYTE_ARRAY
    if isinstance(node, NbtString):
        return TAG_STRING
    if isinstance(node, NbtList):
        return TAG_LIST
    if isinstance(node, NbtCompound):
        return TAG_COMPOUND
    if isinstance(node, NbtIntArray):
        return TAG_INT_ARRAY
    if isinstance(node, NbtLongArray):
        return TAG_LONG_ARRAY
    raise TypeError(f"Unsupported NBT node type: {type(node).__name__}")


def _write_str(out: bytearray, text: str) -> None:
    raw = text.encode("utf-8")
    out.extend(_PACK_UH(len(raw)))
    out.extend(raw)


def _write_payload(out: bytearray, node: Any) -> None:
    if isinstance(node, NbtByte):
        out.extend(_PACK_B(node.value))
    elif isinstance(node, NbtShort):
        out.extend(_PACK_H(node.value))
    elif isinstance(node, NbtInt):
        out.extend(_PACK_I(node.value))
    elif isinstance(node, NbtLong):
        out.extend(_PACK_Q(node.value))
    elif isinstance(node, NbtFloat):
        out.extend(_PACK_F(node.value))
    elif isinstance(node, NbtDouble):
        out.extend(_PACK_D(node.value))
    elif isinstance(node, NbtByteArray):
        out.extend(_PACK_I(len(node.value)))
        out.extend(node.value)
    elif isinstance(node, NbtString):
        _write_str(out, node.value)
    elif isinstance(node, NbtList):
        items = node.items
        elem_type = node.element_type if items else TAG_END
        out.append(elem_type)
        out.extend(_PACK_I(len(items)))
        for item in items:
            if _tag_id(item) != elem_type:
                raise TypeError(
                    f"NbtList expected tag {elem_type}, got {_tag_id(item)}"
                )
            _write_payload(out, item)
    elif isinstance(node, NbtCompound):
        for key, val in node.entries.items():
            out.append(_tag_id(val))
            _write_str(out, key)
            _write_payload(out, val)
        out.append(TAG_END)
    elif isinstance(node, NbtIntArray):
        vals = node.value
        out.extend(_PACK_I(len(vals)))
        if vals:
            out.extend(struct.pack(f">{len(vals)}i", *vals))
    elif isinstance(node, NbtLongArray):
        vals = node.value
        out.extend(_PACK_I(len(vals)))
        if vals:
            out.extend(struct.pack(f">{len(vals)}q", *vals))
    else:
        raise TypeError(f"Unsupported NBT node type: {type(node).__name__}")


def encode_nbt(root: NbtCompound, *, root_name: str = "") -> bytes:
    """Serialize an NbtCompound into raw uncompressed Java Edition NBT bytes."""
    out = bytearray()
    out.append(TAG_COMPOUND)
    _write_str(out, root_name)
    _write_payload(out, root)
    return bytes(out)


def encode_nbt_gzip(root: NbtCompound, *, root_name: str = "") -> bytes:
    """Serialize an NbtCompound into gzip-compressed NBT bytes (e.g. ``level.dat``)."""
    return gzip.compress(encode_nbt(root, root_name=root_name), compresslevel=6)


class _NbtReader:
    def __init__(self, data: bytes) -> None:
        self.mv = memoryview(data)
        self.off = 0

    def read_fmt(self, fmt: str) -> Any:
        st = struct.Struct(fmt)
        vals = st.unpack_from(self.mv, self.off)
        self.off += st.size
        return vals[0] if len(vals) == 1 else vals

    def read_str(self) -> str:
        length = self.read_fmt(">H")
        raw = bytes(self.mv[self.off : self.off + length])
        self.off += length
        return raw.decode("utf-8")

    def read_payload(self, tag: int) -> Any:
        if tag == TAG_BYTE:
            return NbtByte(self.read_fmt(">b"))
        if tag == TAG_SHORT:
            return NbtShort(self.read_fmt(">h"))
        if tag == TAG_INT:
            return NbtInt(self.read_fmt(">i"))
        if tag == TAG_LONG:
            return NbtLong(self.read_fmt(">q"))
        if tag == TAG_FLOAT:
            return NbtFloat(self.read_fmt(">f"))
        if tag == TAG_DOUBLE:
            return NbtDouble(self.read_fmt(">d"))
        if tag == TAG_BYTE_ARRAY:
            n = self.read_fmt(">i")
            raw = bytes(self.mv[self.off : self.off + n])
            self.off += n
            return NbtByteArray(raw)
        if tag == TAG_STRING:
            return NbtString(self.read_str())
        if tag == TAG_LIST:
            elem_tag = self.read_fmt(">B")
            n = self.read_fmt(">i")
            items = [self.read_payload(elem_tag) for _ in range(n)]
            return NbtList(elem_tag, items)
        if tag == TAG_COMPOUND:
            entries: dict[str, Any] = {}
            while True:
                sub_tag = self.read_fmt(">B")
                if sub_tag == TAG_END:
                    break
                name = self.read_str()
                entries[name] = self.read_payload(sub_tag)
            return NbtCompound(entries)
        if tag == TAG_INT_ARRAY:
            n = self.read_fmt(">i")
            vals = struct.unpack_from(f">{n}i", self.mv, self.off) if n > 0 else ()
            self.off += 4 * n
            return NbtIntArray(vals)
        if tag == TAG_LONG_ARRAY:
            n = self.read_fmt(">i")
            vals = struct.unpack_from(f">{n}q", self.mv, self.off) if n > 0 else ()
            self.off += 8 * n
            return NbtLongArray(vals)
        raise ValueError(f"Unknown NBT tag id: {tag}")


def decode_nbt(data: bytes) -> tuple[str, NbtCompound]:
    """Decode uncompressed Java Edition NBT bytes into ``(root_name, NbtCompound)``."""
    reader = _NbtReader(data)
    root_tag = reader.read_fmt(">B")
    if root_tag != TAG_COMPOUND:
        raise ValueError(f"Expected root TAG_COMPOUND (10), got {root_tag}")
    root_name = reader.read_str()
    compound = reader.read_payload(TAG_COMPOUND)
    return root_name, compound


def decode_nbt_gzip(data: bytes) -> tuple[str, NbtCompound]:
    """Decode gzip-compressed Java Edition NBT bytes."""
    return decode_nbt(gzip.decompress(data))


__all__ = [
    "NbtByte",
    "NbtByteArray",
    "NbtCompound",
    "NbtDouble",
    "NbtFloat",
    "NbtInt",
    "NbtIntArray",
    "NbtList",
    "NbtLong",
    "NbtLongArray",
    "NbtShort",
    "NbtString",
    "TAG_BYTE",
    "TAG_BYTE_ARRAY",
    "TAG_COMPOUND",
    "TAG_DOUBLE",
    "TAG_END",
    "TAG_FLOAT",
    "TAG_INT",
    "TAG_INT_ARRAY",
    "TAG_LIST",
    "TAG_LONG",
    "TAG_LONG_ARRAY",
    "TAG_SHORT",
    "TAG_STRING",
    "decode_nbt",
    "decode_nbt_gzip",
    "encode_nbt",
    "encode_nbt_gzip",
]
