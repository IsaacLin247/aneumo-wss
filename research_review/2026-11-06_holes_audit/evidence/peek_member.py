"""Fetch one deflated member of a ZIP nested (stored) in a remote ZIP and print VTK array names."""
import re
import struct
import sys
import urllib.request
import zlib

url, inner_name, member = sys.argv[1], sys.argv[2], sys.argv[3]
UA = {"User-Agent": "zip-directory-probe"}


def rng(a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", **UA})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def read_cd(base, size):
    t = rng(base + max(0, size - 70000), base + size - 1)
    i = t.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", t[i + 12:i + 20])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        j = t.rfind(b"PK\x06\x06")
        cd_size, cd_off = struct.unpack("<QQ", t[j + 40:j + 56])
    cd = rng(base + cd_off, base + cd_off + cd_size - 1)
    p = 0
    out = {}
    while p < len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p + 10:p + 12])[0]
        csz, usz, nlen, elen, clen = struct.unpack("<IIHHH", cd[p + 20:p + 34])
        lho = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nlen].decode("utf8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q < len(extra):
            hid, hs = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hs // 8), extra[q + 4:q + 4 + hs]))
                if usz == 0xFFFFFFFF:
                    usz = vals.pop(0)
                if csz == 0xFFFFFFFF:
                    csz = vals.pop(0)
                if lho == 0xFFFFFFFF:
                    lho = vals.pop(0)
            q += 4 + hs
        out[name] = (usz, csz, lho, method)
        p += 46 + nlen + elen + clen
    return out


req = urllib.request.Request(url, method="HEAD", headers=UA)
with urllib.request.urlopen(req, timeout=90) as r:
    size = int(r.headers["Content-Length"])
outer = read_cd(0, size)
usz, csz, lho, method = outer[inner_name]
lh = rng(lho, lho + 29)
nlen, elen = struct.unpack("<HH", lh[26:30])
base = lho + 30 + nlen + elen
inner = read_cd(base, csz)
usz2, csz2, lho2, method2 = inner[member]
lh2 = rng(base + lho2, base + lho2 + 29)
nlen2, elen2 = struct.unpack("<HH", lh2[26:30])
start = base + lho2 + 30 + nlen2 + elen2
raw = rng(start, start + csz2 - 1)
data = zlib.decompress(raw, -15) if method2 == 8 else raw
print("member", member, "bytes", len(data))
head = data[:6000].decode("latin1", "replace")
for m in re.finditer(r"<(PointData|CellData|FieldData|Piece)[^>]*>", head):
    print(m.group(0))
for m in re.finditer(r"<DataArray[^>]*>", data.decode("latin1", "replace")):
    print(m.group(0)[:200])
