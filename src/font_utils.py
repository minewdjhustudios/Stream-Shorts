"""
Finds out what font family name the bundled .ttf/.otf REALLY has, so the ASS
caption style asks for a font libass can actually match. The old build
asked for "Montserrat ExtraBold" by name and silently got a substitute font
whenever that name did not match the installed file.
"""
import os
import sys
import glob
import struct

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'config')))
import settings


def _read_name_table(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] == b"ttcf":
        offset = struct.unpack(">I", data[12:16])[0]
    else:
        offset = 0
    num_tables = struct.unpack(">H", data[offset + 4: offset + 6])[0]
    name_off = None
    for i in range(num_tables):
        rec = data[offset + 12 + i * 16: offset + 28 + i * 16]
        if rec[:4] == b"name":
            name_off = struct.unpack(">I", rec[8:12])[0]
            break
    if name_off is None:
        return {}
    count, str_off = struct.unpack(">HH", data[name_off + 2: name_off + 6])
    names = {}
    for i in range(count):
        plat, enc, lang, nid, length, off = struct.unpack(">HHHHHH", data[name_off + 6 + i * 12: name_off + 18 + i * 12])
        raw = data[name_off + str_off + off: name_off + str_off + off + length]
        try:
            text = raw.decode("utf-16-be") if plat in (0, 3) else raw.decode("latin-1")
        except UnicodeDecodeError:
            continue
        if nid not in names or plat == 3:
            names[nid] = text
    return names


def list_fonts():
    out = []
    for path in glob.glob(os.path.join(settings.FONTS_DIR, "*.ttf")) + glob.glob(os.path.join(settings.FONTS_DIR, "*.otf")):
        try:
            names = _read_name_table(path)
            out.append({"path": path, "family": names.get(1) or os.path.splitext(os.path.basename(path))[0],
                        "full": names.get(4, "")})
        except Exception:
            continue
    return out


def resolve_caption_font():
    """Returns (family_name_for_ASS, found_in_fonts_dir: bool)."""
    wanted = settings.SUBTITLE_STYLE["font_name"].lower()
    fonts = list_fonts()
    for f in fonts:
        if f["family"].lower() == wanted or f["full"].lower() == wanted:
            return f["family"], True
    for key in ("extrabold", "black", "bold"):
        for f in fonts:
            if key in (f["family"] + " " + f["full"]).lower() or key in os.path.basename(f["path"]).lower():
                return f["family"], True
    if fonts:
        return fonts[0]["family"], True
    return "Arial", False
