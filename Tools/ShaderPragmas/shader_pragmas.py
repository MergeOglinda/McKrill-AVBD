#!/usr/bin/env python3
"""Turns '#pragma use_dxc' and '#pragma enable_d3d11_debug_symbols' on or off in all shaders of the package.

See README.md in this folder.
"""
import argparse
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "Packages" / "com.mckrill.avbd"
DEFAULT_DXC_APIS = "d3d12"  # DXC does not work with D3D11, and Unity calls it experimental on Vulkan and Metal
DXC = "use_dxc"
DEBUG = "enable_d3d11_debug_symbols"
BOM = b"\xef\xbb\xbf"

PRAGMA_LINE = re.compile(r"^[ \t]*#pragma[ \t]+(%s|%s)(?![\w])[^\n]*\n" % (DXC, DEBUG), re.M)
FIRST_KERNEL = re.compile(r"^[ \t]*#pragma[ \t]+kernel\b", re.M)
PROGRAM_START = re.compile(r"^[ \t]*(?:HLSLPROGRAM|CGPROGRAM)[ \t\r]*\n", re.M)


def read_state(text):
    """Returns {pragma name: [the lines that are there]}."""
    state = {DXC: [], DEBUG: []}
    for match in PRAGMA_LINE.finditer(text):
        state[match.group(1)].append(match.group(0).strip())
    return state


def insert_points(path, text):
    """Returns (position, indentation) for each place where the pragmas go."""
    if path.suffix == ".compute":
        match = FIRST_KERNEL.search(text)
        return [(match.start(), "")] if match else []
    points = []
    for match in PROGRAM_START.finditer(text):
        indent = re.compile(r"\s*?\n?([ \t]*)(?=\S)").match(text, match.end())
        points.append((match.end(), indent.group(1) if indent else ""))
    return points


def rewrite(path, text, dxc, debug, apis):
    """Returns the text with the pragmas set. dxc and debug are True, False or None (keep)."""
    old = read_state(text)
    lines = []
    if dxc is None:
        lines += old[DXC][:1]
    elif dxc:
        lines.append(" ".join(["#pragma", DXC] + apis))
    if debug is None:
        lines += old[DEBUG][:1]
    elif debug:
        lines.append("#pragma " + DEBUG)

    newline = "\r\n" if "\r\n" in text else "\n"
    text = PRAGMA_LINE.sub("", text)
    points = insert_points(path, text)
    if not points:
        raise ValueError("no '#pragma kernel', HLSLPROGRAM or CGPROGRAM line")
    for position, indent in reversed(points):
        block = "".join(indent + line + newline for line in lines)
        text = text[:position] + block + text[position:]
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog="Without --dxc and --debug the script only shows the current state.")
    parser.add_argument("--dxc", choices=["on", "off"], help="set '#pragma use_dxc'")
    parser.add_argument("--debug", choices=["on", "off"], help="set '#pragma enable_d3d11_debug_symbols'")
    parser.add_argument("--apis", default=DEFAULT_DXC_APIS,
                        help="graphics APIs for use_dxc, separated by commas, or 'all' for no list (default: %(default)s)")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="folder with the shaders (default: the package)")
    args = parser.parse_args(argv)

    paths = sorted(p for p in args.root.rglob("*") if p.suffix in (".compute", ".shader") and p.is_file())
    if not paths:
        print("No shaders found in %s" % args.root, file=sys.stderr)
        return 1
    apis = [] if args.apis == "all" else [a.strip() for a in args.apis.split(",") if a.strip()]
    on_off = {"on": True, "off": False, None: None}
    dxc, debug = on_off[args.dxc], on_off[args.debug]
    changing = dxc is not None or debug is not None

    changed, failed = 0, 0
    for path in paths:
        raw = path.read_bytes()
        bom = BOM if raw.startswith(BOM) else b""
        text = raw[len(bom):].decode("utf-8")
        name = path.relative_to(args.root).as_posix()
        if changing:
            try:
                new = rewrite(path, text, dxc, debug, apis)
            except ValueError as error:
                print("%s: %s" % (name, error), file=sys.stderr)
                failed += 1
                continue
            if new != text:
                path.write_bytes(bom + new.encode("utf-8"))
                changed += 1
                text = new
        state = read_state(text)
        found = sorted(set(state[DXC] + state[DEBUG]))
        print("%-45s %s" % (name, ", ".join(line.replace("#pragma ", "") for line in found) or "-"))
    if changing:
        print("%d of %d files changed." % (changed, len(paths)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
