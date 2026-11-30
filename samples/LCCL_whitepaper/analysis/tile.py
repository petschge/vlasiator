#!/usr/bin/env python3
"""Tile panel images row by row into one figure (the overview figures of the white paper).

  tile.py OUT.png --cols N IN1.png IN2.png ...

Panels of different size are centred in cells of the largest size on white. A missing input stops the script
(exit 1) instead of leaving a gap.
"""
import argparse, os, sys
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out")
    p.add_argument("--cols", type=int, required=True)
    p.add_argument("inputs", nargs="+")
    a = p.parse_args()
    missing = [f for f in a.inputs if not os.path.isfile(f)]
    if missing:
        sys.exit("missing panels: " + " ".join(missing))
    ims = [Image.open(f).convert("RGB") for f in a.inputs]
    w = max(i.width for i in ims); h = max(i.height for i in ims)
    rows = -(-len(ims) // a.cols)
    out = Image.new("RGB", (a.cols * w, rows * h), "white")
    for n, im in enumerate(ims):
        r, c = divmod(n, a.cols)
        out.paste(im, (c * w + (w - im.width) // 2, r * h + (h - im.height) // 2))
    out.save(a.out)
    print(f"{a.out}: {rows} x {a.cols} panels of {w} x {h}")


if __name__ == "__main__":
    main()
