"""
The Defensive Cover website: every match of the open data, any moment, the
model recomputed in the browser (dsv.website).

Adds five stories (the possessions of scripts/13_explorer.py: a goal, a
beaten press, a defense that holds, a press that works, a counter-attack) as
starting points, and writes website/ (open website/index.html) plus
website.zip to share.

Needs the outputs of scripts 06, 12 and 16 (it reuses their cached values,
press grades and held-out critical moments). About 5 minutes.

    py scripts/18_site.py                  # all 20 matches
    py scripts/18_site.py 1925299 1986691  # just these
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsv import defense as DF, website as W  # noqa: E402

DATA_DIR = Path(os.environ.get("DSV_DATA_DIR", ROOT / "data"))
DERIVED = DATA_DIR / "derived"
OUT = ROOT / "website"
FPS = 10.0


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stories():
    """The five story possessions of the explorer, each with the frame to
    open on: the press for the two press stories, otherwise just before the
    moment the chance of a shot peaked."""
    s07 = _load("s07", ROOT / "scripts" / "07_validation.py")
    s13 = _load("s13", ROOT / "scripts" / "13_explorer.py")
    frames, poss = s07.load_frames(), pd.read_csv(DERIVED / "threat_possessions.csv")
    f = DF.shot_frames(frames, poss, FPS)
    picks = s13.pick(poss, pd.read_csv(DERIVED / "press_values.csv"), f)
    out = []
    for pk in picks:
        if pk.get("focus_frame") is not None:
            frame = int(pk["focus_frame"])
        else:
            fp = frames[(frames["match_id"] == pk["match_id"]) & (frames["possession_id"] == pk["possession_id"])]
            fp = fp.assign(p=DF.OPEN_DATA_TWO_PART.predict(DF.add_cover_columns(fp)))
            frame = int(fp.loc[fp["p"].idxmax(), "frame"]) - 6
        out.append(dict(key=pk["key"], title=pk["title"], blurb=pk["blurb"], match_id=int(pk["match_id"]),
                        possession_id=int(pk["possession_id"]), frame=frame))
    return out


def main():
    t0 = time.perf_counter()
    if "--static" in sys.argv:            # after editing dsv/web: refresh pages and scripts, keep the data
        W.build_site(OUT, zip_=True, static_only=True)
        print(f"refreshed {OUT} and {OUT}.zip", flush=True)
        return
    ids = [int(a) for a in sys.argv[1:]] or None
    st = stories()
    if ids:
        st = [s for s in st if s["match_id"] in ids]
    W.build_site(OUT, ids, DATA_DIR, stories=st, zip_=ids is None,
                 log=lambda s: print(f"{s}  [{(time.perf_counter() - t0) / 60:.1f} min]", flush=True))
    print(f"open {OUT / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
