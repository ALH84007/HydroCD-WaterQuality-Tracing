r"""Fig. 1 -- reuse the original figure with outer-left panel letters.

Fig. 1 retains the original content: it is copied from
`writing/fig/Fig1.{png,pdf,svg}` (built by `writing/fig/Fig1.py`, which is the
file of record for its content, panels and data). The source builder aligns
panel letters before export. Keep newer aligned outputs when only this copy
helper is run; rebuild `writing/fig/Fig1.py` to refresh the figure content.
"""
import shutil
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parents[2] / 'writing' / 'fig'
OUT_DIR = Path(__file__).resolve().parents[2] / 'writing' / 'fig_v2'

if __name__ == "__main__":
    for ext in (".png", ".pdf", ".svg"):
        source = FIG_DIR / f"Fig1{ext}"
        target = OUT_DIR / f"Fig1{ext}"
        if not target.exists() or source.stat().st_mtime > target.stat().st_mtime:
            shutil.copyfile(source, target)
    print("Fig1: refreshed from writing/fig/ or retained newer aligned outputs")
