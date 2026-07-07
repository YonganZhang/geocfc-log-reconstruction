"""Deprecated Fig4 data builder.

The corrected Fig4 no longer fabricates or reconstructs baseline depth curves
from legacy prediction files. Use fig4_recon_curves.py instead; it reads the
confirmed GeoCfC per-depth table from results/_final_confirmed_20260705/.
"""
from pathlib import Path
import runpy


if __name__ == "__main__":
    script = Path(__file__).resolve().parent / "fig4_recon_curves.py"
    runpy.run_path(str(script), run_name="__main__")
