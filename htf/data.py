"""Access to the processed DFL/Metrica windows, which live in the sibling data-pipeline repo.

    from htf.data import SoccerWindows, make_loader, carry_over_batches, edge_features
    train = SoccerWindows(split="train", augment=True)

The data root defaults to ../data-pipeline/exploratory-data-analysis/dfl_metrica (repos cloned
side by side); set HTF_DATA_ROOT to override. Nothing is copied: the loader code and .npz files
stay in data-pipeline, so fixes there apply here immediately.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parents[2] / "data-pipeline" / "exploratory-data-analysis" / "dfl_metrica"
DATA_ROOT = Path(os.environ.get("HTF_DATA_ROOT", _DEFAULT)).expanduser().resolve()

if not (DATA_ROOT / "meta.json").exists():
    raise FileNotFoundError(
        f"No processed data at {DATA_ROOT}. Clone data-pipeline next to tactical-models, "
        "or set HTF_DATA_ROOT to the folder holding meta.json and the .npz files."
    )
# The loader code lives next to the v1 data. A data-only folder (e.g. dataset-expansion/v2)
# uses that copy; a Colab bundle ships soccer_dataset.py next to its data.
CODE_ROOT = DATA_ROOT if (DATA_ROOT / "soccer_dataset.py").exists() else _DEFAULT
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import soccer_dataset as _sd  # noqa: E402

N_AGENTS, T_OBS, T_PRED, BALL = _sd.N, _sd.T_OBS, _sd.T_PRED, _sd.BALL
NODE_FEATURES, CONTEXT_FEATURES = _sd.NODE_FEATURES, _sd.CONTEXT_FEATURES
EVENT_TYPES, ROLES = _sd.EVENT_TYPES, _sd.ROLES
make_loader, carry_over_batches, edge_features, collate = (
    _sd.make_loader, _sd.carry_over_batches, _sd.edge_features, _sd.collate)


def SoccerWindows(root=None, split="train", **kw):
    """`soccer_dataset.SoccerWindows` with the data root filled in."""
    return _sd.SoccerWindows(root or DATA_ROOT, split, **kw)
