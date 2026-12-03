"""Where the pinned GENIE configuration and data trees live.

The tune interface reads GENIE's XML configuration and a few data files
(PDF grids, RES scaling factors, the particle table, MEC/QE tables). The
reference tree is a GENIE checkout at a pinned commit; any copy of its
``config/`` and ``data/`` directories works.

Lookup order, per tree:

1. ``DIFF_XSEC_GENIE_CONFIG`` or ``DIFF_XSEC_GENIE_DATA``, the directory itself;
2. ``DIFF_XSEC_GENIE_ROOT``, a directory holding ``config/`` and ``data/``;
3. ``genie-ref/`` at the top of this checkout, where the data bundle of
   ``scripts/make_data_bundle.sh`` unpacks (ignored by git);
4. the development machine's checkout, ``/Users/pbarham/opt/genie-dev``.

``$GENIE`` is deliberately not consulted: on shared clusters it usually
points at a different GENIE release, whose XML would silently change the
physics.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_GENIE_ROOT = Path("/Users/pbarham/opt/genie-dev")
CHECKOUT_GENIE_ROOT = Path(__file__).resolve().parents[2] / "genie-ref"


def _root():
    explicit = os.environ.get("DIFF_XSEC_GENIE_ROOT")
    if explicit:
        return Path(explicit)
    if (CHECKOUT_GENIE_ROOT / "config").is_dir():
        return CHECKOUT_GENIE_ROOT
    return DEFAULT_GENIE_ROOT


def genie_config_root():
    """GENIE ``config/`` directory."""
    explicit = os.environ.get("DIFF_XSEC_GENIE_CONFIG")
    return Path(explicit) if explicit else _root() / "config"


def genie_data_root():
    """GENIE ``data/`` directory."""
    explicit = os.environ.get("DIFF_XSEC_GENIE_DATA")
    return Path(explicit) if explicit else _root() / "data"
