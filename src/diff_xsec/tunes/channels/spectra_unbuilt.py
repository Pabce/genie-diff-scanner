"""Channels whose lepton spectrum cannot be built, each with the reason.

A channel without a spectrum must never read as zero (docs/SPECTRA.md): it
gets a ``spectrum`` that raises ``Unsupported`` with the reason, which is also
in the channel's notes. Every generator of the mainstream neutrino tunes has a
spectrum now, so ``REASONS`` is empty; ``mark`` remains for a channel whose
builder could not make one (a missing PDF grid, a nuclear model the fold does
not cover) and says why in a "No spectrum: ..." note.
"""
from __future__ import annotations

import dataclasses

from ..api import Unsupported

REASONS = {}          # generator -> reason, for generators that have no spectrum at all


def mark(channel):
    """The channel with a spectrum that raises Unsupported, if it has neither a spectrum nor bins."""
    if channel is None or channel.spectrum is not None or channel.spectrum_bins is not None:
        return channel
    stated = [note[len("No spectrum: "):].rstrip(".") for note in channel.notes if note.startswith("No spectrum: ")]
    reason = stated[-1] if stated else REASONS.get(channel.name, "not built")
    message = f"{channel.name} ({channel.algorithm}) has no lepton spectrum: {reason}"

    def spectrum(parameters, energy, eprime, cosine):
        raise Unsupported(message)

    notes = tuple(channel.notes) if stated else tuple(channel.notes) + (f"No spectrum: {reason}.",)
    return dataclasses.replace(channel, spectrum=spectrum, notes=notes)
