"""Disambiguate GENIE's literal WeakMix from additive current mixtures."""
from .contracts import Current

NATIVE_WEAK_MIX = 'Weak[CC+NC+interference]'


def is_native_weak_mix(interaction):
    return (interaction.current == Current.MIXED
            and interaction.native_channel == NATIVE_WEAK_MIX)
