"""One module per channel family. Each defines

    build(tune, generator, probe, target, *, accuracy=1e-3) -> Channel | None

returning None when GENIE produces nothing for that probe and target, and
raising genie_diff_scanner.tunes.Unsupported when the tune selects a model or
configuration the module does not implement.
"""
