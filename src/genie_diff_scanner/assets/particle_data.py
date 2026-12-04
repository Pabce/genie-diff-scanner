"""Immutable inclusive particle properties from an explicit ROOT PDG table.

Reference: ROOT 6.40 TDatabasePDG::ReadPDGTableImpl and AddAntiParticle.
Only properties used by inclusive calculations are exposed. Decay channels are
validated and skipped; no event-decay implementation or data are distributed.
GENIE XML-dependent dark-sector additions must be supplied as live model inputs,
not silently captured from a process-global particle database.
"""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from types import MappingProxyType


@dataclass(frozen=True)
class Particle:
    pdg: int
    name: str
    mass: float
    width: float
    charge3: int
    stable: bool
    category: str
    tracking_code: int


def read_bytes(payload, *, expected_sha256):
    """Read one table in a fresh context; masses/widths are in GeV.

    Duplicate codes follow ROOT's first-definition policy. Missing antiparticle
    parents and malformed or truncated records raise, rather than consult an
    ambient fallback table. The result has no mutable backing exposed to callers.
    """
    if not isinstance(payload, bytes):
        raise TypeError('PDG table must be immutable bytes')
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError('PDG asset hash mismatch')
    lines = iter((n, line.split()) for n, line in enumerate(payload.decode('utf-8').splitlines(), 1)
                 if line.strip() and not line.lstrip().startswith('#'))
    particles = {}
    try:
        for number, fields in lines:
            int(fields[0])
            name, pdg = fields[1], int(fields[2])
            int(fields[3])
            if pdg < 0:
                parent = particles.get(-pdg)
                if parent is None:
                    raise ValueError('Antiparticle parent is missing')
                particle = Particle(pdg, name, parent.mass, parent.width,
                                    -parent.charge3, parent.stable, parent.category,
                                    parent.tracking_code)
            else:
                if len(fields) != 15:
                    raise ValueError('Expected fifteen particle fields')
                for index in (4, 6, 9, 10, 11, 12, 13, 14):
                    int(fields[index])
                mass, width = float(fields[7]), float(fields[8])
                if not math.isfinite(mass) or not math.isfinite(width) or mass < 0 or width < 0:
                    raise ValueError('Invalid particle mass or width')
                count = int(fields[14])
                if count < 0:
                    raise ValueError('Negative decay count')
                particle = Particle(pdg, name, mass, width, int(fields[6]),
                                    width <= 1e-10, fields[5], int(fields[13]))
                for _ in range(count):
                    _, decay = next(lines)
                    int(decay[0]); int(decay[1])
                    fraction, daughters = float(decay[2]), int(decay[3])
                    if not math.isfinite(fraction) or fraction < 0 or not 0 <= daughters <= 20:
                        raise ValueError('Invalid decay metadata')
                    if len(decay) < 4+daughters:
                        raise ValueError('Truncated decay record')
                    for daughter in decay[4:4+daughters]:
                        int(daughter)
            particles.setdefault(pdg, particle)
    except (IndexError, StopIteration, ValueError) as error:
        raise ValueError(f'Malformed PDG table near line {number}: {error}') from error
    if not particles:
        raise ValueError('Empty PDG table')
    return MappingProxyType(particles)


def read(path, *, expected_sha256):
    return read_bytes(Path(path).read_bytes(), expected_sha256=expected_sha256)
