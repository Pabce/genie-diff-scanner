"""Small, explicit contracts for incremental inclusive model ports.

Declarations never confer qualification. Immutable metadata is validated outside
JIT; numerical status arrays propagate through JAX without native callbacks.
"""
from dataclasses import dataclass
from enum import Enum, IntEnum
from pathlib import Path
from typing import NamedTuple
import hashlib
import json

import jax.numpy as jnp


class Current(str, Enum):
    EM = "EM"
    CC = "CC"
    NC = "NC"
    MIXED = "CC+NC"
    EXOTIC = "exotic"


class Status(IntEnum):
    OK = 0
    PHYSICAL_ZERO = 1
    INVALID_INPUT = 2
    UNSUPPORTED = 3
    MISSING_ASSET = 4
    NONCONVERGED = 5
    UNDEFINED_DERIVATIVE = 6
    UNQUALIFIED = 7
    NATIVE_PLACEHOLDER = 8
    # A source-proven nonintegrable observable, distinct from a failed rule.
    DIVERGENT = 9


class Qualification(str, Enum):
    UNREVIEWED = "unreviewed"
    IMPLEMENTED = "implemented_unvalidated"
    QUALIFIED = "qualified"
    INACTIVE = "inactive_in_profile"
    PLACEHOLDER = "native_placeholder"
    INVALID_DOMAIN = "native_invalid_domain"
    MISSING_ASSET = "missing_asset"
    MISSING_BUILD = "missing_reference_build"
    TOTAL_ONLY = "total_only"
    OUTSIDE_SCOPE = "outside_inclusive_scope"


@dataclass(frozen=True)
class Target:
    pdg: int
    A: int
    Z: int
    kind: str = "nucleus"

    def __post_init__(self):
        if self.kind not in {"nucleus", "nucleon", "electron"}:
            raise ValueError("Unknown target kind")
        if self.kind == "electron":
            if (self.pdg, self.A, self.Z) != (11, 0, 0):
                raise ValueError("Electron target requires pdg=11, A=Z=0")
        elif self.kind == "nucleon":
            if (self.pdg, self.A, self.Z) not in {(2212, 1, 1), (2112, 1, 0)}:
                raise ValueError("Inconsistent free-nucleon identity")
        elif not (self.A > 0 and 0 <= self.Z <= self.A and
                  self.pdg // 100000000 == 10 and
                  (self.pdg // 10) % 1000 == self.A and
                  (self.pdg // 10000) % 1000 == self.Z):
            raise ValueError("Inconsistent nuclear PDG/A/Z")


@dataclass(frozen=True)
class Interaction:
    probe_pdg: int
    current: Current
    target: Target
    process: str
    hit_pdg: int | None = None
    # Exact native strings distinguish channels beyond the coarse process name.
    native_channel: str | None = None

    def __post_init__(self):
        if not isinstance(self.current, Current) or not self.process:
            raise ValueError("A typed current and nonempty process are required")
        if self.probe_pdg == 0:
            raise ValueError("A concrete probe identity is required")


@dataclass(frozen=True)
class Measure:
    coordinates: tuple[str, ...]
    units: str
    normalization: str
    kind: str = "density"
    # Delta support is represented by its analytic push-forward, not a point d2.
    support_description: str = ""

    def __post_init__(self):
        if self.kind not in {"density", "delta", "integral", "total"}:
            raise ValueError("Unknown measure kind")
        if not self.units or self.normalization not in {
            "per_nucleus", "per_nucleon", "per_electron", "per_hit_cluster", "probability"
        }:
            raise ValueError("Explicit units and normalization are required")
        if len(set(self.coordinates)) != len(self.coordinates):
            raise ValueError("Repeated measure coordinate")
        if self.kind == "delta" and not self.support_description:
            raise ValueError("Delta measures require analytic support")
        if self.kind == "total" and self.coordinates:
            raise ValueError("Total-only providers have no differential coordinates")


@dataclass(frozen=True)
class Parameter:
    consumer: str
    source_layer: str
    key: str
    kind: str = "continuous"
    activity: str = "unresolved"
    units: str = "unspecified"
    source_read: str = ""
    dependencies: tuple[str, ...] = ()
    # Element identity matters for native vector coefficients.
    element: int | None = None

    @property
    def identity(self):
        return (self.consumer, self.source_layer, self.key, self.element)

    def __post_init__(self):
        if not all((self.consumer, self.source_layer, self.key)):
            raise ValueError("Consumer, source layer and key are mandatory")
        if self.kind not in {"continuous", "discrete", "numerical", "constant"}:
            raise ValueError("Unknown parameter kind")
        if self.activity not in {"active", "inactive", "unsupported", "unresolved"}:
            raise ValueError("Unknown parameter activity")


def validate_parameter_selection(parameters, requested):
    """Reject unsupported or unresolved derivatives before tracing.

    Inactive coordinates may be recorded in ledgers, but must be explicitly
    excluded from differentiable selections; zero is never a support fallback.
    """
    lookup = {p.identity: p for p in parameters}
    if len(lookup) != len(parameters):
        raise ValueError("Duplicate concrete parameter identity")
    if len(set(requested)) != len(requested):
        raise ValueError("Duplicate derivative coordinate")
    for key in requested:
        if key not in lookup:
            raise ValueError(f"Unknown parameter identity: {key}")
        p = lookup[key]
        if p.kind != "continuous" or p.activity != "active":
            raise ValueError(f"Derivative unavailable: {key}: {p.kind}/{p.activity}")
    return tuple(lookup[k] for k in requested)


@dataclass(frozen=True)
class Asset:
    path: str
    sha256: str
    construction_dependencies: tuple[str, ...] = ()
    policy: str = "strict"

    def verify(self, varied_parameters=()):
        if set(varied_parameters).intersection(self.construction_dependencies):
            raise ValueError("Asset construction varies: a live builder is required")
        p = Path(self.path)
        if hashlib.sha256(p.read_bytes()).hexdigest() != self.sha256:
            raise ValueError(f"Asset identity mismatch: {p}")


@dataclass(frozen=True)
class Capability:
    algorithm: str
    configuration: str
    interaction: Interaction
    measure: Measure
    reference_profile: str
    value: Qualification = Qualification.UNREVIEWED
    gradient: Qualification = Qualification.UNREVIEWED
    projection: Qualification = Qualification.UNREVIEWED
    performance: Qualification = Qualification.UNREVIEWED
    qualification_domain: str = ""
    receipts: tuple[str, ...] = ()

    def __post_init__(self):
        if not all((self.algorithm, self.configuration, self.reference_profile)):
            raise ValueError("Algorithm/configuration/reference profile required")
        if Qualification.QUALIFIED in (self.value, self.gradient,
                                       self.projection, self.performance):
            if not self.qualification_domain or not self.receipts:
                raise ValueError("Qualification requires a domain and evidence")


class Prediction(NamedTuple):
    """Component-first numeric result. Metadata lives in the Capability object."""
    values: object
    value_status: object
    gradient_status: object
    errors: object

    @property
    def total(self):
        return complete_total(self.values, self.value_status)


def complete_total(values, statuses, required=None):
    """Sum axis 0 only if every requested component has a finite valid value."""
    values, statuses = jnp.asarray(values), jnp.asarray(statuses)
    if values.shape != statuses.shape or values.ndim == 0:
        raise ValueError("Component values/statuses must have identical non-scalar shape")
    if values.shape[0] == 0:
        raise ValueError("A total requires at least one component")
    required = jnp.ones(values.shape, bool) if required is None else jnp.asarray(required, dtype=bool)
    if required.shape != values.shape:
        raise ValueError("Required-component mask shape mismatch")
    valid = ((statuses == Status.OK) | (statuses == Status.PHYSICAL_ZERO)) & jnp.isfinite(values)
    valid &= (statuses != Status.PHYSICAL_ZERO) | (values == 0)
    return jnp.where(jnp.all(~required | valid, axis=0) & jnp.any(required, axis=0),
                     jnp.sum(jnp.where(required, values, 0.), axis=0), jnp.nan)


def load_model_manifest(path):
    """Load a versioned immutable declaration, without claiming model support."""
    from types import MappingProxyType
    def freeze(value):
        if isinstance(value, dict):
            return MappingProxyType({k: freeze(v) for k, v in value.items()})
        if isinstance(value, list):
            return tuple(map(freeze, value))
        return value
    data = json.loads(Path(path).read_text())
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported model manifest schema")
    for key in ("algorithm", "configuration", "reference_profile", "parameters", "assets"):
        if key not in data:
            raise ValueError(f"Missing model manifest field: {key}")
    return freeze(data)
