from pathlib import Path
import hashlib, json
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = (
    ROOT
    / "audit/heading-closure-6-7-8-2026-11-15/heading07-smith-moniz-nieves/integrated-correlated-vertex-v1/manifest.json"
)
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from genie_diff_scanner.core import nieves_correlated_vertex as v
from genie_diff_scanner.core.contracts import Interaction, Current, Target, Prediction, Measure
from genie_diff_scanner.core.prediction_adapter import PredictionAdapter
from genie_diff_scanner.core.compiled import CompiledModel
from genie_diff_scanner.core.compiled import compile_model, Numerics

assert Path(v.__file__).resolve().is_relative_to(ROOT / "src")


@dataclass(frozen=True)
class Toy:
    reference_profile: str = "toy source"
    measure: object = Measure(("energy",), "GeV^-2", "per_nucleus")
    parameter_names: tuple = ("a", "r0")
    kernel: object = None
    coarse_kernel: object = None
    parameter_validator: object = None
    prediction_kernel: object = None
    coarse_prediction_kernel: object = None
    parameter_registry: tuple = ()
    boundary_kernel: object = None
    availability_kernel: object = None
    free_parameters: tuple = ("a",)
    interaction: object = Interaction(
        14, Current.CC, Target(1000060120, 12, 6), "QEL", 2112
    )
    algorithm: str = "test"
    configuration: str = "scoped"
    observable: str = "total"
    point_coordinates: tuple = ("energy",)
    numerics: object = field(
        default_factory=lambda: Numerics(
            relative_tolerance=3e-6, absolute_tolerance=1e-33
        )
    )
    calls: list = field(default_factory=list)
    fail_product: bool = False

    def _checked_columns(self, p, x):
        if set(p) != {"a", "r0"}:
            raise ValueError("original inputs")
        return jnp.array([10.0, 20.0]), jnp.array(
            [[2.0], [3.0]]
        ) if self.free_parameters else jnp.zeros((2, 0))

    def evaluate(self, p, x):
        self.calls.append("evaluate")
        rate, _ = self._checked_columns(p, x)
        return Prediction(
            rate[None, :],
            jnp.zeros((1, 2), dtype=jnp.int32),
            jnp.zeros((1, 2), dtype=jnp.int32),
            jnp.zeros((1, 2)),
        )

    def jacobian(self, p, x):
        return self._checked_columns(p, x)[1]

    def jvp(self, p, x, d):
        rate, matrix = self._checked_columns(p, x)
        if self.fail_product:
            raise ValueError("original product gate")
        return rate, matrix @ d

    def vjp(self, p, x, u):
        rate, matrix = self._checked_columns(p, x)
        if self.fail_product:
            raise ValueError("original product gate")
        return rate, u @ matrix


p = {"a": 1.0, "r0": 1.4}
x = jnp.ones((2, 1))


def good():
    return (
        jnp.array([10.0, 20.0]),
        jnp.array([10.0, 20.0]),
        jnp.array([4.0, 5.0]),
        jnp.array([4.0, 5.0]),
        jnp.array([0.1, 0.2]),
        jnp.zeros((2, 4), dtype=jnp.int32),
        jnp.ones(2, dtype=bool),
    )


def model(base=None, payload=None, metadata=None):
    base = Toy() if base is None else base
    data = good() if payload is None else payload
    identity = hashlib.sha256(
        json.dumps(
            {"assets": {"x": "a" * 64}, "cutoff": 10, "quadrature": [2, 3]}
            if metadata is None
            else metadata,
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return v.with_vertex_column(
        base,
        coordinate="r0",
        operand_kernel=lambda p, x: data,
        domain=lambda p, x: p["r0"] > 0,
        manifest_identity=identity,
        free_parameters=("r0", *base.free_parameters),
    )


def test_ordered_products_preserve_base_and_avoid_duplicate_evaluation():
    m = model()
    matrix = m.jacobian(p, x)
    np.testing.assert_allclose(matrix, [[-0.6, 2.0], [-3.0, 3.0]])
    np.testing.assert_allclose(
        m.jvp(p, x, [0.3, -0.7])[1], matrix @ jnp.array([0.3, -0.7])
    )
    np.testing.assert_allclose(
        m.vjp(p, x, [1.0, -1.0])[1], jnp.array([1.0, -1.0]) @ matrix
    )
    assert not m.base.calls
    with pytest.raises(ValueError, match="original product"):
        model(base=Toy(fail_product=True)).jvp(p, x, [0.0, 0.0])
    with pytest.raises(ValueError, match="original product"):
        model(base=Toy(fail_product=True)).vjp(p, x, [0.0, 0.0])


def test_replay_collision_protection_and_dtype_roundtrip():
    m = model()
    with pytest.raises(ValueError):
        m.with_operand_executor(lambda *a: None)
    m = m.with_operand_executor(
        lambda *a: None, source_sha256="a" * 64, runtime_sha256="b" * 64
    )
    payload = good()
    packet = dict(
        identity=m._identity(p, x), payload=payload, payload_sha256=v.digest(payload)
    )
    m = m.with_operand_executor(lambda *a: packet)
    m.jacobian(p, x)
    for metadata in (
        {"assets": {"x": "c" * 64}, "cutoff": 10, "quadrature": [2, 3]},
        {"assets": {"x": "a" * 64}, "cutoff": 11, "quadrature": [2, 3]},
        {"assets": {"x": "a" * 64}, "cutoff": 10, "quadrature": [2, 4]},
    ):
        other = model(metadata=metadata).with_operand_executor(
            lambda *a: packet, source_sha256="a" * 64, runtime_sha256="b" * 64
        )
        with pytest.raises(ValueError, match="Stale"):
            other.jacobian(p, x)
    for interaction in (
        Interaction(-14, Current.CC, Target(1000060120, 12, 6), "QEL", 2212),
        Interaction(14, Current.CC, Target(1000260560, 56, 26), "QEL", 2112),
    ):
        other = model(
            base=replace(Toy(), interaction=interaction)
        ).with_operand_executor(
            lambda *a: packet, source_sha256="a" * 64, runtime_sha256="b" * 64
        )
        with pytest.raises(ValueError, match="Stale"):
            other.jacobian(p, x)
    for source, runtime in (("c" * 64, "b" * 64), ("a" * 64, "c" * 64)):
        with pytest.raises(ValueError, match="Stale"):
            m.with_operand_executor(
                lambda *a: packet, source_sha256=source, runtime_sha256=runtime
            ).jacobian(p, x)
    roundtrip = tuple(np.asarray(a.tolist()) for a in payload)
    with pytest.raises(ValueError, match="corrupt"):
        m.with_operand_executor(lambda *a: dict(packet, payload=roundtrip)).jacobian(
            p, x
        )
    # Explicit original dtypes restore a legitimate JSON roundtrip.
    normalized = tuple(
        np.asarray(a.tolist(), dtype=np.asarray(a).dtype) for a in payload
    )
    m.with_operand_executor(lambda *a: dict(packet, payload=normalized)).jacobian(p, x)


def test_all_operand_guards_before_zero_contractions():
    for transform in ("opposing", "mean", "zero", "status", "coefficient"):
        data = list(good())
        if transform == "opposing":
            data[0] = data[0] + 1e-5
            data[2] = data[2] + 1e-5
        if transform == "mean":
            data[0] = data[0] + 1.0
            data[1] = data[1] + 1.0
        if transform == "zero":
            data[5] = data[5].at[0, 2].set(1)
        if transform == "status":
            data[5] = data[5].at[0, 2].set(6)
        if transform == "coefficient":
            data[6] = jnp.array([False, True])
        with pytest.raises(ValueError):
            model(payload=tuple(data)).jvp(p, x, [0.0, 0.0])
        with pytest.raises(ValueError):
            model(payload=tuple(data)).vjp(p, x, [0.0, 0.0])
    with pytest.raises(ValueError, match="original inputs"):
        model().jacobian(dict(p, unknown=1.0), x)
    m = model(base=Toy(free_parameters=()))
    np.testing.assert_allclose(m.jacobian(p, x), [[-0.6], [-3.0]])
    assert (model().evaluate(dict(p, r0=-1), x).gradient_status == 7).all()


@pytest.fixture
def compiler_case(tmp_path):
    table = tmp_path / "FermiMomentumTables.xml"
    table.write_text(
        '<fermi_momentum_const><kf_table name="SuSA">'
        '<kf nucleus_pdgc="1000060120"><p>0.228</p><n>0.228</n></kf>'
        "</kf_table></fermi_momentum_const>"
    )
    digest = hashlib.sha256(table.read_bytes()).hexdigest()

    def document():
        result = json.loads(FIXTURE.read_text())
        result["nuclear_inputs"]["fermi_tables"]["SuSA"]["sha256"] = digest
        return result

    def compile_selected(document, selected):
        return compile_model(
            document,
            interaction=Interaction(
                14, Current.CC, Target(1000060120, 12, 6), "QEL", 2112
            ),
            observable="nieves_owning_total",
            free_parameters=selected,
            asset_root=tmp_path,
            numerics=Numerics(relative_tolerance=3e-6, absolute_tolerance=1e-33),
        )

    return document, compile_selected


def test_normal_compiler_entry_and_all45_preservation(compiler_case):
    doc, compile = compiler_case
    all_parameters = doc()["parameters"]
    selected = (
        "NUCL-R0",
        *(
            k
            for k in all_parameters
            if k
            not in (
                "NUCL-R0",
                "nuclear::LFG-MomentumMax",
                "nuclear::LFG-MomentumCutOff",
                "nuclear::SRC-Ermv-C",
                "nuclear::SRC-Ermv-sigma",
                "QvalueShiftDefault",
            )
        ),
    )
    m = compile(doc(), selected)
    assert (
        isinstance(m, v.CorrelatedVertexPrediction)
        and isinstance(m, PredictionAdapter)
        and isinstance(m, CompiledModel)
        and m.free_parameters == selected
    )
    assert (
        m.base.free_parameters == tuple(k for k in selected if k != "NUCL-R0")
        and len(m.base.free_parameters) == 45
    )
    assert m.source_sha256 == m.runtime_sha256 == "" and m.executor is None
    assert len(m.parameter_names) == 51 and m.operand_kernel.mean_orders == (
        (2, 10, 10),
        (3, 14, 10),
    )
    assert m.domain(doc()["parameters"], jnp.array([[1.0], [12.0]])).tolist() == [
        True,
        False,
    ]
    base = compile(doc(), tuple(k for k in selected if k != "NUCL-R0"))
    assert not isinstance(base, v.CorrelatedVertexPrediction)
    assert (
        base.free_parameters == m.base.free_parameters
        and base.response_coordinates == m.base.response_coordinates
    )
    with pytest.raises(ValueError):
        m.with_operand_executor(lambda *a: None)


def test_normal_entry_rejects_absent_or_incompatible_settings(compiler_case):
    doc, compile = compiler_case
    d = doc()
    d.pop("local_correlated_vertex_rule")
    with pytest.raises(ValueError, match="quadratures"):
        compile(d, ("NUCL-R0",))
    d = doc()
    d.pop("local_correlated_rule")
    with pytest.raises(ValueError, match="source profile"):
        compile(d, ("NUCL-R0",))
    d = doc()
    d["local_correlated_vertex_rule"]["means"]["coarse"]["radius"] = 1
    with pytest.raises(ValueError, match="Associate"):
        compile(d, ("NUCL-R0",))
    d = doc()
    d["local_correlated_vertex_rule"]["endpoint_partition"] = "unseeded"
    with pytest.raises(ValueError, match="reviewed"):
        compile(d, ("NUCL-R0",))
    d = doc()
    d.pop("nuclear_inputs")
    with pytest.raises(ValueError):
        compile(d, ("NUCL-R0",))


def test_explicit_source_orders_and_payload_shape_status_requirements(compiler_case):
    doc, compile = compiler_case
    for field in ("radius", "central"):
        d = doc()
        d["local_correlated_vertex_rule"]["means"]["fine"][field] = d[
            "local_correlated_vertex_rule"
        ]["means"]["coarse"][field]
        with pytest.raises(ValueError, match="Associate"):
            compile(d, ("NUCL-R0",))
    for field in ("momentum", "angular"):
        d = doc()
        d["local_correlated_vertex_rule"]["endpoints"]["fine"][field] = d[
            "local_correlated_vertex_rule"
        ]["endpoints"]["coarse"][field]
        with pytest.raises(ValueError, match="Associate"):
            compile(d, ("NUCL-R0",))
    d = doc()
    d["local_correlated_vertex_rule"]["means"]["fine"]["momentum"] = 11
    with pytest.raises(ValueError, match="Associate"):
        compile(d, ("NUCL-R0",))
    for field, value in (
        (5, jnp.zeros((2, 3), dtype=jnp.int32)),
        (5, jnp.zeros((2, 4), dtype=float)),
        (6, jnp.ones((2, 1), dtype=bool)),
        (0, jnp.ones(1)),
    ):
        data = list(good())
        data[field] = value
        with pytest.raises(ValueError):
            model(payload=tuple(data)).jvp(p, x, [0.0, 0.0])
    with pytest.raises(ValueError):
        model().with_operand_executor(lambda *a: None, source_sha256="a" * 64)
    with pytest.raises(ValueError):
        model().with_operand_executor(lambda *a: None, runtime_sha256="b" * 64)


def test_vertex_response_control_alias_refusal(compiler_case):
    doc, compile = compiler_case
    for role in ("qvalue_shift", "influence_cutoff"):
        d = doc()
        coordinate = d["control_keys"][role]
        d["control_keys"]["vertex_r0"] = coordinate
        d["parameters"].pop("NUCL-R0")
        d["parameters"][coordinate] = 0.2
        with pytest.raises(ValueError, match="independent"):
            compile(d, (coordinate,))
    d = doc()
    d["control_keys"]["coulomb_scale"] = "NUCL-R0"
    with pytest.raises(ValueError, match="independent"):
        compile(d, ("NUCL-R0",))
    # A native shared vertex/Coulomb radius is allowed in this NO-Coulomb scope.
    d = doc()
    d["control_keys"]["coulomb_r0"] = "NUCL-R0"
    assert isinstance(compile(d, ("NUCL-R0",)), v.CorrelatedVertexPrediction)
    # A rebound child scalar cannot silently acquire an extra vertex derivative.
    d = doc()
    d["nuclear_inputs"]["integral"]["bindings"]["SRC-Fraction"] = "NUCL-R0"
    d["parameters"].pop("nuclear::SRC-Fraction")
    d["parameters"]["NUCL-R0"] = 0.2
    with pytest.raises(ValueError, match="unique scoped"):
        compile(d, ("NUCL-R0",))
