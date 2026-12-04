"""Whole measure coverage, raw status disposition and ordered products."""
from dataclasses import replace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest
from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Current,Interaction,Measure,Parameter,Status,Target
from genie_diff_scanner.core.prediction_adapter import compile_prediction,scalar_prediction
from genie_diff_scanner.core.nieves_correlated_pieces import with_correlated_pieces

P={'src':.2,'w':.02,'QEL-CC-XSecScale':2.,'cut':10.}
X=jnp.asarray([[1.],[2.]])


def fixture(shift=0.,gradient=Status.UNQUALIFIED,mass_scale=1.):
    def point(p,row):
        return scalar_prediction(p['QEL-CC-XSecScale']*(1+row[0]+p['src']*row[0]+2*p['w']))
    adapter=compile_prediction(dict(schema_version=1,algorithm='toy',configuration='toy',
        reference_profile='measure',parameters=P),interaction=Interaction(14,Current.CC,
        Target(1000060120,12,6),'QEL',2112),observable='nieves_owning_total',coordinates=('energy',),
        measure=Measure((),'GeV^-2','per_nucleus',kind='total'),fine=point,coarse=point,
        numerics=Numerics(relative_tolerance=3e-6),free_parameters=('w','cut','src','QEL-CC-XSecScale'),
        registry=tuple(Parameter('toy','toy',k,activity='active') for k in P))
    weights=(jnp.array([.4,.6,0.]),jnp.array([.2,.3,.5,0.]))
    def piece(p,x,index,start,stop):
        mass=jnp.sum(weights[index][start:stop]);e=x[:,0];s=p['QEL-CC-XSecScale']
        value=s*(1+e+p['src']*e+2*p['w'])*mass
        columns=jnp.stack((s*e*mass,jnp.full_like(e,2*s*mass)),axis=1)
        if index==0 and start==0:columns=columns+shift
        status=jnp.where(value==0.,Status.PHYSICAL_ZERO,Status.OK)
        return value,columns,status,jnp.full_like(status,gradient),jnp.full_like(e,mass*mass_scale)
    return with_correlated_pieces(adapter,piece_kernel=piece,piece_sizes=(3,4),piece_size=2,
        response_coordinates=('src','w'),inactive_coordinates=('cut',),manifest_identity='a'*64,
        raw_derivative_reason='nieves_ordinary_correlated_response',
        raw_derivative_domain=lambda p,x:(p['w']>0.)&(p['src']>0.)&(p['src']<1.)&(x[:,0]<p['cut']))


def test_whole_coverage_replay_and_ordered_products():
    model=fixture();saved={}
    def executor(key,evaluate,p,x):
        if key not in saved:saved[key]=evaluate()
        return saved[key]
    cached=model.with_piece_executor(executor,source_sha256='b'*64,runtime_sha256='c'*64)
    jac=np.array([[4.,0.,2.,2.24],[4.,0.,4.,3.44]])
    np.testing.assert_allclose(cached.evaluate(P,X).total,[4.48,6.88])
    np.testing.assert_allclose(cached.jacobian(P,X),jac)
    v=np.array([.3,-.4,.7,-.1]);u=np.array([.4,-.2])
    np.testing.assert_allclose(cached.jvp(P,X,v)[1],jac@v)
    np.testing.assert_allclose(cached.vjp(P,X,u)[1],u@jac)
    assert len(saved)==4
    with pytest.raises(ValueError,match='identity'):cached.jacobian(dict(P,w=.021),X)


def test_missing_measure_or_bad_column_cannot_hide_in_zero_products():
    with pytest.raises(ValueError,match='measure'):fixture(mass_scale=.9).evaluate(P,X)
    with pytest.raises(ValueError):fixture(shift=.01).jvp(P,X,jnp.zeros(4))
    with pytest.raises(ValueError):fixture(shift=.01).vjp(P,X,jnp.array([0.,0.]))


@pytest.mark.parametrize('status',[Status.UNDEFINED_DERIVATIVE,Status.MISSING_ASSET])
def test_physical_undefined_or_failure_survives_expected_raw_seven(status):
    model=fixture(gradient=status)
    with pytest.raises(ValueError):model.jacobian(P,X)


def test_corrupt_or_malformed_packet_rejected():
    model=fixture()
    def corrupt(key,evaluate,p,x):
        packet=evaluate();payload=list(packet['payload']);payload[1]=payload[1]+1.
        return dict(packet,payload=payload)
    with pytest.raises(ValueError,match='Corrupted'):model.with_piece_executor(corrupt,source_sha256='b'*64,runtime_sha256='c'*64).jacobian(P,X)
    original=model.piece_kernel
    def missing_column(*args):
        value,columns,status,gradient,mass=original(*args)
        return value,columns[:,:1],status,gradient,mass
    with pytest.raises(ValueError,match='columns'):replace(model,piece_kernel=missing_column).jacobian(P,X)


def test_wrong_source_or_runtime_provenance_rejects_persisted_packet():
    model=fixture();saved={}
    def executor(key,evaluate,p,x):
        if key not in saved:saved[key]=evaluate()
        return saved[key]
    cached=model.with_piece_executor(executor,source_sha256='b'*64,runtime_sha256='c'*64)
    cached.jacobian(P,X)
    with pytest.raises(ValueError,match='identity'):
        replace(cached,replay_source_sha256='d'*64).jacobian(P,X)
    with pytest.raises(ValueError,match='identity'):
        replace(cached,replay_runtime_sha256='d'*64).jacobian(P,X)
    with pytest.raises(ValueError,match='SHA256'):
        model.with_piece_executor(executor,source_sha256='unverified',runtime_sha256='c'*64)


def test_normal_execution_never_uses_packet_hash_or_numpy_conversion(monkeypatch):
    model=fixture()
    def forbidden(*args):raise AssertionError('Normal evaluation entered replay hashing')
    monkeypatch.setattr(type(model),'_identity',forbidden)
    np.testing.assert_allclose(model.evaluate(P,X).total,[4.48,6.88])
    assert model.jacobian(P,X).shape==(2,4)


def test_seven_requires_the_documented_reason_and_source_domain():
    model=fixture()
    for changed,points in ((dict(P,src=-.1),X),(dict(P,w=0.),X),(P,jnp.array([[10.]]))):
        assert np.all(model.evaluate(changed,points).gradient_status==Status.UNQUALIFIED)
        with pytest.raises(ValueError):model.jacobian(changed,points)
    other=replace(model,raw_derivative_reason='other_raw_model')
    assert np.all(other.evaluate(P,X).gradient_status==Status.UNQUALIFIED)
    with pytest.raises(ValueError):other.jacobian(P,X)
    contact=fixture(gradient=Status.UNDEFINED_DERIVATIVE)
    assert np.all(contact.evaluate(P,X).gradient_status==Status.UNDEFINED_DERIVATIVE)
