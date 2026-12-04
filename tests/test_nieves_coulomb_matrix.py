"""Toy contract checks for signed matrix corrections, with no physics campaign."""
from dataclasses import replace
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
import numpy as np
import pytest

from genie_diff_scanner.core.compiled import Numerics
from genie_diff_scanner.core.contracts import Current,Interaction,Measure,Parameter,Status,Target
from genie_diff_scanner.core.prediction_adapter import compile_prediction,scalar_prediction
from genie_diff_scanner.core.nieves_local_coulomb_operators import CoulombCorrectionPiece,with_local_coulomb_correction
from genie_diff_scanner.core.nieves_coulomb_matrix import with_coulomb_response_columns

S='QEL-CC-XSecScale'
P={'CoulombScale':1.5,'w':.02,'q':.03,'Ma':1.,S:2.}
X=jnp.asarray([[1.],[2.]])
SEAL=dict(source_sha256='a'*64,runtime_sha256='b'*64)
PROVENANCE=dict(manifest='f'*64,coarse_rule='c'*64,fine_rule='d'*64)


def fixture(*, coordinates=('w','q','CoulombScale','Ma'),free=None,base_shift=0.,corr_shift=0.,
            base_column_shift=0.,corr_column_shift=0.,bad_gradient=None,bad_baseline=False,
            boundary=None,available=None):
    free=tuple(free or ('Ma',S,'q','w','CoulombScale'))
    def baseline(p,row):
        return scalar_prediction(p[S]*(10+row[0]+p['w']*(1+row[0])+2*p['q']+.2*p['Ma']))
    def coarse(p,row):
        return scalar_prediction(baseline(p,row).total+base_shift)
    adapter=compile_prediction(
        dict(schema_version=1,algorithm='test',configuration='test',reference_profile='matrixprototype',parameters=P),
        interaction=Interaction(14,Current.CC,Target(1000060120,12,6),'QEL',2112),
        observable='nieves_owning_total',coordinates=('energy',),
        measure=Measure((),'GeV^-2','per_nucleus',kind='total'),
        fine=baseline,coarse=coarse,numerics=Numerics(relative_tolerance=3e-6),
        registry=tuple(Parameter('test','test',k,activity='active') for k in P),
        free_parameters=free,boundary=boundary,available=available)
    weights={'coarse':jnp.array([.5,-.25,.5,-.25,.5]),'fine':jnp.array([.5,-.25,.5,-.25,.25,.25,0.])}
    def baseline_columns(p,points,rule,names):
        x=points[:,0]
        columns={'CoulombScale':jnp.zeros_like(x),'w':p[S]*(1+x),
                 'q':jnp.full_like(x,2*p[S]),'Ma':jnp.full_like(x,.2*p[S])}
        matrix=(jnp.stack([columns[k] for k in names],axis=1) if names else jnp.zeros((len(x),0)))
        if rule=='coarse':matrix=matrix+base_column_shift
        value=jax.vmap(lambda row:(coarse if rule=='coarse' else baseline)(p,row).total)(points)
        if bad_baseline:value=-.01*jnp.ones_like(value)
        return value,matrix,jnp.zeros_like(x,dtype=jnp.int32),jnp.zeros_like(matrix,dtype=jnp.int32)
    def correction(p,points,rule,start,stop):
        x=points[:,0]
        weight=jnp.sum(weights[rule][start:stop])
        value=p[S]*(p['CoulombScale']*x+.5*p['w']*x+.3*p['q']+.4*p['Ma']*x)*weight
        columns={'CoulombScale':p[S]*x,'w':.5*p[S]*x,
                 'q':jnp.full_like(x,.3*p[S]),'Ma':.4*p[S]*x}
        matrix=(jnp.stack([columns[k] for k in coordinates],axis=1) if coordinates else jnp.zeros((len(x),0)))*weight
        if rule=='coarse' and start==0:
            value=value+corr_shift
            matrix=matrix+corr_column_shift
        status=jnp.where(value==0.,Status.PHYSICAL_ZERO,Status.OK)
        gradient=jnp.broadcast_to(status[:,None],matrix.shape)
        if bad_gradient is not None and start==0:
            gradient=gradient.at[0,coordinates.index('w')].set(bad_gradient)
        return value,matrix,status,gradient
    return with_coulomb_response_columns(adapter,response_coordinates=coordinates,
        column_floors={k:.01 for k in coordinates},correction_kernel=correction,
        baseline_column_kernel=baseline_columns,correction_sizes=(5,7),piece_size=2,
        provenance=PROVENANCE)


def test_complete_ordered_matrix_products_and_identity_checked_replay():
    model=fixture();saved={};calls=[]
    def executor(key,evaluate,p,x):
        if key not in saved:saved[key]=evaluate();calls.append(key)
        return saved[key]
    cached=model.with_piece_executor(executor,**SEAL)
    rate=model.kernel(P,X)
    jac=jax.jacfwd(lambda a:model.kernel(dict(zip(model.free_parameters,a))|{
        k:v for k,v in P.items() if k not in model.free_parameters},X))(
            jnp.asarray([P[k] for k in model.free_parameters]))
    np.testing.assert_allclose(cached.evaluate(P,X).total,rate)
    np.testing.assert_allclose(cached.jacobian(P,X),jac)
    direction=jnp.array([.2,-.1,.7,.5,-.4]);cotangent=jnp.array([.3,-.2])
    np.testing.assert_allclose(cached.jvp(P,X,direction)[1],jac@direction)
    np.testing.assert_allclose(cached.vjp(P,X,cotangent)[1],cotangent@jac)
    assert len(calls)==9
    assert np.all(cached.evaluate(P,X).gradient_status==Status.OK)
    # Reusing a packet under changed parameters or points is rejected.
    with pytest.raises(ValueError,match='replay identity'):cached.jacobian(dict(P,w=.021),X)
    with pytest.raises(ValueError,match='replay identity'):cached.jacobian(P,X+.1)
    with pytest.raises(ValueError,match='replay identity'):
        replace(cached,replay_provenance=tuple(sorted(dict(PROVENANCE,runtime='e'*64).items()))).jacobian(P,X)


def test_opposing_value_and_column_errors_are_checked_termwise():
    value=fixture(base_shift=.1,corr_shift=-.1)
    assert np.all(value.evaluate(P,X).value_status==Status.NONCONVERGED)
    with pytest.raises(ValueError):value.jvp(P,X,jnp.zeros(5))
    column=fixture(base_column_shift=.01,corr_column_shift=-.01)
    assert np.all(column.evaluate(P,X).value_status==Status.OK)
    with pytest.raises(ValueError):column.jvp(P,X,jnp.zeros(5))
    with pytest.raises(ValueError):column.vjp(P,X,jnp.array([0.,0.]))
    with pytest.raises(ValueError):column.vjp(P,X,jnp.array([1.,-1.]))


@pytest.mark.parametrize('flag',[Status.UNDEFINED_DERIVATIVE,Status.MISSING_ASSET,Status.UNQUALIFIED])
def test_per_row_column_failure_survives_all_zero_products(flag):
    model=fixture(bad_gradient=flag)
    with pytest.raises(ValueError):model.jvp(P,X,jnp.zeros(5))
    with pytest.raises(ValueError):model.vjp(P,X,jnp.zeros(2))


def test_baseline_source_value_and_selected_boundary_are_required():
    assert np.all(fixture(bad_baseline=True).evaluate(P,X).value_status == Status.INVALID_INPUT)
    with pytest.raises(ValueError):fixture(boundary=lambda p,x,keys:jnp.array([True,False])).vjp(P,X,[0.,0.])
    with pytest.raises(ValueError):fixture(available=lambda p,x,keys:False).jvp(P,X,jnp.zeros(5))


def test_malformed_payload_and_coordinate_mapping_rejected():
    model=fixture()
    with pytest.raises(ValueError,match='ordered'):
        replace(model,correction_kernel=lambda *args:(jnp.zeros(2),jnp.zeros((2,3)),jnp.zeros(2,dtype=int),jnp.zeros((2,3),dtype=int))).jacobian(P,X)
    with pytest.raises(ValueError,match='status'):
        replace(model,correction_kernel=lambda *args:(jnp.zeros(2),jnp.zeros((2,4)),jnp.zeros(2),jnp.zeros((2,4)))).jacobian(P,X)
    with pytest.raises(ValueError,match='coordinate'):
        with_coulomb_response_columns(model,response_coordinates=('w','w'),column_floors={'w':.01},
            correction_kernel=model.correction_kernel,baseline_column_kernel=model.baseline_column_kernel,
            correction_sizes=(5,7),piece_size=2,provenance=PROVENANCE)


def test_cscale_only_matches_existing_helper_and_exact_total_scale():
    matrix=fixture(coordinates=('CoulombScale',),free=(S,'CoulombScale'))
    baseline=replace(matrix,free_parameters=(S,'CoulombScale'))
    def correction(p,x,rule,start,stop):
        value,columns,status,gradient=matrix.correction_kernel(p,x,rule,start,stop)
        return CoulombCorrectionPiece(value,columns[:,0],status,gradient[:,0])
    legacy=with_local_coulomb_correction(baseline,coulomb_coordinate='CoulombScale',
        correction_kernel=correction,correction_sizes=(5,7),piece_size=2)
    np.testing.assert_allclose(matrix.evaluate(P,X).total,legacy.evaluate(P,X).total)
    np.testing.assert_allclose(matrix.jacobian(P,X),legacy.jacobian(P,X))
    np.testing.assert_allclose(matrix.jvp(P,X,[.2,-.3])[1],legacy.jvp(P,X,[.2,-.3])[1])
    np.testing.assert_allclose(matrix.vjp(P,X,[.2,-.3])[1],legacy.vjp(P,X,[.2,-.3])[1])


def test_replay_identity_binds_order_rule_and_complete_payload():
    model=fixture();saved={}
    def executor(key,evaluate,p,x):
        if key not in saved:saved[key]=evaluate()
        return saved[key]
    cached=model.with_piece_executor(executor,**SEAL)
    cached.jacobian(P,X)
    packet=next(iter(saved.values()))
    wrong=cached.with_piece_executor(lambda *args:packet,**SEAL)
    # A packet from a different plan position cannot impersonate every piece.
    with pytest.raises(ValueError,match='replay identity'):wrong.jacobian(P,X)
    ordered=replace(cached,response_coordinates=tuple(reversed(cached.response_coordinates)))
    with pytest.raises(ValueError,match='replay identity'):
        ordered.with_piece_executor(lambda *args:packet,**SEAL).jacobian(P,X)
    changed=replace(cached,replay_provenance=tuple(sorted(dict(PROVENANCE,fine_rule='e'*64).items())))
    with pytest.raises(ValueError,match='replay identity'):changed.jacobian(P,X)
    with pytest.raises(ValueError,match='replay identity'):
        cached.with_piece_executor(lambda *args:dict(identity=packet['identity']),**SEAL).jacobian(P,X)


def test_nonfinite_column_and_negative_total_cannot_hide_in_products():
    model=fixture()
    original=model.correction_kernel
    def nonfinite(*args):
        value,matrix,status,gradient=original(*args)
        return value,matrix.at[1,2].set(jnp.nan),status,gradient
    with pytest.raises(ValueError):replace(model,correction_kernel=nonfinite).vjp(P,X,[0.,0.])
    with pytest.raises(ValueError):fixture(corr_shift=-100.).jvp(P,X,jnp.zeros(5))
    with pytest.raises(ValueError,match='positive'):
        model.jacobian(dict(P,**{S:0.}),X)


def test_changed_payload_bytes_fail_the_automatic_content_digest():
    model=fixture()
    def executor(key,evaluate,p,x):
        packet=evaluate()
        payload=list(packet['payload'])
        payload[1]=payload[1]+1.
        return dict(packet,payload=tuple(payload))
    with pytest.raises(ValueError,match='payload digest'):
        model.with_piece_executor(executor,**SEAL).jacobian(P,X)


def test_scale_only_empty_response_basis_is_a_valid_analytic_path():
    model=fixture(coordinates=(),free=(S,))
    rate=model.evaluate(P,X).total
    matrix=model.jacobian(P,X)
    assert matrix.shape==(2,1)
    np.testing.assert_allclose(matrix[:,0],rate/P[S])
    np.testing.assert_allclose(model.jvp(P,X,[.3])[1],.3*rate/P[S])
    np.testing.assert_allclose(model.vjp(P,X,[.2,-.1])[1],[jnp.array([.2,-.1])@rate/P[S]])


def test_typed_json_replay_preserves_int32_status_and_empty_columns():
    import json
    from genie_diff_scanner.core.nieves_coulomb_matrix import serialize_packet,deserialize_packet
    for coordinates,free in ((('w','q','CoulombScale','Ma'),None),((),(S,))):
        model=fixture(coordinates=coordinates,free=free)
        original=model.correction_kernel
        def with_int32(*args):
            value,columns,status,gradient=original(*args)
            return value,columns,status.astype(jnp.int32),gradient.astype(jnp.int32)
        model=replace(model,correction_kernel=with_int32)
        seen=[]
        def executor(key,evaluate,p,x):
            packet=evaluate()
            encoded=serialize_packet(packet)
            decoded=deserialize_packet(json.loads(json.dumps(encoded)))
            for before,after in zip(packet['payload'],decoded['payload'],strict=True):
                assert np.asarray(before).dtype==after.dtype
                np.testing.assert_array_equal(before,after)
            if key[0]=='correction':assert decoded['payload'][2].dtype==np.dtype('int32')
            seen.append(encoded)
            return decoded
        replay=model.with_piece_executor(executor,**SEAL)
        np.testing.assert_allclose(replay.jacobian(P,X),model.jacobian(P,X))
        assert seen


def test_untyped_json_dtype_drift_or_bad_typed_bytes_are_rejected():
    import json
    from genie_diff_scanner.core.nieves_coulomb_matrix import serialize_packet,deserialize_packet
    model=fixture()
    def untyped(key,evaluate,p,x):
        packet=evaluate()
        payload=tuple(np.asarray(a).tolist() for a in packet['payload'])
        return dict(packet,payload=payload)
    # Lists lose the typed empty or int32 representation. The identity alone
    # does not authorize changing the original array schema.
    original=model.correction_kernel
    def with_int32(*args):
        value,columns,status,gradient=original(*args)
        return value,columns,status.astype(jnp.int32),gradient.astype(jnp.int32)
    model=replace(model,correction_kernel=with_int32)
    with pytest.raises(ValueError,match='payload digest'):
        model.with_piece_executor(untyped,**SEAL).jacobian(P,X)
    def invalid_bytes(key,evaluate,p,x):
        envelope=serialize_packet(evaluate())
        envelope['arrays'][2]['data_hex']=''
        return deserialize_packet(envelope)
    with pytest.raises(ValueError,match='byte length'):
        model.with_piece_executor(invalid_bytes,**SEAL).jacobian(P,X)


def test_persisted_replay_requires_verified_source_and_runtime_identity():
    model = fixture()
    with pytest.raises(ValueError, match='source and runtime'):
        model.with_piece_executor(lambda *args: None, source_sha256='', runtime_sha256='b'*64)


def test_required_parent_failures_and_signed_physical_zero():
    from genie_diff_scanner.models.nieves_coulomb_bins import required_status, signed_status
    for failure in (Status.UNQUALIFIED, Status.NONCONVERGED, Status.INVALID_INPUT):
        assert signed_status(jnp.nan, required_status([Status.OK, failure]), True) == failure
    assert required_status([Status.INVALID_INPUT, Status.NONCONVERGED]) == Status.INVALID_INPUT
    assert signed_status(-.3, Status.OK, True) == Status.OK
    assert signed_status(0., Status.OK, True) == Status.PHYSICAL_ZERO
    assert signed_status(0., Status.OK, False) == Status.INVALID_INPUT


def test_radial_partition_rejects_missing_or_overlapping_bins():
    from genie_diff_scanner.core.nieves_coulomb_response import radial_panels
    for edges in ([], [[.2,.2],[]], [[float('nan')],[]], [[-.1],[]], [[1.],[]]):
        with pytest.raises(ValueError):
            radial_panels(edges,2)
    cells=radial_panels([[.25,.7],[]],2)
    np.testing.assert_array_equal(cells[0,1:3,0],cells[0,:2,1])
    assert cells[0,0,0]==0. and cells[0,-1,1]>1.
