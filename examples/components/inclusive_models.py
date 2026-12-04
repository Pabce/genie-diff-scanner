"""Standalone values and selected operators for the generic family interfaces."""
from pathlib import Path
import json
import jax
jax.config.update('jax_enable_x64',True)
from genie_diff_scanner.core import Current,Interaction,Target,load_model_manifest,compile_model,compile_sum

ROOT=Path(__file__).resolve().parents[2]


def main():
    spec=load_model_manifest(ROOT/'config/free-ibd-strumia-vissani.json')
    state=Interaction(-12,Current.CC,Target(2212,1,1,'nucleon'),'IBD',2212)
    model=compile_model(spec,interaction=state,observable='total',free_parameters=('QEL-Ma','CabibboAngle'))
    points=[[.01],[.02],[.1]]
    prediction=model.evaluate(spec['parameters'],points)
    print(json.dumps(dict(model=model.algorithm,observable=model.observable,units=model.measure.units,
                          energy_GeV=[r[0] for r in points],values=prediction.total.tolist(),
                          value_status=prediction.value_status.tolist(),refinement_error=prediction.errors.tolist(),
                          parameters=list(model.free_parameters),jacobian=model.jacobian(spec['parameters'],points).tolist()),indent=2))
    spec=load_model_manifest(ROOT/'config/anomaly-gamma.json')
    target=Target(1000180400,40,18)
    components={label:compile_model(spec,interaction=Interaction(14,Current.NC,target,'AMNuGamma',hit),observable='total')
                for label,hit in [('proton',2212),('neutron',2112)]}
    total=compile_sum(components,required_components=('proton','neutron'),
                      parameter_bindings={label:{'AMNuGamma-Gw':'shared_Gw'} for label in components})
    p={'shared_Gw':20.};points=[[.02],[.2],[.5]]
    value,jvp=total.jvp(p,points,[.1])
    print(json.dumps(dict(model='H3 explicit Ar40 species sum',point_coordinate=total.point_coordinates,
                          units=total.measure.units,values=value.tolist(),Gw_direction=.1,jvp=jvp.tolist(),
                          native_tune_qualified=total.native_tune_qualified),indent=2))


if __name__=='__main__':main()
