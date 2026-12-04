#!/usr/bin/env python3
"""Produce the reviewed G21 XML coverage ledger and a named fit execution plan.

Does not fit data, instantiate GENIE, import arbitrary tunes into C12, or claim
that every discovered XML key has a differentiable implementation.
"""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import jax
jax.config.update('jax_enable_x64',True)
from genie_diff_scanner.inference.fit_spec import FitSpec
from genie_diff_scanner.inference.preparation import strategy
from genie_diff_scanner.parameters.g21 import coverage
from genie_diff_scanner.observables import c12


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalogue',type=Path,required=True)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a fresh output directory')
    with (gzip.open(args.catalogue,'rt') if args.catalogue.suffix=='.gz' else args.catalogue.open()) as stream:
        catalogue=json.load(stream)
    if (catalogue['tune'],catalogue['generator_list'])!=('G21_11a_00_000','EM'):
        parser.error('This reviewed model ledger is G21_11a_00_000/EM; the extractor itself accepts other tunes/lists')
    ledger=coverage(catalogue)
    if any(r['origin_status']=='missing_consumer_declaration' for r in ledger):
        raise ValueError('Missing reviewed consumer declaration')
    # Plan the existing model nominal, rather than silently importing an XML
    # overlay whose unimplemented branches could differ from this model.
    p=c12.Parameters()
    for row in ledger:
        for origin in row['origins']:
            if abs(float(origin['value'])-float(c12.get(p,row['canonical'])))>1e-12:
                raise ValueError('XML nominal differs from implemented baseline: '+row['name'])
    bound=FitSpec.from_dict(json.loads(args.spec.read_text())).bind(p)
    args.output.mkdir(parents=True)
    (args.output/'coverage.json').write_text(json.dumps(ledger,indent=2)+'\n')
    # Report a representative original benchmark point; preparation computes
    # a new certificate for every supplied dataset, not this example ceiling.
    point=(1.501,1.501-.886,0.7933533402912352)
    plan=strategy(bound,[point])
    plan.update(model='G21 EM C12 implemented baseline',spec=asdict(bound.spec),canonical=bound.names,
                certificate_scope='Illustrative point only; prepare() rechecks the actual dataset',
                nominal_controls_checked=True,complete_runtime_physics_parity_claimed=False,
                scalar_count=len(bound.controls))
    (args.output/'fit-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    lines=['# Reviewed G21 EM C12 XML controls','',
           'Phase one covers XML controls. This ledger is model-specific; the catalogue extractor is tune-independent.',
           'Optional XML reads with code defaults are included. Fixed microscopic tensor inputs and constants are phase two.',
           '', '| XML key | Model field | Units | Origin |', '| --- | --- | --- | --- |']
    for row in ledger:
        lines.append(f"| `{row['name']}` | `{row['canonical']}` | {row['units']} | {row['origin_status']} |")
    lines+=['','The PDF floor at 0.8 is nonsmooth and cannot be a free coordinate there. NUCL-R0 must be edited in CommonParam/NUCL for the scanner.',
            'These 36 controls are the reviewed implemented subset, not the complete tune. Remaining XML candidates and selectors remain in the catalogue.',
            'The low-level 100-input tree is retained; its internal-only inputs are excluded from phase-one fit specifications.','']
    (args.output/'coverage.md').write_text('\n'.join(lines))
    print(json.dumps(plan,indent=2))


if __name__=='__main__':main()
