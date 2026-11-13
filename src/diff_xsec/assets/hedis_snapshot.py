"""Load a HEDIS table with its verified construction axes and input guard."""
import json
from .hedis_sf import read_bytes
from .manifest import AssetManifest, ConstructionInput

CONSTRUCTION_KEYS = frozenset((
    'LHAPDF-set','LHAPDF-member','Is-NLO','Scheme','Quark-Threshold','NGridX','NGridQ2',
    'XGrid-Min','Q2Grid-Min','Q2Grid-Max','MassW','MassZ','Rho','Sin2ThW',
    'Mud','Mus','Mub','Mcd','Mcs','Mcb','Mtd','Mts','Mtb'))
CONSUMER = 'genie::HEDISPXSec/Default'


def load_table(manifest, table_id, roots, *, construction_state,
               varied_parameters=(), allow_diagnostic=False):
    """Use verified construction bytes for axes, never caller-replaced axes.

    Changes or derivatives through constructor inputs require a live builder.
    The lower-level SF reader remains available for explicitly supplied axes.
    """
    if not isinstance(manifest, AssetManifest):
        raise TypeError('Explicit immutable AssetManifest required')
    records = {record.id: record for record in manifest.records}
    if table_id == 'construction' or 'construction' not in records or table_id not in records:
        raise ValueError('Declared HEDIS table and construction metadata required')
    selected = AssetManifest((records['construction'], records[table_id]))
    metadata, table = selected.read_verified(roots, construction_state=construction_state,
        varied_parameters=varied_parameters, allow_diagnostic=allow_diagnostic)
    data = json.loads(metadata.payload)
    if not isinstance(data, dict) or not isinstance(data.get('constructor_inputs'), list):
        raise ValueError('Invalid HEDIS construction metadata')
    inputs = []
    for row in data['constructor_inputs']:
        if not isinstance(row, dict) or set(row) != {'consumer','key','value'}:
            raise ValueError('Invalid HEDIS constructor input')
        inputs.append(ConstructionInput.from_value(row['consumer'], row['key'], row['value']))
    inputs = tuple(inputs)
    if (len(inputs) != len(CONSTRUCTION_KEYS) or
        {p.identity for p in inputs} != {(CONSUMER,key) for key in CONSTRUCTION_KEYS} or
        inputs != metadata.record.construction_inputs or inputs != table.record.construction_inputs or
        data.get('serialization') != 'native_text6' or
        data.get('role') != metadata.record.role or data['role'] != table.record.role):
        raise ValueError('HEDIS table/metadata construction identity mismatch')
    if 'x_knots' not in data or 'q2_knots' not in data:
        raise ValueError('HEDIS construction axes missing')
    settings = {p.key: json.loads(p.value_json) for p in inputs}
    for axis, count in (('x_knots','NGridX'), ('q2_knots','NGridQ2')):
        if (type(settings[count]) is not int or settings[count] < 2 or
            not isinstance(data[axis], list) or len(data[axis]) != settings[count]):
            raise ValueError('HEDIS axis count differs from construction state')
    return read_bytes(table.payload, expected_sha256=table.record.sha256,
                      x=data['x_knots'], q2=data['q2_knots'])
