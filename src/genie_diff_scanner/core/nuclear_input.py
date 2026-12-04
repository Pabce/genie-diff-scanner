"""Portable resolved nuclear graphs shared by the inclusive QE consumers.

Manifest registries already contain native inheritance/global precedence. This
module preserves separate integral-target and global-empty-target selection;
it never substitutes a model or resolves XML by consulting an installed GENIE.
Asset bytes are verified and parsed once outside JIT. Numerical rules, response
activity and derivative qualification belong to the consuming adapter.
"""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import hashlib
import math
import re

from ..models import nuclear_general as nuclear, nuclear_map as mapping
from ..models import nuclear_spectral as spectral, nuclear_spectral1d as spectral1d
from ..models import nuclear_spectral1d_sampler as sampler


_MODEL_TYPES = {'genie::FGMBodekRitchie': 0, 'genie::LocalFGM': 1,
                'genie::SpectralFunc': 2, 'genie::EffectiveSF': 3,
                'genie::SpectralFunc1d': 0}
_BOOLEAN_KEYS = {'LFG-MomentumDependentErmv', 'LFG-ForcePositiveErmv',
                 'LFG-UseMBDistForNegativeErmv', 'RFG-UseParametrization',
                 'UseElFFTransverseEnhancement', 'EjectSecondNucleon2p2h',
                 'UseRFGMomentumCutoff', 'UseRFGRemovalE'}


@dataclass(frozen=True)
class NuclearField:
    coordinate: str
    xml_key: str
    field: str
    algorithm: mapping.Algorithm
    selection_key: str
    unit: str


@dataclass(frozen=True)
class TableField:
    coordinate: str
    table: str
    pdg: int
    neutron: bool


@dataclass(frozen=True)
class ResolvedNuclear:
    child: mapping.Child
    model_map: mapping.ModelMap | None
    integral_empty_model_type: int
    global_selection: mapping.Selection
    global_model_type: int
    table_name: str
    pauli_table_name: str
    tables_by_name: object
    table: object
    pauli_table: object
    assets: object
    parameter_defaults: object
    parameter_fields: tuple[NuclearField, ...]
    table_fields: tuple[TableField, ...]
    asset_identities: object

    def rebind(self, parameters):
        """Rebuild live selected XML leaves, retaining the resolved topology."""
        missing = set(self.parameter_defaults) - set(parameters)
        if missing:
            raise ValueError('Missing resolved nuclear coordinates: '+', '.join(sorted(missing)))
        return mapping.with_xml(self.child, {field.xml_key: parameters[field.coordinate]
                                            for field in self.parameter_fields})

    def validate_parameters(self, parameters):
        """Enforce native load-time constraints even for dormant XML leaves."""
        if self.child.selection.algorithm.name != 'genie::LocalFGM':
            return
        registry = {item.xml_key: parameters[item.coordinate] for item in self.parameter_fields}
        mapping.validate_configuration(self.child.selection.algorithm, registry)

    def rebind_tables(self, parameters):
        """Expose declared live XML table cells without mutating verified bases."""
        result = {name: dict(table) for name,table in self.tables_by_name.items()}
        for field in self.table_fields:
            if field.coordinate not in parameters:
                raise ValueError('Missing resolved Fermi table coordinate: '+field.coordinate)
            row = list(result[field.table][field.pdg])
            row[int(field.neutron)] = parameters[field.coordinate]
            result[field.table][field.pdg] = tuple(row)
        return result


def _graph(node, target, *, empty=False):
    fields = {'algorithm', 'registry', 'children', 'bindings'}
    if not isinstance(node, dict) or set(node) != fields:
        raise ValueError('Exact resolved nuclear graph node required')
    algorithm = mapping.Algorithm.read(node['algorithm'])
    registry, children, bindings = node['registry'], node['children'], node['bindings']
    if not isinstance(registry, dict) or not isinstance(children, list) or not isinstance(bindings, dict):
        raise ValueError('Nuclear registry, child list and binding map required')
    if empty and bindings:
        raise ValueError('The global empty-target query consumes model type and named table only')
    model_map = None
    if algorithm.name == 'genie::NuclearModelMap':
        model_map = mapping.ModelMap.from_registry(registry)
        selection = model_map.select_empty_target() if empty else model_map.select(target)
        resolved = {}
        for entry in children:
            if not isinstance(entry, dict) or set(entry) != {'algorithm', 'registry'}:
                raise ValueError('Exact resolved child algorithm/registry required')
            child_algorithm = mapping.Algorithm.read(entry['algorithm'])
            if child_algorithm in resolved:
                raise ValueError('Duplicate resolved nuclear child identity')
            if not isinstance(entry['registry'], dict):
                raise ValueError('Resolved nuclear child registry required')
            mapping.validate_configuration(child_algorithm, entry['registry'])
            resolved[child_algorithm] = entry['registry']
        if selection.algorithm not in resolved:
            raise ValueError('Missing selected nuclear child registry')
        registry = resolved[selection.algorithm]
    else:
        if children:
            raise ValueError('A direct nuclear model cannot contain map children')
        mapping.validate_configuration(algorithm, registry)
        selection = mapping.Selection(algorithm, 'NuclearModel')
    if selection.algorithm.name not in _MODEL_TYPES:
        raise NotImplementedError('Unsupported nuclear model: '+selection.algorithm.name)
    if any(key in registry and type(registry[key]) is not bool for key in _BOOLEAN_KEYS):
        raise ValueError('Native nuclear selectors must be explicit booleans')
    return selection, registry, model_map, bindings


def _asset(spec, base_dir, identities, label):
    if (not isinstance(spec, dict) or set(spec) != {'path', 'sha256'} or
            not isinstance(spec['path'], str) or not spec['path'] or
            not isinstance(spec['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', spec['sha256'])):
        raise ValueError('Explicit asset path and lowercase SHA256 required')
    path = Path(spec['path'])
    if not path.is_absolute():
        if base_dir is None:
            raise ValueError('Relative nuclear asset requires an explicit asset root')
        path = Path(base_dir)/path
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != spec['sha256']:
        raise ValueError('Nuclear asset identity mismatch: '+str(path))
    identities[label] = MappingProxyType({'path': str(path.resolve()), 'sha256': digest})
    return payload


def _field_value(child, field):
    parameters = child.parameters
    if hasattr(parameters, 'momentum') and field in parameters.momentum._fields:
        return getattr(parameters.momentum, field)
    return getattr(parameters, field)


def _unit(field):
    if field in {'pmax', 'cutoff', 'removal', 'binding', 'src_removal_center', 'src_removal_sigma'}:
        return 'GeV'
    return 'native' if field in {'bs', 'bp', 'alpha', 'beta', 'c1', 'c2', 'c3'} else '1'


def resolve_nuclear(spec, *, target, base_dir=None):
    """Resolve one target's native graph and prepare immutable verified assets.

    Every selected continuous XML key requires an explicit external coordinate.
    Source-derived fallback values have no invented XML key. Inactive selected
    keys remain present: the consuming response must declare their activity.
    Several native keys may share one coordinate only with identical baselines.
    """
    expected = {'schema_version', 'integral', 'global', 'fermi_table_default', 'pauli_fermi_table',
                'fermi_tables', 'spectral_assets'}
    if (not isinstance(spec, dict) or set(spec)-{'table_bindings'} != expected or
            type(spec['schema_version']) is not int or spec['schema_version'] != 1):
        raise ValueError('Exact version-1 portable nuclear input required')
    if not isinstance(target, nuclear.Target):
        raise TypeError('Typed nuclear target required')
    fallback = spec['fermi_table_default']
    if not isinstance(fallback, str) or not fallback:
        raise ValueError('Explicit native default Fermi table required')
    selected, registry, model_map, bindings = _graph(spec['integral'], target)
    global_selection, global_registry, _, _ = _graph(spec['global'], target, empty=True)
    child = mapping.resolve_child(selected, registry, target, global_fermi_table=fallback)
    pauli_name = spec['pauli_fermi_table']
    if not isinstance(pauli_name, str) or not pauli_name:
        raise ValueError('Explicit global named Fermi table required')
    identities = {}
    declarations = spec['fermi_tables']
    if not isinstance(declarations, dict):
        raise ValueError('Named Fermi table asset declarations required')
    tables = {}
    if {child.fermi_table, pauli_name} - set(declarations):
        raise ValueError('Missing portable Fermi table asset')
    for name in declarations:
        if not isinstance(name, str) or not name:
            raise ValueError('Nonempty named Fermi table required')
        payload = _asset(declarations[name], base_dir, identities, 'fermi:'+name)
        tables[name] = MappingProxyType(nuclear.load_fermi_table_bytes(payload, name))
    keys = {key for key in child.keys.values() if key is not None and '::' not in key}
    if (set(bindings) != keys or any(not isinstance(value, str) or not value.strip()
                                    for value in bindings.values())):
        raise ValueError('Bindings must name every selected continuous native nuclear XML key exactly')
    defaults, fields = {}, []
    for field, key in child.keys.items():
        if key not in bindings:
            continue
        raw = registry[key] if key in registry else _field_value(child, field)
        if isinstance(raw, (str, bool)):
            raise ValueError('Native continuous XML values must be numeric scalars')
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError('Finite resolved nuclear scalar required')
        coordinate = bindings[key]
        if coordinate in defaults and defaults[coordinate] != value:
            raise ValueError('Tied nuclear coordinates have unequal resolved baselines')
        defaults[coordinate] = value
        fields.append(NuclearField(coordinate, key, field, selected.algorithm, selected.key, _unit(field)))
    table_fields = []
    table_bindings = spec.get('table_bindings', [])
    if not isinstance(table_bindings,list):
        raise ValueError('Fermi table bindings must be an explicit list of selected XML cells')
    seen = set()
    for binding in table_bindings:
        if not isinstance(binding,dict) or set(binding) != {'coordinate','table','pdg','species'}:
            raise ValueError('Exact Fermi table cell binding required')
        coordinate,name,pdg,species = (binding[key] for key in ('coordinate','table','pdg','species'))
        if (not isinstance(coordinate,str) or not coordinate.strip() or type(pdg) is not int or
                species not in ('p','n') or name not in tables or pdg not in tables[name]):
            raise ValueError('Fermi binding must name an existing verified XML table cell')
        identity = name,pdg,species
        if identity in seen:
            raise ValueError('Duplicate Fermi table cell binding')
        seen.add(identity)
        value = tables[name][pdg][int(species=='n')]
        if coordinate in defaults and defaults[coordinate] != value:
            raise ValueError('Tied nuclear/table coordinates have unequal resolved baselines')
        defaults[coordinate] = value
        table_fields.append(TableField(coordinate,name,pdg,species=='n'))
    asset_specs = spec['spectral_assets']
    if not isinstance(asset_specs, dict):
        raise ValueError('Explicit spectral asset map required')
    assets = None
    missing_target_reset=child.flags.get('native_missing_target_reset',False)
    if selected.algorithm.name == 'genie::SpectralFunc' and not missing_target_reset:
        key = f'SpectralFunc:A={target.a};Z={target.z}'
        declaration = asset_specs.get(key)
        if not isinstance(declaration, dict) or set(declaration) != {'density', 'topology'}:
            raise ValueError('Exact-isotope spectral density and topology assets required')
        assets = spectral.load_bytes(*(_asset(declaration[role], base_dir, identities, key+':'+role)
                                     for role in ('density', 'topology')), target)
    if selected.algorithm.name == 'genie::SpectralFunc1d' and not missing_target_reset:
        key = f'SpectralFunc1d:Z={target.z}'
        declaration = asset_specs.get(key)
        if not isinstance(declaration, dict) or set(declaration) != {'momentum', 'removal'}:
            raise ValueError('Same-charge SF1d momentum and removal assets required')
        source = spectral1d.load_bytes(*(_asset(declaration[role], base_dir, identities, key+':'+role)
                                        for role in ('momentum', 'removal')), target)
        assets = sampler.prepare(source)
    empty_algorithm = model_map.select_empty_target().algorithm if model_map else selected.algorithm
    if empty_algorithm.name not in _MODEL_TYPES:
        raise NotImplementedError('Unsupported integral empty-target nuclear model type')
    return ResolvedNuclear(child, model_map, _MODEL_TYPES[empty_algorithm.name],
                           global_selection, _MODEL_TYPES[global_selection.algorithm.name],
                           child.fermi_table, pauli_name, MappingProxyType(tables),
                           tables[child.fermi_table], tables[pauli_name], assets,
                           MappingProxyType(defaults), tuple(fields), tuple(table_fields), MappingProxyType(identities))
