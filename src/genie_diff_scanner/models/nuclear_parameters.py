"""Names for every continuous leaf of the nuclear inelastic parameter tree."""
from genie_diff_scanner.models.inelastic_parameters import BINDINGS,binding as elementary_binding
from genie_diff_scanner.models.nuclear_c12 import UNSUPPORTED

ALIASES=dict(BINDINGS,**{
    'C12-mass':('nuclear','target_mass'),
    'B11-mass':('nuclear','remnant_masses',0),'C11-mass':('nuclear','remnant_masses',1),
    'C12-density-a':('nuclear','density_a'),'C12-density-alpha':('nuclear','density_alpha'),
    'NUCL-R0':('nuclear','r0'),'hbarc':('nuclear','hbarc'),
    'EM-Q2-min':('common','q2_min'),
})


def _paths(obj,path=()):
    if hasattr(obj,'_fields'):
        for name in obj._fields:yield from _paths(getattr(obj,name),path+(name,))
    elif isinstance(obj,tuple):
        for i,x in enumerate(obj):yield from _paths(x,path+(i,))
    else:yield path,obj


def _name(path):
    return '.'.join(map(str,path))


def items(p):
    """Stable explicit field names, including non-XML constants and coefficients."""
    return tuple((_name(path),value) for path,value in _paths(p))


def binding(p,name):
    if name in ALIASES:return ALIASES[name]
    for path,_ in _paths(p):
        if _name(path)==name:return path
    if name in UNSUPPORTED:raise NotImplementedError(name+': '+UNSUPPORTED[name])
    return elementary_binding(name) # retains inactive/discrete diagnostics


def get(p,name):
    value=p
    for key in binding(p,name):value=getattr(value,key) if isinstance(key,str) else value[key]
    return value


def replace(p,name,value):
    def edit(obj,path):
        if not path:return value
        key=path[0]
        if isinstance(key,str):return obj._replace(**{key:edit(getattr(obj,key),path[1:])})
        seq=list(obj);seq[key]=edit(seq[key],path[1:]);return tuple(seq)
    return edit(p,binding(p,name))
