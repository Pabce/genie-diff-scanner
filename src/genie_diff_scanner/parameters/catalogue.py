"""Join native configuration resolution with XML declarations and provenance.

Registry presence and configured reachability do not establish runtime activity.
Identities include the consumer configuration; equal names are not merged.
"""
from collections import Counter, defaultdict
from pathlib import Path
import re
from xml.parsers import expat
import xml.etree.ElementTree as ET


def declarations(path):
    """Keep source lines and non-registry leaf data, including kF tables."""
    parser = expat.ParserCreate()
    stack, rows = [], []

    def start(tag, attrs):
        if stack:
            stack[-1]['children'] += 1
        stack.append(dict(tag=tag, attrs=attrs, line=parser.CurrentLineNumber,
                          children=0, text=[]))

    def end(tag):
        node = stack.pop()
        if node['children']:
            return
        ancestors = stack + [node]
        location = '/'.join(n['tag'] + ''.join(f'[@{k}={v!r}]' for k, v in sorted(n['attrs'].items()))
                            for n in ancestors)
        sets = [n['attrs'].get('name', '').strip() for n in stack if n['tag'] == 'param_set']
        rows.append(dict(source=str(Path(path).resolve()), line=node['line'], location=location,
                         param_set=sets[-1] if sets else None, tag=tag, attributes=node['attrs'],
                         **{k:v.strip() for k,v in node['attrs'].items() if k in ('name','type','importfile')},
                         text=' '.join(''.join(node['text']).split()),
                         kind='registry_declaration' if tag == 'param' and sets else 'xml_leaf'))

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = lambda text: stack[-1]['text'].append(text) if stack else None
    # Refuse external entities: catalogue discovery must never fetch resources.
    parser.ExternalEntityRefHandler = lambda *args: 0
    parser.Parse(Path(path).read_bytes(), True)
    return rows


def matches(declaration, key):
    name, kind = declaration.get('name', ''), declaration.get('type', '')
    if key == name:
        return True
    if kind.startswith('vec-'):
        return key == f'N{name}s' or re.fullmatch(re.escape(name)+r'-\d+', key) is not None
    if kind.startswith('mat-'):
        return key in (f'Nrow{name}s', f'Ncol{name}s') or re.fullmatch(re.escape(name)+r'-\d+-\d+', key) is not None
    return False


def source_reads(text,source):
    """Broad lexical candidates, including vectors/matrices and registry reads.

    No preprocessor, inheritance or runtime activity claim. Keep computed keys
    visible instead of treating string-literal matches as an exhaustive list.
    """
    pattern=r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/'
    clean=re.sub(pattern,lambda m:re.sub(r'[^\n]',' ',m[0]) if m[0].startswith(('//','/*')) else m[0],text)
    reads=[]
    calls=r'\b(GetParam(?:Def|Vect|Mat|MatSym|VectKeys|MatKeys)?|SubAlg|CommonList|GetDouble|GetInt|GetBool|GetString|GetAlg)\s*(?:<[^;{}]*?>)?\s*\('
    for match in re.finditer(calls,clean):
        tail=clean[match.end():];key=re.match(r'\s*"([^"\n]+)"',tail)
        reads.append(dict(source=source,line=clean.count('\n',0,match.start())+1,call=match[1],
                          literal_key=key[1] if key else None,expression_preview=' '.join(tail[:200].split())[:180],
                          review_status='lexical_candidate_not_runtime_activity'))
    return reads


def configured_graph(raw):
    """Traverse declarative alg edges, including alternatives and FSI modules."""
    seen, pending, missing, edges = set(), ['@generator_list'], set(), []
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        node = raw['resolved'].get(name)
        if node is None:
            missing.add(name)
            continue
        for key, value in node['registry'].items():
            if key.startswith('XSecModel@') and key != 'XSecModel@'+name:
                continue
            if value['type'] == 'alg':
                target = value['value']['name'] + '/' + value['value']['config']
                edges.append(dict(parent=name, child=target, key=key))
                pending.append(target)
    return seen, edges, sorted(missing)


def build(raw):
    paths = {name: str(Path(p).resolve()) for name, p in raw['resolved_xml'].items() if p and Path(p).is_file()}
    docs, parse_failures = {}, {}
    for path in sorted(set(paths.values())):
        try:
            docs[path] = declarations(path)
        except expat.ExpatError as error:
            parse_failures[path] = str(error)
    mapping = {'GlobalParameterList': 'ModelConfiguration.xml', 'TuneGeneratorList': 'TuneGeneratorList.xml'}
    for master in ('master_config.xml', 'reweight_master_config.xml'):
        if master in paths:
            for entry in ET.parse(paths[master]).getroot().findall('config'):
                mapping.setdefault(entry.attrib['alg'].strip(), (entry.text or '').strip())
    for registry in raw['pool']:
        prefix = registry.split('/', 1)[0]
        if prefix.startswith('Common') and prefix.endswith('List'):
            mapping[prefix] = prefix[:-4] + '.xml'
    by_registry = {}
    for name in raw['pool']:
        prefix, param_set = name.split('/', 1)
        source = paths.get(mapping.get(prefix, ''))
        by_registry[name] = [d for d in docs.get(source, []) if d['param_set'] == param_set]
    reachable, edges, missing = configured_graph(raw)
    rows = []
    nodes = dict(raw['resolved'])
    nodes.update({'pool:'+name:dict(layers=[name], registry=values) for name,values in raw['pool'].items()})
    for consumer, node in sorted(nodes.items()):
        for key, value in node['registry'].items():
            layers = [name for name in node['layers'] if key in raw['pool'][name]]
            if not layers:
                raise ValueError(f'No native source layer for {consumer}:{key}')
            # Append semantics and first-wins provenance are checked against the
            # actual summary from Algorithm::GetConfig, not inferred values.
            if raw['pool'][layers[0]][key] != value:
                raise ValueError(f'Native precedence mismatch: {consumer}:{key}')
            candidates = [d for d in by_registry[layers[0]] if matches(d, key)]
            rows.append(dict(id=consumer+'::'+key, consumer=consumer, key=key, **value,
                             consumer_kind='pool_registry' if consumer.startswith('pool:') else 'resolved_configuration',
                             winning_registry=layers[0], shadowed_registries=layers[1:],
                             xml_sources=candidates,
                             origin_status='unique_declaration' if len(candidates)==1 else 'ambiguous' if candidates else 'unmapped',
                             configured_reachable=consumer in reachable,
                             activity='unreviewed_not_an_execution_trace',
                             category={'double':'continuous_candidate', 'int':'integer_control', 'bool':'discrete_switch',
                                       'alg':'algorithm_selector', 'string':'string_or_asset_selector'}.get(value['type'],'opaque')))
    counts = dict(Counter(row['category'] for row in rows))
    return dict(schema_version=1, tune=raw['tune'], generator_list=raw['generator_list'],
                scope=raw['scope'], xml_search_path=raw['xml_search_path'],
                parameters=rows, declarations=[d for v in docs.values() for d in v],
                configured_edges=edges, unresolved_configured_references=missing,
                resolution_failures=raw.get('resolution_failures', {}),
                xml_parse_failures=parse_failures,
                counts=dict(pool_registries=len(raw['pool']), resolved_configurations=len(raw['resolved']),
                            occurrences=len(rows), distinct_keys=len({r['key'] for r in rows}),
                            configured_reachable_configurations=len(reachable)-len(missing),
                            xml_files=len(docs), xml_declarations=sum(map(len, docs.values())), categories=counts,
                            origin_status=dict(Counter(r['origin_status'] for r in rows))),
                limitations=['Configuration catalogue, not probe/target-specific runtime activity.',
                             'Concrete LoadConfig mutations and dynamic factory calls require model-specific runtime audits.',
                             'Continuous candidates include numerical settings; units/domains/physics roles require review.',
                             'Non-registry XML leaves are inventoried, not assigned fabricated registry consumers.'])
