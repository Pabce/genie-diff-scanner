"""Resolve a GENIE tune's XML into plain parameter dictionaries.

This follows GENIE's own rules, read from Framework/Utils/XmlParserUtils.cxx
and Framework/Algorithm/Algorithm.cxx of the pinned checkout:

* An XML file is taken whole from the first directory that has it, searching
  the tune directory (``config/G18_10a/G18_10a_02_11a``), then the model
  configuration directory (``config/G18_10a``), then ``config``.
* An algorithm's value for a key comes from, in order of precedence: the
  ``Tunable`` set of CommonParam.xml, the named parameter set, the algorithm's
  ``Default`` set, then the CommonParam sets the algorithm lists.

Nothing here needs GENIE or ROOT at run time; it only reads the XML tree.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from ..genie_paths import genie_config_root

DEFAULT_CONFIG_ROOT = genie_config_root()


def _convert(kind, text, delim):
    text = (text or "").strip()
    if kind in ("double", "float"):
        return float(text)
    if kind == "int":
        return int(text)
    if kind == "bool":
        return text.lower() in ("true", "1", "yes")
    if kind and kind.startswith("vec-"):
        items = [t.strip() for t in text.split(delim or ";") if t.strip()]
        return tuple(_convert(kind[4:], t, None) for t in items)
    return text


@lru_cache(maxsize=None)
def _param_sets(path):
    sets = {}
    for node in ET.parse(path).getroot().iter("param_set"):
        values = {}
        for p in node.iter("param"):
            values[p.get("name")] = _convert(p.get("type"), p.text, p.get("delim"))
        sets[node.get("name")] = values
    return sets


def split_algorithm(value):
    """'genie::NievesQELCCPXSec/Dipole' -> ('genie::NievesQELCCPXSec', 'Dipole')."""
    name, _, config = value.partition("/")
    return name.strip(), (config.strip() or "Default")


@dataclass(frozen=True)
class ResolvedTune:
    name: str
    config_root: Path = DEFAULT_CONFIG_ROOT
    search_path: tuple = field(default=(), compare=False)

    def file(self, basename):
        for directory in self.search_path:
            candidate = directory / basename
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"{basename} not found for tune {self.name}")

    def sets(self, basename):
        return _param_sets(str(self.file(basename)))

    def common(self, set_name):
        """One parameter set of CommonParam.xml as the tune sees it."""
        return dict(self.sets("CommonParam.xml")[set_name])

    def algorithm(self, name, config="Default"):
        """Every key an algorithm instance sees, merged with GENIE's precedence."""
        if "/" in name:
            name, config = split_algorithm(name)
        sets = self.sets(name.replace("genie::", "") + ".xml")
        if config not in sets:
            raise KeyError(f"{name} has no parameter set {config!r}")
        local = dict(sets.get("Default", {}))
        local.update(sets[config])
        merged = {}
        common_lists = [v for k, v in local.items() if k.startswith("Common") and isinstance(v, str)]
        for listing in common_lists:
            for set_name in reversed([s.strip() for s in listing.split(",") if s.strip()]):
                merged.update(self.common(set_name))
        merged.update(local)
        merged.update(self.sets("CommonParam.xml").get("Tunable", {}))
        return merged

    def model(self, generator):
        """(algorithm, config) selected as the cross-section model of a generator."""
        value = self.sets("ModelConfiguration.xml")["Default"][f"XSecModel@genie::EventGenerator/{generator}"]
        return split_algorithm(value)

    def nuclear_model(self, target=None):
        sets = self.sets("ModelConfiguration.xml")["Default"]
        value = sets.get(f"NuclearModel@Pdg={target}") if target else None
        return split_algorithm(value or sets["NuclearModel"])

    def generators(self, list_name="Default"):
        """Generator names of an event-generator list, e.g. ('QEL-CC', 'RES-CC', ...)."""
        basename = "TuneGeneratorList.xml" if list_name == "Default" else "EventGeneratorListAssembler.xml"
        entries = self.sets(basename)[list_name]
        count = entries["NGenerators"]
        return tuple(split_algorithm(entries[f"Generator-{i}"])[1] for i in range(count))


def resolve_tune(name, config_root=None):
    """Locate a tune such as 'G18_10a_02_11a' or 'AR23_20i_00_000' under a GENIE config tree."""
    root = Path(config_root) if config_root else DEFAULT_CONFIG_ROOT
    parts = name.split("_")
    if len(parts) != 4:
        raise ValueError(f"Tune name must look like G18_10a_02_11a, got {name!r}")
    cmc = root / "_".join(parts[:2])
    if not root.is_dir():
        raise FileNotFoundError(f"No GENIE configuration tree at {root}: unpack the data bundle into genie-ref/ "
                                f"or set GENIE_DIFF_SCANNER_GENIE_ROOT (docs/INSTALL.md)")
    if not cmc.is_dir():
        raise FileNotFoundError(f"No model configuration directory {cmc}")
    tuned = cmc / name
    if not tuned.is_dir() and parts[2:] != ["00", "000"]:
        raise FileNotFoundError(f"No tuned parameter directory {tuned}")
    path = tuple(d for d in (tuned, cmc, root) if d.is_dir())
    return ResolvedTune(name=name, config_root=root, search_path=path)
