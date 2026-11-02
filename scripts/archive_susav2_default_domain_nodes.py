#!/usr/bin/env python3
"""Canonicalize completed full-domain chunks without changing native receipts."""
from susav2_default_domain_common import BASE,read,slot
from susav2_default_domain_archives import canonicalize

for folder in ('fixed-native-v1','fixed-native-tiered-v1'):
    records=sorted((BASE/folder).glob('*/chunk-[0-9][0-9][0-9].json'))
    for i,path in enumerate(records):
        r=read(path);assert r['passed']
        with slot(f'archive completed {folder} chunk {i+1}/{len(records)}'):
            a=canonicalize(r['nodes_path'],r['nodes_sha256'])
        print('Canonical observed-node archive verified',a['archive_path'],a['archive_bytes'],flush=True)
