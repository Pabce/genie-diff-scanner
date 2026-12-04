"""Lossless canonical native observed-row archives; preserve original byte hash."""
from pathlib import Path
import gzip,hashlib
from susav2_default_domain_common import BASE,read,sha
from genie_diff_scanner.inventory.native import atomic_json

INDEX=BASE/'observed-node-archives.json'

def node_bytes(path):
    path=Path(path)
    if path.exists():return path.read_bytes()
    archive=Path(str(path)+'.gz');index=read(INDEX);r=index[str(path.resolve())]
    assert r['archive_path']==str(archive.resolve()) and sha(archive)==r['archive_sha256']
    raw=gzip.decompress(archive.read_bytes())
    assert hashlib.sha256(raw).hexdigest()==r['uncompressed_sha256']
    return raw

def canonicalize(path,expected_sha256):
    path=Path(path).resolve();archive=Path(str(path)+'.gz')
    index=read(INDEX) if INDEX.exists() else {}
    if path.exists():
        assert sha(path)==expected_sha256
        raw=path.read_bytes();temporary=Path(str(archive)+'.tmp')
        temporary.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0))
        assert hashlib.sha256(gzip.decompress(temporary.read_bytes())).hexdigest()==expected_sha256
        temporary.replace(archive)
        record=dict(archive_path=str(archive),archive_sha256=sha(archive),uncompressed_sha256=expected_sha256,uncompressed_bytes=len(raw),archive_bytes=archive.stat().st_size,record_format='native_endian_float64:q0,q3,guard_weight,native_density')
        if str(path) in index:assert index[str(path)]==record
        index[str(path)]=record;atomic_json(INDEX,index)
        # The index and canonical compressed bytes are durable before removing
        # the byte-identical raw representation. Incomplete data remain intact.
        path.unlink()
    else:
        record=index[str(path)];assert record['uncompressed_sha256']==expected_sha256
        assert hashlib.sha256(node_bytes(path)).hexdigest()==expected_sha256
    return record
