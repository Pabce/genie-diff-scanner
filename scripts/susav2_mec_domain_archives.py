"""Canonical lossless native row archives with original byte identities."""
from pathlib import Path
import gzip,hashlib
from susav2_mec_domain_common import BASE,read,sha
from genie_diff_scanner.inventory.native import atomic_json
INDEX=BASE/'observed-node-archives.json'
def node_bytes(path):
    path=Path(path)
    if path.exists():return path.read_bytes()
    record=read(INDEX)[str(path.resolve())];archive=Path(record['archive_path'])
    assert sha(archive)==record['archive_sha256']
    raw=gzip.decompress(archive.read_bytes());assert hashlib.sha256(raw).hexdigest()==record['uncompressed_sha256']
    return raw
def canonicalize(path,expected):
    path=Path(path).resolve();index=read(INDEX) if INDEX.exists() else {};archive=Path(str(path)+'.gz')
    raw=node_bytes(path);assert hashlib.sha256(raw).hexdigest()==expected
    if path.exists():
        temporary=Path(str(archive)+'.tmp');temporary.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0))
        assert hashlib.sha256(gzip.decompress(temporary.read_bytes())).hexdigest()==expected
        temporary.replace(archive)
        record=dict(archive_path=str(archive),archive_sha256=sha(archive),uncompressed_sha256=expected,uncompressed_bytes=len(raw),archive_bytes=archive.stat().st_size,record_format='native_endian_float64:q0,q3,guard_weight,native_density')
        if str(path) in index:assert index[str(path)]==record
        index[str(path)]=record;atomic_json(INDEX,index);path.unlink()
    else:record=index[str(path)]
    return record
