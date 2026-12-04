import gzip
import json
import pytest

from genie_diff_scanner.parameters.catalogue_query import SourceCatalogue
from genie_diff_scanner.parameters.source_contracts import sha256


def fixture(tmp_path):
    review=tmp_path/'review.json'
    review.write_text(json.dumps({'reads':{'one':{'observable_activity':'active'},
                                         'two':{'observable_activity':'inactive'}}}))
    data=tmp_path/'tune.json.gz'
    with gzip.open(data,'wt') as stream:
        json.dump({'parameters':[
            {'consumer':'parent/Default','key':'Ma','category':'continuous_physics','read':'one'},
            {'consumer':'child/Default','key':'Ma','category':'inactive','read':'two'}]},stream)
    receipt=tmp_path/'tune.receipt.json';receipt.write_text(json.dumps({'sha256':sha256(data)}))
    index=tmp_path/'catalogue-index.json'
    index.write_text(json.dumps({'source_review':{'path':review.name,'sha256':sha256(review)},
        'summary':{},'tunes':[{'tune':'test','path':data.name,'sha256':sha256(data),
                              'receipt':receipt.name,'receipt_sha256':sha256(receipt)}]}))
    (tmp_path/'receipt.json').write_text(json.dumps({'outputs':{index.name:sha256(index)}}))
    return index,data,review


def test_consumer_identity_and_inactive_read_are_preserved(tmp_path):
    index,_,_=fixture(tmp_path);catalogue=SourceCatalogue(index,root=tmp_path)
    assert catalogue.tunes==('test',)
    rows=list(catalogue.parameters('test',key='Ma'))
    assert len(rows)==2 and rows[0]['consumer']!=rows[1]['consumer']
    assert rows[1]['source_contract']['observable_activity']=='inactive'
    assert len(list(catalogue.parameters('test',consumer='parent/Default',key='Ma')))==1
    with pytest.raises(KeyError,match='not in this sealed catalogue'):catalogue.tune('missing')


def test_changed_binding_or_source_review_fails_closed(tmp_path):
    index,data,review=fixture(tmp_path);catalogue=SourceCatalogue(index,root=tmp_path)
    data.write_bytes(b'changed')
    with pytest.raises(ValueError,match='identity changed'):catalogue.tune('test')
    review.write_text('{}')
    with pytest.raises(ValueError,match='identity changed'):SourceCatalogue(index,root=tmp_path)
