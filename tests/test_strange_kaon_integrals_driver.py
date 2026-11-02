import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('kaon_native_driver',ROOT/'scripts/qualify_strange_kaon_integrals_native.py')
driver=importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def test_loaded_image_snapshot_resume_verifies_content_without_overwriting(tmp_path):
    image=tmp_path/'libNative.dylib';image.write_bytes(b'original')
    path=tmp_path/'images.json'
    first=driver.verify_loaded_images([str(image)],path)
    saved=path.read_bytes()
    assert driver.verify_loaded_images([str(image)],path)==first
    assert path.read_bytes()==saved
    image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='membership/content changed'):
        driver.verify_loaded_images([str(image)],path)
    assert path.read_bytes()==saved


def test_loaded_image_snapshot_membership_drift_is_not_silently_replaced(tmp_path):
    a=tmp_path/'libA.dylib';b=tmp_path/'libB.dylib';a.write_bytes(b'a');b.write_bytes(b'b')
    path=tmp_path/'images.json';driver.verify_loaded_images([str(a)],path)
    saved=path.read_bytes()
    with pytest.raises(ValueError,match='membership/content changed'):
        driver.verify_loaded_images([str(a),str(b)],path)
    with pytest.raises(ValueError,match='membership/content changed'):
        driver.verify_loaded_images([],path)
    assert path.read_bytes()==saved
