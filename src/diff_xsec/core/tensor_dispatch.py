"""Common dispatch for the existing checked SuSAv2 point/bin/total profiles."""
from pathlib import Path

from . import mec, susav2, tensor_totals


def relocate_tensor_assets(assets, asset_root):
    if asset_root is None:
        return assets
    root = Path(asset_root).resolve()
    result = []
    for asset in assets:
        path = Path(asset['path'])
        if path.is_absolute():
            result.append(asset)
        else:
            path = (root / path).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Relative tensor path escapes asset_root')
            result.append({**asset, 'path': str(path)})
    return tuple(result)


def compile_tensor_model(spec, *, interaction, observable, numerics=None, free_parameters=None, asset_root=None):
    qe = spec['algorithm'] == 'genie::SuSAv2QELPXSec'
    if qe:
        from ..models.qel_crpa_hybrid import CONFIGS
    if qe and spec['configuration'] in CONFIGS:
        from .microscopic_qe import compile_microscopic_qe
        return compile_microscopic_qe(spec, interaction=interaction, observable=observable,
                                       numerics=numerics, free_parameters=free_parameters, asset_root=asset_root)
    if qe and observable == tensor_totals.OBSERVABLE and 'source_recipe' in spec:
        from .tensor_qe_rectangle import compile_qe_rectangle
        return compile_qe_rectangle(spec, interaction=interaction, numerics=numerics,
                                    free_parameters=free_parameters, asset_root=asset_root)
    if observable == tensor_totals.OBSERVABLE:
        factory = tensor_totals.compile_susav2_qe_total if qe else tensor_totals.compile_susav2_mec_total
        measure = tensor_totals.qe_total.MEASURE if qe else tensor_totals.mec_total.MEASURE
        options = {}
    elif observable in (susav2.POINT_OBSERVABLE, susav2.BIN_OBSERVABLE):
        factory = susav2.compile_susav2_qe if qe else mec.compile_susav2_mec
        if observable == susav2.POINT_OBSERVABLE:
            measure = susav2.point.MEASURE if qe else mec.child.MEASURE
        else:
            measure = susav2.bins.MEASURE if qe else mec.child.PROJECTION_MEASURE
        options = {'observable': observable}
    else:
        raise NotImplementedError('No common SuSAv2 adapter for this observable')
    spec = {**spec, 'assets': relocate_tensor_assets(spec['assets'], asset_root)}
    return factory(spec, interaction=interaction, measure=measure, numerics=numerics,
                   free_parameters=free_parameters, **options)
