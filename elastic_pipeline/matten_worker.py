import contextlib
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

model_dir = os.environ.get('MATTEN_MODEL_DIR', str(Path.home() / 'matten_project_official' / 'pretrained' / '20230627'))
temporary_root = os.environ.get('MATTEN_TEMP_DIR')
if temporary_root is None and os.name == 'nt':
    temporary_root = str(Path(os.environ.get('SystemDrive', 'C:') + '/') / 'matten_tmp')
if temporary_root:
    Path(temporary_root).mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = temporary_root

with contextlib.redirect_stdout(sys.stderr):
    import numpy as np
    import torch
    from pymatgen.analysis.elasticity import ElasticTensor
    from pymatgen.core import Structure
    from matten.predict import check_species, evaluate, get_data_loader, get_pretrained_config, get_pretrained_model

    torch.set_num_threads(1)
    model = get_pretrained_model(model_dir)
    config = get_pretrained_config(model_dir)

for line in sys.stdin:
    try:
        request = json.loads(line)
        with contextlib.redirect_stdout(sys.stderr):
            structure = Structure.from_dict(request['structure'])
            check_species(model, [structure])
            loader = get_data_loader([structure], model_dir, batch_size=1)
            predictions = evaluate(model, loader,
                                   tensor_target_name=config['data']['tensor_target_name'],
                                   tensor_target_formula=config['data']['tensor_target_formula'])
            if loader.dataset.failed_entries or len(predictions) != 1:
                raise ValueError('MatTen could not process this structure')
            tensor = ElasticTensor(predictions[0].detach().cpu().numpy())
            matrix = np.asarray(tensor.convert_to_ieee(structure).voigt, dtype=float)
        response = {'tensor_GPa': matrix.tolist()}
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        response = {'error': f'{type(error).__name__}: {error}'}
    print(json.dumps(response, allow_nan=False), flush=True)
