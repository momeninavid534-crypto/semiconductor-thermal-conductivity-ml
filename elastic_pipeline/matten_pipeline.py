import atexit
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from pymatgen.core.elasticity import ElasticTensor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'data' / 'matten_project_cache'
PYTHON = Path(os.environ.get('MATTEN_PYTHON', str(ROOT.parent / 'matten_env' / 'Scripts' / 'python.exe')))
MODEL = Path(os.environ.get('MATTEN_MODEL_DIR', str(Path.home() / 'matten_project_official' / 'pretrained' / '20230627'))) / 'model_final.ckpt'
CONFIG = MODEL.with_name('config_final.yaml')


def matrix_quality(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (6, 6) or not np.isfinite(matrix).all():
        raise ValueError('elastic tensor must be a finite 6x6 matrix')
    asymmetry = float(np.max(np.abs(matrix - matrix.T)))
    if asymmetry / max(float(np.max(np.abs(matrix))), 1e-12) > 0.05:
        raise ValueError('elastic tensor asymmetry exceeds 5%')
    matrix = (matrix + matrix.T) / 2
    return matrix, float(np.linalg.eigvalsh(matrix).min()), asymmetry


def moduli(matrix):
    tensor = ElasticTensor.from_voigt(matrix)
    values = {'b_v': float(tensor.k_voigt), 'b_r': float(tensor.k_reuss),
              'g_v': float(tensor.g_voigt), 'g_r': float(tensor.g_reuss)}
    values['k_vrh'] = (values['b_v'] + values['b_r']) / 2
    values['g_vrh'] = (values['g_v'] + values['g_r']) / 2
    if not all(np.isfinite(value) and value > 0 for value in values.values()):
        raise ValueError('elastic moduli are not finite and positive')
    return values


def ieee_matrix(value):
    if value is None:
        return None
    matrix = value.get('ieee_format') if isinstance(value, dict) else getattr(value, 'ieee_format', None)
    if matrix is None:
        raise ValueError('MP tensor does not contain IEEE-format values')
    return matrix


class ElasticPipeline:
    def __init__(self, recompute=False):
        self.recompute = recompute
        self.worker = None
        self.model_signature = None
        self.records, self.unstable, self.failed = [], [], []
        CACHE.mkdir(parents=True, exist_ok=True)
        self.table_rows = self._read_rows(ROOT / 'data' / 'matten_elastic_summary.csv')
        self.unstable_rows = self._read_rows(ROOT / 'data' / 'matten_unstable.csv')
        self.failure_rows = self._read_rows(ROOT / 'data' / 'matten_elastic_failures.csv')
        if not self.table_rows:
            for path in CACHE.glob('mp-*.json'):
                try:
                    record = json.loads(path.read_text(encoding='utf-8'))
                    matrix, _, _ = matrix_quality(record['tensor_GPa'])
                    material_id = str(record['mp_id'])
                    self.table_rows[material_id] = {
                        **record, **{f'c{row+1}{col+1}': float(matrix[row, col])
                                     for row in range(6) for col in range(row, 6)}}
                    if not record['stable']:
                        self.unstable_rows[material_id] = {
                            'name': record['name'], 'mp_id': material_id,
                            'source': record['source'],
                            'min_eigenvalue_GPa': record['min_eigenvalue_GPa']}
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        self.pending_writes = 0
        atexit.register(self.close)

    @staticmethod
    def _read_rows(path):
        if not path.exists():
            return {}
        try:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames or 'mp_id' not in reader.fieldnames:
                    raise ValueError('missing mp_id column')
                rows = {row['mp_id']: row for row in reader}
                if any('\x00' in str(value) for row in rows.values() for value in row.values()):
                    raise ValueError('file contains null bytes')
                return rows
        except (ValueError, UnicodeError, csv.Error, KeyError) as error:
            backup = path.with_name(path.name + f'.corrupt-{time.time_ns()}')
            shutil.copy2(path, backup)
            print(f'Corrupt table preserved at {backup}; it will be rebuilt where possible: {error}', flush=True)
            return {}

    def has_matching_cache(self, material_id, structure):
        path = CACHE / f'{material_id}.json'
        if self.recompute or not path.is_file():
            return False
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
            if record.get('source') != 'MatTen':
                return False
            matrix_quality(record['tensor_GPa'])
            return record.get('fingerprint') == self.fingerprint(structure, 'MatTen', None)
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def select_materials(self, docs, elasticity_map, query_failed, names, limit=30):
        mp_docs, groups, rejected = [], {}, []
        for doc in docs:
            material_id = str(doc.material_id)
            if material_id in query_failed:
                continue
            if elasticity_map.get(material_id) is not None:
                mp_docs.append(doc)
                continue
            try:
                structure = doc.structure
                if structure is None or not len(structure) or not structure.is_ordered:
                    raise ValueError('missing, empty, or disordered crystal structure')
                system = SpacegroupAnalyzer(structure, symprec=0.01).get_crystal_system()
                cached = self.has_matching_cache(material_id, structure)
                rank = hashlib.sha256(('matten-pilot-2026:' + material_id).encode()).hexdigest()
                groups.setdefault(system, []).append((not cached, rank, material_id, doc))
            except Exception as error:
                self.failure(names.get(material_id, material_id), material_id, str(error))
                rejected.append(material_id)
        selected, manifest = list(mp_docs), []
        for system in sorted(groups):
            candidates = sorted(groups[system], key=lambda item: (item[0], item[1], item[2]))
            chosen = candidates[:limit]
            print(f'{system}: {len(chosen)}/{len(candidates)} selected; '
                  f'{sum(not item[0] for item in chosen)} cached', flush=True)
            for uncached, _, material_id, doc in chosen:
                selected.append(doc)
                manifest.append({'mp_id': material_id, 'name': names.get(material_id, material_id),
                                 'crystal_system': system, 'cached': not uncached})
        self._write_csv(ROOT / 'data' / 'matten_pilot_selection.csv',
                        ['mp_id', 'name', 'crystal_system', 'cached'], manifest)
        print(f'MP tensors: {len(mp_docs)}; MatTen pilot: {len(manifest)}; '
              f'invalid structures: {len(rejected)}', flush=True)
        return selected

    def fingerprint(self, structure, source, mp_matrix):
        inputs = {'structure': structure.as_dict(), 'source': source, 'format': 1,
                  'axes': 'IEEE', 'units': 'GPa'}
        if source == 'MP':
            inputs['tensor'] = np.asarray(mp_matrix, dtype=float).tolist()
        else:
            if self.model_signature is None:
                self.model_signature = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in (MODEL, CONFIG)}
            inputs['model'] = self.model_signature
        return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode('utf-8')).hexdigest()

    def calculate(self, structure):
        if self.worker is None or self.worker.poll() is not None:
            if not PYTHON.is_file():
                raise FileNotFoundError(f'MatTen Python not found: {PYTHON}')
            environment = os.environ.copy()
            environment.update({'PYTHONIOENCODING': 'utf-8', 'PYTHONWARNINGS': 'ignore'})
            self.worker = subprocess.Popen([str(PYTHON), '-u', str(ROOT / 'matten_worker.py')],
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           text=True, encoding='utf-8', env=environment)
        self.worker.stdin.write(json.dumps({'structure': structure.as_dict()}) + '\n')
        self.worker.stdin.flush()
        response = self.worker.stdout.readline()
        if not response:
            raise RuntimeError(f'MatTen worker stopped (exit code {self.worker.poll()})')
        result = json.loads(response)
        if 'error' in result:
            raise ValueError(result['error'])
        return result['tensor_GPa']

    def close(self):
        if self.worker is not None:
            if self.worker.poll() is None:
                self.worker.stdin.close()
                try:
                    self.worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.worker.terminate()
                    self.worker.wait(timeout=10)
            self.worker = None

    def resolve(self, material_id, name, structure, mp_tensor):
        material_id = str(material_id)
        if not re.fullmatch(r'mp-\d+', material_id) or material_id == 'mp-0':
            raise ValueError('invalid Materials Project ID')
        if structure is None or not structure.is_ordered or not len(structure):
            raise ValueError('missing, empty, or disordered crystal structure')
        mp_matrix = ieee_matrix(mp_tensor)
        source = 'MP' if mp_matrix is not None else 'MatTen'
        fingerprint = self.fingerprint(structure, source, mp_matrix)
        path = CACHE / f'{material_id}.json'
        record = None
        if path.exists() and not self.recompute:
            try:
                previous = json.loads(path.read_text(encoding='utf-8'))
                matrix_quality(previous['tensor_GPa'])
                if previous.get('fingerprint') == fingerprint:
                    record = previous
            except (OSError, ValueError, KeyError, TypeError) as error:
                backup = path.with_name(path.name + f'.corrupt-{time.time_ns()}')
                shutil.copy2(path, backup)
                print(f'Corrupt cache preserved at {backup}; recalculating: {error}', flush=True)
        if record is None:
            started = time.perf_counter()
            if source == 'MP':
                matrix = mp_matrix
            else:
                print(f'Predicting elasticity for {name} ({material_id}) with MatTen...', flush=True)
                matrix = self.calculate(structure)
            matrix, minimum, asymmetry = matrix_quality(matrix)
            record = {'mp_id': material_id, 'name': str(name), 'source': source,
                      'fingerprint': fingerprint, 'tensor_GPa': matrix.tolist(),
                      'min_eigenvalue_GPa': minimum, 'asymmetry_max_GPa': asymmetry,
                      'stable': bool(minimum > 1e-6), 'runtime_seconds': time.perf_counter() - started,
                      'model': 'MatTen 20230627' if source == 'MatTen' else None,
                      'model_sha256': self.model_signature if source == 'MatTen' else None}
            if record['stable']:
                record['moduli'] = moduli(matrix)
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding='utf-8')
            os.replace(temporary, path)
        self.records.append(record)
        self.failure_rows.pop(material_id, None)
        self.unstable_rows.pop(material_id, None)
        self.table_rows[material_id] = {**record, **{f'c{row+1}{col+1}': record['tensor_GPa'][row][col]
                                    for row in range(6) for col in range(row, 6)}}
        if not record['stable']:
            item = {'name': name, 'mp_id': material_id, 'source': source,
                    'min_eigenvalue_GPa': record['min_eigenvalue_GPa']}
            self.unstable.append(item)
            self.unstable_rows[material_id] = item
        self.write_tables()
        return record

    def failure(self, name, material_id, error):
        item = {'name': name, 'mp_id': material_id, 'reason': str(error)}
        self.failed.append(item)
        self.failure_rows[str(material_id)] = item
        self.table_rows.pop(str(material_id), None)
        self.unstable_rows.pop(str(material_id), None)
        self.write_tables()

    def write_tables(self, force=False):
        self.pending_writes += 1
        if not force and self.pending_writes < 25:
            return
        self.pending_writes = 0
        fields = ['name', 'mp_id', 'source', 'stable', 'min_eigenvalue_GPa', 'runtime_seconds']
        fields += [f'c{row+1}{col+1}' for row in range(6) for col in range(row, 6)]
        self._write_csv(ROOT / 'data' / 'matten_elastic_summary.csv', fields, self.table_rows.values())
        self._write_csv(ROOT / 'data' / 'matten_unstable.csv',
                        ['name', 'mp_id', 'source', 'min_eigenvalue_GPa'], self.unstable_rows.values())
        self._write_csv(ROOT / 'data' / 'matten_elastic_failures.csv',
                        ['name', 'mp_id', 'reason'], self.failure_rows.values())

    @staticmethod
    def _write_csv(path, fields, rows):
        temporary = path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
