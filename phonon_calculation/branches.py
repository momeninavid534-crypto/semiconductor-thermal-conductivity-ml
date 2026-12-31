import argparse
import gc
import types
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[variable]='2'
import numpy as np

ROOT=Path(os.environ.get('PHONON_ROOT','.')).resolve()
OUTPUT=ROOT/'OMAT_results'
MODEL=ROOT/'mace_models/mace_omat_medium.model'
STRUCTURES=ROOT/'E1.1/mp_structure_cache'
MODEL_SHA='d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a'
FEATURES='E_ac min_ac max_ac E_op min_op max_op E_total share_ac share_op N_op'.split()

def fingerprint(key):
    content=(STRUCTURES/(key+'.json')).read_bytes()
    return hashlib.sha256(b'OMAT-300K-8x8x8-2x2x2-0.01-FIRE0.005-v1'+MODEL_SHA.encode()+content).hexdigest()

def save_json(path,record):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record,allow_nan=False,ensure_ascii=False),encoding='utf8')
    temporary.replace(path)

def summarize(freq,weights):
    if not np.isfinite(freq).all() or weights.sum()!=512 or freq.shape[0]!=len(weights):
        raise ValueError('Invalid mesh')
    count=freq.shape[1]-3
    values=dict(N_op=count,min_ac=float(freq[:,:3].min()),max_ac=float(freq[:,:3].max()))
    if count:
        values.update(min_op=float(freq[:,3:].min()),max_op=float(freq[:,3:].max()))
    if freq.min()<=0:
        return dict(values,phonon_status='imaginary')
    quantum=freq*.004135667696
    thermal=np.average(quantum/np.expm1(quantum/(300*8.617333262145e-5)),weights=weights,axis=0)
    acoustic=float(thermal[:3].sum())
    optical=float(thermal[3:].sum())
    total=acoustic+optical
    return dict(values,phonon_status='ok',E_ac=acoustic,E_op=optical,E_total=total,
                share_ac=acoustic/total,share_op=optical/total)

def calculator_for(device,chunk):
    import torch
    from mace.calculators import mace_mp
    from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
    torch.set_num_threads(2)
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else 'cpu'
    calculator=mace_mp(model=str(MODEL),device=device,default_dtype='float64')
    def limited(original):
        def forward(nodes,edges,weights):
            if len(nodes)<=chunk:
                return original(nodes,edges,weights)
            pieces=zip(nodes.split(chunk),edges.split(chunk),weights.split(chunk))
            with set_checkpoint_early_stop(False):
                return torch.cat([checkpoint(original,*part,use_reentrant=False) for part in pieces])
        return forward
    for block in calculator.models[0].interactions:
        block.conv_tp.forward=limited(block.conv_tp.forward)
    return calculator

def calculate(key,calculator):
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from ase import Atoms
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    source=json.loads((STRUCTURES/(key+'.json')).read_bytes())
    if str(source.get('material_id',key))!=key:
        raise ValueError('Structure ID mismatch')
    initial=SpacegroupAnalyzer(Structure.from_dict(source['structure']),symprec=.01)
    primitive=initial.get_primitive_standard_structure()
    atoms=Atoms(symbols=[site.specie.symbol for site in primitive],cell=primitive.lattice.matrix,
                scaled_positions=primitive.frac_coords,pbc=True,calculator=calculator)
    optimizer=FIRE(FrechetCellFilter(atoms),logfile=None)
    if not optimizer.run(fmax=.005,steps=800):
        raise RuntimeError('FIRE failed to converge in 800 steps')
    relaxed=Structure(atoms.cell.array,atoms.get_chemical_symbols(),atoms.get_scaled_positions())
    group=SpacegroupAnalyzer(relaxed,symprec=.01).get_space_group_number()
    cell=PhonopyAtoms(symbols=atoms.get_chemical_symbols(),cell=atoms.cell.array,
                      scaled_positions=atoms.get_scaled_positions())
    phonon=Phonopy(cell,supercell_matrix=np.eye(3,dtype=int)*2,primitive_matrix=np.eye(3))
    phonon.generate_displacements(distance=.01,is_plusminus='auto')
    forces=[]
    for sample in phonon.supercells_with_displacements:
        displaced=Atoms(symbols=sample.symbols,cell=sample.cell,
                        scaled_positions=sample.scaled_positions,pbc=True,calculator=calculator)
        forces.append(displaced.get_forces())
    phonon.forces=np.asarray(forces)
    phonon.produce_force_constants(calculate_full_force_constants=len(atoms)<=32)
    phonon.symmetrize_force_constants(show_drift=False)
    if len(atoms)<=32:
        phonon.run_mesh([8]*3,is_gamma_center=False)
        values=summarize(phonon.mesh.frequencies,phonon.mesh.weights)
    else:
        points=(np.indices((8,8,8)).reshape(3,-1).T+.5)/8
        parts=[phonon.run_qpoints(part).frequencies.copy() for part in np.split(points,128)]
        values=summarize(np.concatenate(parts),np.ones(512,dtype=int))
    return dict(values,initial_sg=initial.get_space_group_number(),final_sg=group,steps=optimizer.nsteps,
                mp_id=key,signature=fingerprint(key))

def streamed(self,node_attrs,node_feats,edge_attrs,edge_feats,edge_index,cutoff=None,
             lammps_class=None,lammps_natoms=(0,0),first_layer=False):
    import torch
    from torch.utils.checkpoint import checkpoint,set_checkpoint_early_stop
    assert lammps_class is None and not hasattr(self,'conv_fusion')
    residual = type(self).__name__=='RealAgnosticDensityResidualInteractionBlock'
    skip = self.skip_tp(node_feats,node_attrs) if residual else None
    nodes = self.linear_up(node_feats)
    def part(features,attrs,senders,radial,cut):
        weights=self.conv_tp_weights(radial)
        rho=torch.tanh(self.density_fn(radial)**2)
        if cut is not None:
            weights=weights*cut
            rho=rho*cut
        return self.conv_tp(features[senders],attrs,weights),rho
    message=None
    for start in range(0,edge_index.shape[1],128):
        region=slice(start,start+128)
        senders,receivers=edge_index[:,region]
        with set_checkpoint_early_stop(False):
            values,rho=checkpoint(part,nodes,edge_attrs[region],senders,edge_feats[region],
                                  None if cutoff is None else cutoff[region],use_reentrant=False,preserve_rng_state=False)
        if message is None:
            message=values.new_zeros((len(nodes),values.shape[1]))
            density=rho.new_zeros((len(nodes),rho.shape[1]))
        message.index_add_(0,receivers,values)
        density.index_add_(0,receivers,rho)
    output=self.linear(message)/(density+1)
    if not residual:
        output=self.skip_tp(output,node_attrs)
    return self.reshape(output),skip


def worker(keys,device,chunk):
    import torch
    calculator=calculator_for('cpu' if device=='stream' else device,chunk)
    if device=='stream':
        for block in calculator.models[0].interactions:
            if type(block).__name__ not in ('RealAgnosticDensityInteractionBlock','RealAgnosticDensityResidualInteractionBlock'):
                raise ValueError('Unsupported interaction block')
            block.forward=types.MethodType(streamed,block)
    for key in keys:
        save_json(OUTPUT/'current.json',dict(key=key))
        try:
            result=calculate(key,calculator)
            save_json(OUTPUT/'cache'/(key+'.json'),result)
            print(key,result['phonon_status'],flush=True)
        except Exception as error:
            save_json(OUTPUT/'errors'/(key+'.json'),dict(mp_id=key,error=str(error)[-1000:]))
            print(key,'failed:',str(error)[-200:],flush=True)
            return 2
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0

def cached(key):
    try:
        entry=json.loads((OUTPUT/'cache'/(key+'.json')).read_bytes())
        if entry['phonon_status'] in ('ok','imaginary') and entry['mp_id']==key and entry['signature']==fingerprint(key):
            return entry
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return None

def run_batch(keys,device,chunk):
    import psutil
    command=[sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),
             '--device',device,'--chunk',str(chunk),'--worker',*keys]
    with subprocess.Popen(command) as process:
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    if psutil.virtual_memory().available<650*1024**2:
                        print('RAM reserve reached. Stopping this worker.',flush=True)
                        process.kill()
                        process.wait()
                        return False
        except BaseException:
            process.kill()
            raise
        return process.returncode==0

def process_queue(keys,options):
    if keys and hashlib.sha256(MODEL.read_bytes()).hexdigest()!=MODEL_SHA:
        raise ValueError('Expected the original OMAT medium model')
    attempts=0
    while keys:
        batch=keys[:options.batch]
        ok=run_batch(batch,options.device,options.chunk)
        remaining=[key for key in batch if not cached(key)]
        finished=len(batch)-len(remaining)
        if finished:
            attempts=0
        del keys[:finished]
        if remaining:
            key=remaining[0]
            if ok:
                raise RuntimeError('Cache validation failed: '+key)
            print('Isolated CPU retry:',key,flush=True)
            if not run_batch([key],'stream',128) or not cached(key):
                error=OUTPUT/'errors'/(key+'.json')
                if not error.exists():
                    save_json(error,dict(mp_id=key,error='Process terminated or RAM reserve reached'))
                attempts+=1
            else:
                attempts=0
            keys.remove(key)
            if attempts>=3 and not (OUTPUT/'current.json').exists():
                raise RuntimeError('Worker startup failed. Check the Python environment.')
        print('Remaining:',len(keys),flush=True)


def main():
    import pandas as pd
    parser=argparse.ArgumentParser(description='OMAT branch descriptors at 300 K')
    parser.add_argument('--csv',type=Path,default=ROOT/'thermal_descriptors_validation.csv')
    parser.add_argument('--out',type=Path,default=ROOT/'phonon_output')
    parser.add_argument('--compute',action='store_true')
    parser.add_argument('--device',choices=['cpu','cuda','auto','stream'],default='auto')
    parser.add_argument('--chunk',type=int,default=512)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--worker',nargs='+',help=argparse.SUPPRESS)
    options=parser.parse_args()
    if min(options.chunk,options.batch)<1:
        parser.error('Batch and chunk sizes must be positive')
    if options.worker:
        import re
        if not all(re.fullmatch('mp-[0-9]+',key) for key in options.worker):
            parser.error('Invalid material ID')
        return worker(options.worker,options.device,options.chunk)
    frame=pd.read_csv(options.csv,dtype={'mp_id':str})
    if not frame.mp_id.is_unique or not frame.mp_id.str.fullmatch('mp-[0-9]+',na=False).all():
        parser.error('Expected unique mp- IDs')
    if 'space_group_num' not in frame or set(frame.columns).intersection(FEATURES+['N_ac']):
        parser.error('Provide the original descriptor CSV with space_group_num and no branch features')
    if not STRUCTURES.is_dir():
        parser.error('Missing structure cache: '+str(STRUCTURES))
    if options.compute:
        for folder in ['cache','errors']:
            (OUTPUT/folder).mkdir(exist_ok=True,parents=True)
        process_queue([key for key in frame.mp_id if (STRUCTURES/(key+'.json')).is_file()
                       and not cached(key)],options)
    records=[]
    for key in frame.mp_id:
        record=cached(key)
        if record is None:
            status='failed' if (OUTPUT/'errors'/(key+'.json')).exists() else 'pending'
            if not (STRUCTURES/(key+'.json')).is_file():
                status='missing_structure'
            record=dict(mp_id=key,phonon_status=status)
        else:
            record['N_ac']=3
        records.append(record)
    table=pd.DataFrame(records).reindex(columns=['mp_id','phonon_status','initial_sg','final_sg','N_ac']+FEATURES)
    table['phase_ok']=table.initial_sg.eq(frame.space_group_num)&table.initial_sg.eq(table.final_sg)
    valid=table.phonon_status.eq('ok')&table.phase_ok&np.isfinite(table[['E_ac','max_ac']]).all(axis=1)
    selected=frame.merge(table.loc[valid,['mp_id','E_ac','max_ac']],on='mp_id',validate='one_to_one')
    options.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('branches.csv',table),('acoustic.csv',selected)]:
        if (options.out/name).resolve()==options.csv.resolve():
            parser.error('Output must differ from input')
        data.to_csv(options.out/name,index=False,encoding='utf-8-sig')
    print(table.phonon_status.value_counts().to_dict(),'Phase-matched acoustic rows:',len(selected))
    return 0

if __name__=='__main__':
    sys.exit(main())
