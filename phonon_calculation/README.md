# Phonon branch calculations

As an engineering student, I wanted to see whether a simple description of atomic vibrations could help predict lattice thermal conductivity. Even one material can take a long time on my laptop: each displaced supercell needs a separate force calculation. For the pilot, we aimed for 30 materials per crystal system and ran Phonopy on the selected structures. The number of usable results varied by system. We later extended the calculations to a larger dataset.

We first relaxed each crystal using ASE and the MACE OMAT model. Phonopy then displaced atoms slightly, and MACE calculated the forces they experienced. Phonopy used those forces to calculate vibration frequencies. We estimated the thermal energy of the acoustic and optical branches at 300 K and recorded their frequency ranges. We chose acoustic energy (E_ac) and the highest sampled acoustic frequency (max_ac) for comparison with the original model.

## Running the calculation

**Run the two scripts separately.** Running [k_ml_integrated.py](../k_ml_integrated.py) does not start the phonon calculations. Use Python 3.12 and run both steps from the repository root.

**Step 1.** Run the main project to generate the descriptor CSV. Skip this step if you already have the CSV.

```sh
python k_ml_integrated.py
```

**Step 2.** Prepare the inputs listed below, then run the phonon calculation separately. Adjust the CSV path if needed. This step adds features to a new CSV and does not retrain the main model.

```sh
python -m pip install -r phonon_calculation/requirements.txt
python phonon_calculation/branches.py --csv thermal_descriptors_validation.csv --compute
```

Provide these local inputs under the working directory (or set PHONON_ROOT to the data directory):

- E1.1/mp_structure_cache/mp-<number>.json: one JSON object per material with material_id and a pymatgen Structure dictionary under structure.
- mace_models/mace_omat_medium.model: original MACE OMAT medium checkpoint for new calculations. The required SHA256 is MODEL_SHA in branches.py.
- Descriptor CSV: unique mp_id and space_group_num. Other columns pass through unchanged. No conductivity values are needed for the calculations.

Omit --compute to read existing OMAT_results/cache records only. Reruns reuse records matching the structure bytes and model/settings signature, including nonpositive spectra. Use --device cpu --batch 1 or --device stream for constrained systems. Failed batches retry individual cases with streamed CPU interactions. Run only one writer per data directory. See OMAT_results/errors for failures.

## Interpretation

ASE FIRE relaxes the primitive cell to fmax 0.005 eV/angstrom. Phonopy uses 0.01 angstrom displacements, a 2x2x2 supercell and a shifted 8x8x8 mesh. At each q, the lowest three frequency ranks approximate acoustic modes; the remaining 3N-3 are optical (N primitive atoms). Crossings can mix branch character. No eigenvector tracking or lifetime calculation is performed.

- phonon_output/branches.csv: all IDs, status, phase checks and counts N_ac, N_op. min_ac, max_ac, min_op and max_op are sampled extrema in THz. Optical extrema are undefined for a single atom. A nonpositive mesh frequency triggers the conservative imaginary flag and suppresses thermal energies.
- E_ac and E_op sum the q-weighted mean of hν / [exp(hν/kBT) - 1] per mode at 300 K in eV per primitive cell, excluding zero-point energy. E_total is their sum. share_ac and share_op are dimensionless energy fractions, not conductivity fractions.
- phonon_output/acoustic.csv: one-to-one match by mp_id, requiring positive spectra and the same space group before relaxation, afterwards and in the input. Adds only E_ac and max_ac. Other branch descriptors are experimental. Override the output directory with --out.

For ML, retain the project's label-source filters and predictor allowlist. Compare identical materials and folds with and without the two features. Exclude identifiers, status, targets and label-derived columns from predictors. Fit preprocessing on training folds only. This export is not a prefiltered training set.
