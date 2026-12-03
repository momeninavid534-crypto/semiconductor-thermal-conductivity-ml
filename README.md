# Predicting the Lattice Thermal Conductivity of Semiconductors Using Engineered Features and Machine Learning

**Project status: Work in progress.** This is an ongoing undergraduate research project. The results are preliminary and the dataset, features, and models are being improved.

## Overview

This project investigates prediction of semiconductor lattice thermal conductivity using physical and engineered features. These features draw on ideas from published research and include structural, chemical, mechanical, and phonon-related descriptors. The present models are Random Forest and Extra Trees; XGBoost is planned for future work.

Thermal conductivity labels come from published experimental values and the Phonix and PINK datasets. PINK values are predictions, not independent experimental measurements. Crystal structures and available elastic tensors are obtained from Materials Project; MatTen predicts elastic tensors for a limited selection of materials without an available tensor.

## Workflow

1. Collect thermal conductivity data and retrieve matching crystal structures.
2. Use available Materials Project elastic tensors or predict selected tensors with MatTen.
3. Check mechanical stability and construct physical descriptors.
4. Train and evaluate Random Forest and Extra Trees regressors.

The current MatTen pilot selects up to 30 materials per crystal system and uses cached results where available. The full dataset has not been processed with MatTen. Mechanical stability is not the same as thermodynamic stability.

## Preliminary results

The latest reported run used 1,497 samples and 64 selected input features. Five-fold cross-validation gave an R² of 0.762 for Extra Trees and 0.732 for Random Forest on log conductivity; 73.9% of Extra Trees predictions were within a factor of two of their reference values. The evaluation methodology is being refined. Potential data leakage and overlap between training and test sets are currently under investigation.
. Some high-conductivity materials had large errors.

Feature selection and imputation in the current script are performed before cross-validation, which can make evaluation optimistic. More rigorous evaluation with preprocessing inside each training fold is future work. The MatTen predictions have not been independently validated for the complete dataset.

## Local setup (draft)

This draft has not yet been verified in a clean environment. It requires Python 3.12, Materials Project API access, the Python packages listed in `requirements.txt`, and a separate MatTen installation with its pretrained `20230627` model and dependencies. The main script and MatTen worker may use separate Python environments.

On Windows PowerShell, set the API key locally, without placing it in the code or Git history:

```powershell
$env:MP_API_KEY = 'your-materials-project-api-key'
$env:MATTEN_PYTHON = 'C:\path\to\matten_env\Scripts\python.exe'
$env:MATTEN_MODEL_DIR = 'C:\path\to\matten\pretrained\20230627'
python -m pip install -r requirements.txt
python k_ml_integrated.py
```

`MATTEN_MODEL_DIR` must contain `model_final.ckpt` and `config_final.yaml`. The worker runs in the Python environment given by `MATTEN_PYTHON`, where MatTen and its own dependencies must already be installed. MatTen installation and model acquisition still need independent verification. The first run requires network access and may be computationally expensive. Cache files are written under `elastic_pipeline/data/`.

## Future work and limitations

- Evaluate with preprocessing inside cross-validation and with source-based and material-family splits.
- Compare MatTen tensors with independent reference calculations and expand coverage subject to available resources.
- Develop and test descriptors for materials containing impurities.
- Record full citations, data provenance, and redistribution permissions before public release.
- - Explore phonon calculations using Phonopy and Phono3py to develop new features and review the current set of descriptors. These calculations are in progress and have not yet been evaluated in the model.


The embedded dataset and generated results still require a provenance and redistribution review. This folder is a local draft, not yet a publication-ready release.
