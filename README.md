# Feature Space Selection and Heterogeneous Effect Estimation for BBB Permeability

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview
This project investigates the blood-brain barrier (BBB) permeability of compounds using the MoleculeNet BBBP dataset ($n=2039$). The codebase is split into two primary analytical stages:

1. **Feature Ablation Study:** Evaluates three feature families (Morgan fingerprints, RDKit physicochemical descriptors, and SMILES bigrams) across four learning algorithms (Logistic Regression, Random Forest, Dynamic Random Forest, SVM) using a stratified bootstrap protocol.
2. **Heterogeneous Effect Estimation:** Applies orthogonalized causal forests (via double/debiased machine learning) to explore associations between molecular structure (LogP) and BBB permeability, adjusting for observed confounding.



## Requirements
To reproduce this environment, ensure you have Python 3.9+ installed along with the following core libraries:
* `pandas`
* `numpy`
* `scikit-learn`
* `rdkit`
* `econml`

*Note: You can install these via pip or by setting up a Conda environment.*

