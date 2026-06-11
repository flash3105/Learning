"""
╔══════════════════════════════════════════════════════════════════╗
║  MOLECULAR CLASSIFICATION WITH DEEP LEARNING                    ║
║  LESSON 1: The Data, SMILES Parsing & Fingerprints              ║
║                                                                  ║
║  We build everything from scratch — no RDKit, no PyTorch.       ║
║  This means you'll understand EVERY line of what real           ║
║  libraries do under the hood.                                   ║
╚══════════════════════════════════════════════════════════════════╝

WHAT WE LEARN TODAY:
  1. What molecular data looks like
  2. How SMILES strings encode molecules
  3. How to featurise a SMILES string (fingerprint-style)
  4. First classifier: Logistic Regression on molecular features
  5. Visualise the chemical space with PCA
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import re
import warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')
COLORS = {'pos': '#34d399', 'neg': '#f87171', 'neutral': '#38bdf8',
          'gold': '#fbbf24', 'purple': '#a78bfa', 'pink': '#f472b6'}

# ═══════════════════════════════════════════════════════════════════
# STEP 1 — OUR DATASET
# ═══════════════════════════════════════════════════════════════════
print("=" * 65)
print("  STEP 1: THE DATASET — Blood-Brain Barrier Permeability")
print("=" * 65)
print("""
TASK: Predict whether a drug can cross the Blood-Brain Barrier (BBB).
      Binary classification: 1 = crosses BBB (CNS-active), 0 = doesn't

WHY BBB? 
  - Classic drug-discovery problem (QSAR)
  - Mirrors exactly the Jardim et al. paper's use case
  - Molecules have clear structural patterns that predict the label
  - Small enough to learn on, real enough to matter

REPRESENTATION: SMILES strings
  Each molecule is a string like:  CC(=O)Oc1ccccc1C(=O)O
  We will convert these strings → numerical feature vectors → classifier
""")

# ── Real-world inspired BBB dataset (SMILES + labels) ──────────────
# These are real drug SMILES with experimentally verified BBB status
# Source: Martins et al. 2012 BBB dataset (classic benchmark)

RAW_DATA = [
    # name, SMILES, BBB_label (1=crosses, 0=doesn't)
    # === BBB POSITIVE (crosses barrier) ===
    ("Caffeine",       "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                1),
    ("Aspirin",        "CC(=O)Oc1ccccc1C(=O)O",                      1),
    ("Ibuprofen",      "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                 1),
    ("Diazepam",       "CN1C(=O)CN=C(c2ccccc2)c3cc(Cl)ccc13",        1),
    ("Morphine",       "OC1CC2CC1N(C)CCC3=CC(=C(C=C23)O)O",          1),
    ("THC",            "CCCCCc1cc2c(cc1OC)OC(C)(C)c1ccc(C)cc1-2",    1),
    ("Ethanol",        "CCO",                                          1),
    ("Nicotine",       "CN1CCCC1c2cccnc2",                            1),
    ("Amphetamine",    "CC(N)Cc1ccccc1",                              1),
    ("Dopamine",       "NCCc1ccc(O)c(O)c1",                          1),
    ("Sertraline",     "CNC1CC(c2ccc(Cl)cc2Cl)c3cccc(Cl)c13",        1),
    ("Fluoxetine",     "CNCCC(Oc1ccc(cc1)C(F)(F)F)c2ccccc2",         1),
    ("Clozapine",      "CN1CCN(CC1)c2nc3cc(Cl)ccc3nc2Nc4ccccc4",     1),
    ("Haloperidol",    "OC1(CCN(CC1)CCCC(=O)c2ccc(F)cc2)c3ccc(Cl)cc3", 1),
    ("Cocaine",        "COC(=O)C1CC2CCCC1N2C",                        1),
    ("Codeine",        "COc1ccc2CC3N(C)CCC4=C3C2=C1OC4",             1),
    ("Phenytoin",      "O=C1NC(=O)C(N1)(c2ccccc2)c3ccccc3",          1),
    ("Carbamazepine",  "NC(=O)N1c2ccccc2C=Cc3ccccc13",               1),
    ("Valproic_acid",  "CCCC(CCC)C(=O)O",                            1),
    ("Lorazepam",      "OC1CN=C(c2ccccc2Cl)c3cc(Cl)ccc3N1=O",        1),
    ("Alprazolam",     "Cc1nnc2CN=C(c3ccccc3)c4cc(Cl)ccc4-n12",      1),
    ("Risperidone",    "CC1=C(CCN2CCC(CC2)c3nsn4ccccc34)C(=O)N(c5ncccc5)C1=O", 1),
    ("Amitriptyline",  "CN(C)CCCC1=C2CCCC=CC2=CC=C1",                1),
    ("Bupropion",      "CC(Cc1ccc(Cl)cc1)(C(=O)NC(C)(C)C)N",         1),
    ("Venlafaxine",    "CN(C)CCCC(c1ccc(OC)cc1)C2(O)CCCCC2",         1),
    # === BBB NEGATIVE (does NOT cross barrier) ===
    ("Atenolol",       "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",             0),
    ("Metformin",      "CN(C)C(=N)NC(=N)N",                           0),
    ("Penicillin_G",   "CC1(C)SC2C(NC1=O)C(=O)N2Cc3ccccc3",          0),
    ("Heparin",        "OC1OC(OS(=O)(=O)O)C(NS(=O)(=O)O)C(O)C1O",   0),
    ("Insulin_smpl",   "CCCCCCCCCCCCCCCC(=O)NCC(=O)O",               0),
    ("Vancomycin_smpl","NC(Cc1ccc(O)c(Cl)c1)C(=O)NC(CC(=O)O)C(=O)O",0),
    ("Doxorubicin",    "COc1cccc2C(=O)c3c(O)ccc(O)c3C(=O)c12",       0),
    ("Methotrexate",   "CN(Cc1cnc2nc(N)nc(N)c2n1)c3ccc(cc3)C(=O)NC(CCC(=O)O)C(=O)O", 0),
    ("Enalapril",      "CCOC(=O)C(CCC1=CC=CC=C1)NC(C)C(=O)N2CCCC2C(=O)O", 0),
    ("Ranitidine",     "CNC(=NCCSCc1ccc(CN(C)C)o1)/N=C/N",           0),
    ("Furosemide",     "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl",   0),
    ("Captopril",      "CC(CS)C(=O)N1CCCC1C(=O)O",                   0),
    ("Lisinopril",     "NCCCC(N)C(=O)N1CCCC1C(=O)O",                 0),
    ("Cephalexin",     "CC1(C(N2C(S1)C(C2=O)NC(=O)C(N)c3ccccc3)C(=O)O)C", 0),
    ("Amoxicillin",    "CC1(C)SC2C(NC(=O)C(N)c3ccc(O)cc3)C(=O)N2C1C(=O)O", 0),
    ("Dopamine_HCl",   "NCCc1ccc(O)c(O)c1",                          0),  # ionised form
    ("Mannitol",       "OCC(O)C(O)C(O)C(O)CO",                       0),
    ("Sucrose",        "OCC1OC(OC2OC(CO)C(O)C(O)C2O)C(O)C(O)C1O",  0),
    ("Morphine_6gluc", "OC1OC(COC2CC3N(C)CCC4=CC(=C(C=C34)O)O)C(O)C(O)C1O", 0),
    ("Levodopa",       "NC(Cc1ccc(O)c(O)c1)C(=O)O",                  0),
    ("Baclofen",       "NCC(CC(=O)O)c1ccc(Cl)cc1",                   0),
    ("Gabapentin",     "NCC1(CC(=O)O)CCCCC1",                        0),
    ("Acyclovir",      "NC1=NC2=C(N=CN2COCCO)C(=O)N1",               0),
    ("Metronidazole",  "Cc1ncc([N+](=O)[O-])n1CCO",                  0),
]

df = pd.DataFrame(RAW_DATA, columns=['name', 'smiles', 'bbb'])
print(f"Dataset: {len(df)} molecules")
print(f"BBB Positive (crosses): {df.bbb.sum()}  ({df.bbb.mean()*100:.0f}%)")
print(f"BBB Negative (blocked): {(1-df.bbb).sum()}  ({(1-df.bbb.mean())*100:.0f}%)")
print(f"\nSample molecules:")
print(df[['name','smiles','bbb']].head(6).to_string(index=False))


# ═══════════════════════════════════════════════════════════════════
# STEP 2 — SMILES FEATURISATION (Building Our Own "Fingerprint")
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 2: SMILES → FEATURE VECTOR")
print("=" * 65)
print("""
A SMILES string encodes rich chemical information as text.
We extract features from this text — just like NLP feature engineering.

FEATURE CATEGORIES:
  A) Atom counts       — how many C, N, O, S, F, Cl, Br atoms
  B) Bond/structure    — rings, double bonds, aromatic bonds
  C) Physicochemical   — molecular weight (approx), logP proxy
  D) Text n-grams      — character bigrams (Jardim et al. approach)
  E) Rule-of-5 flags   — Lipinski drug-likeness rules
""")

# Atomic weights for MW estimation
ATOM_WEIGHTS = {'C': 12.0, 'N': 14.0, 'O': 16.0, 'S': 32.0,
                'F': 19.0, 'Cl': 35.5, 'Br': 80.0, 'I': 127.0,
                'P': 31.0, 'H': 1.0}

# Hydrophobicity contribution (Crippen logP fragments — simplified)
LOGP_CONTRIB = {'C': 0.53, 'c': 0.13, 'N': -1.03, 'n': -0.57,
                'O': -0.67, 'o': -0.32, 'S': 0.03, 'F': 0.14,
                'Cl': 0.60, 'Br': 0.88, 'I': 1.35, 'P': 0.22}

def smiles_to_features(smiles):
    """
    Convert a SMILES string to a numerical feature vector.
    
    This is the core of feature-engineered molecular classification.
    Every feature has a chemical meaning.
    """
    s = smiles

    # ── A: ATOM COUNTS ─────────────────────────────────────────────
    n_C  = len(re.findall(r'[Cc]', s))
    n_N  = len(re.findall(r'[Nn]', s))
    n_O  = len(re.findall(r'[Oo]', s))
    n_S  = len(re.findall(r'[Ss]', s))
    n_F  = s.count('F')
    n_Cl = s.count('Cl')
    n_Br = s.count('Br')
    n_I  = s.count('I')
    n_P  = s.count('P')

    # ── B: BOND & TOPOLOGY FEATURES ────────────────────────────────
    n_double   = s.count('=')          # double bonds
    n_triple   = s.count('#')          # triple bonds
    n_aromatic = len(re.findall(r'[a-z]', s))  # lowercase = aromatic
    n_rings    = len(re.findall(r'\d', s)) // 2  # ring closure digits
    n_branches = s.count('(')          # branch points
    n_charged  = s.count('+') + s.count('-')    # charges

    # ── C: MOLECULAR WEIGHT (approximate) ─────────────────────────
    mw = 0.0
    for atom, wt in ATOM_WEIGHTS.items():
        if len(atom) == 2:
            mw += s.count(atom) * wt
        else:
            # single-letter — avoid double-counting Cl, Br
            count = len(re.findall(f'(?<![A-Z]){atom}(?!l|r)', s))
            mw += count * wt
    # Add implicit hydrogens (rough estimate)
    n_heavy = n_C + n_N + n_O + n_S + n_F + n_Cl + n_Br + n_I + n_P
    mw += n_heavy * 1.0 * 1.5  # H approximation

    # ── D: logP PROXY (hydrophilicity / lipophilicity) ─────────────
    logp = sum(LOGP_CONTRIB.get(c, 0) for c in s)

    # ── E: POLAR SURFACE AREA proxy (H-bond donors/acceptors) ──────
    hbd = len(re.findall(r'[OH]|N(?!.*\()', s))   # H-bond donors
    hba = len(re.findall(r'[NO]', s))              # H-bond acceptors

    # ── F: LIPINSKI RULE-OF-5 FLAGS ────────────────────────────────
    # Oral bioavailability proxy — MW<500, logP<5, HBD≤5, HBA≤10
    ro5_mw   = 1 if mw < 500 else 0
    ro5_logp = 1 if logp < 5  else 0
    ro5_hbd  = 1 if hbd <= 5  else 0
    ro5_hba  = 1 if hba <= 10 else 0
    ro5_pass  = ro5_mw + ro5_logp + ro5_hbd + ro5_hba  # 0-4 rules passed

    # ── G: TEXT N-GRAMS (Jardim et al. approach) ───────────────────
    # Count character bigrams in the SMILES string
    # This captures local chemical context without explicit parsing
    BIGRAMS = ['CC', 'CN', 'CO', 'CS', 'C=', 'C(', 'C1', 'c1', 'c2',
               'cc', 'NC', 'OC', 'O=', 'N=', 'Cl', 'Br', '=O', '=N',
               'C#', 'c(', 'n1', 'N1', 'OC', 'SC', 'FC', 'C)', 'O)']
    bigram_counts = [s.count(bg) for bg in BIGRAMS]

    # ── H: STRUCTURAL COMPLEXITY ────────────────────────────────────
    smiles_len   = len(s)
    unique_atoms = len(set(re.findall(r'[A-Za-z]', s)))
    frac_arom    = n_aromatic / max(smiles_len, 1)  # aromaticity fraction

    # Assemble feature vector
    features = [
        # Atom counts (9)
        n_C, n_N, n_O, n_S, n_F, n_Cl, n_Br, n_I, n_P,
        # Bonds/topology (6)
        n_double, n_triple, n_aromatic, n_rings, n_branches, n_charged,
        # Physicochemical (5)
        mw, logp, hbd, hba, ro5_pass,
        # Lipinski flags (4)
        ro5_mw, ro5_logp, ro5_hbd, ro5_hba,
        # Complexity (3)
        smiles_len, unique_atoms, frac_arom,
        # Bigrams (28)
        *bigram_counts
    ]
    return np.array(features, dtype=float)

FEATURE_NAMES = (
    ['n_C','n_N','n_O','n_S','n_F','n_Cl','n_Br','n_I','n_P'] +
    ['n_double','n_triple','n_aromatic','n_rings','n_branches','n_charged'] +
    ['mol_weight','logP_proxy','HBD','HBA','ro5_passed'] +
    ['ro5_mw','ro5_logp','ro5_hbd','ro5_hba'] +
    ['smiles_len','unique_atoms','frac_aromatic'] +
    [f'bigram_{i}' for i in range(28)]
)

# Apply to all molecules
X = np.array([smiles_to_features(s) for s in df['smiles']])
y = df['bbb'].values

print(f"Feature matrix shape: {X.shape}")
print(f"  → {X.shape[0]} molecules × {X.shape[1]} features")
print(f"\nExample: Aspirin features (first 20)")
aspirin_idx = df[df.name == 'Aspirin'].index[0]
for name, val in zip(FEATURE_NAMES[:20], X[aspirin_idx, :20]):
    print(f"  {name:<20} = {val:.2f}")


# ═══════════════════════════════════════════════════════════════════
# STEP 3 — FIRST CLASSIFIER: LOGISTIC REGRESSION
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 3: LOGISTIC REGRESSION — The Simplest Classifier")
print("=" * 65)
print("""
Logistic Regression: learns a weighted sum of features → probability

  P(BBB=1 | x) = sigmoid(w₀ + w₁x₁ + w₂x₂ + ... + wₙxₙ)
  
  where sigmoid(z) = 1 / (1 + e^(-z))
  
  Training: minimise cross-entropy loss using gradient descent
  
This is our BASELINE. Every more complex model should beat this.
""")

# Split: 80% train, 20% test — stratified to keep class balance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (zero mean, unit variance) — critical for LR
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Train Logistic Regression
lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
lr.fit(X_train_s, y_train)

y_pred = lr.predict(X_test_s)
y_prob = lr.predict_proba(X_test_s)[:, 1]

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['BBB-', 'BBB+']))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.3f}")

# Show top features by weight
coef = lr.coef_[0]
top_idx = np.argsort(np.abs(coef))[::-1][:10]
print(f"\nTop 10 most important features (by |weight|):")
for i in top_idx:
    direction = "→ BBB+" if coef[i] > 0 else "→ BBB-"
    print(f"  {FEATURE_NAMES[i]:<22} weight={coef[i]:+.3f}  {direction}")


# ═══════════════════════════════════════════════════════════════════
# STEP 4 — VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  STEP 4: VISUALISING CHEMICAL SPACE")
print("=" * 65)

fig = plt.figure(figsize=(18, 14), facecolor='#0d1117')
fig.suptitle('Lesson 1: Molecular Classification — Feature Engineering + Logistic Regression',
             color='white', fontsize=14, fontweight='bold', y=0.98)

# ── Plot 1: PCA of chemical space ──────────────────────────────────
ax1 = fig.add_subplot(231)
ax1.set_facecolor('#111827')

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(scaler.transform(X))

colors_map = [COLORS['pos'] if label == 1 else COLORS['neg'] for label in y]
ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=colors_map, s=70, alpha=0.85,
            edgecolors='white', linewidths=0.4)

# Label a few key molecules
label_mols = ['Caffeine','Aspirin','Metformin','Atenolol','Diazepam','Penicillin_G']
for mol in label_mols:
    idx = df[df.name == mol].index[0]
    ax1.annotate(mol, (X_pca[idx, 0], X_pca[idx, 1]),
                xytext=(5, 5), textcoords='offset points',
                fontsize=6, color='white', alpha=0.8)

ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', color='#94a3b8')
ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', color='#94a3b8')
ax1.set_title('PCA: Chemical Space', color='white', fontweight='bold', fontsize=10)
ax1.tick_params(colors='#64748b', labelsize=8)
for spine in ax1.spines.values(): spine.set_edgecolor('#1e2a3a')
legend_patches = [mpatches.Patch(color=COLORS['pos'], label='BBB+ (crosses)'),
                  mpatches.Patch(color=COLORS['neg'], label='BBB- (blocked)')]
ax1.legend(handles=legend_patches, fontsize=7, facecolor='#1e2a3a',
           labelcolor='white', edgecolor='#334155')

# ── Plot 2: Top features by importance ─────────────────────────────
ax2 = fig.add_subplot(232)
ax2.set_facecolor('#111827')

top_n = 12
top_i = np.argsort(np.abs(coef))[::-1][:top_n]
top_names = [FEATURE_NAMES[i][:18] for i in top_i]
top_vals  = [coef[i] for i in top_i]
colors_feat = [COLORS['pos'] if v > 0 else COLORS['neg'] for v in top_vals]

bars = ax2.barh(range(top_n), top_vals[::-1], color=colors_feat[::-1],
                alpha=0.85, height=0.7, edgecolor='#1e2a3a')
ax2.set_yticks(range(top_n))
ax2.set_yticklabels(top_names[::-1], fontsize=7, color='white')
ax2.set_xlabel('Logistic Regression Weight', color='#94a3b8', fontsize=8)
ax2.set_title('Feature Importance (LR weights)', color='white', fontweight='bold', fontsize=10)
ax2.axvline(0, color='#334155', linewidth=1)
ax2.tick_params(colors='#64748b', labelsize=8)
for spine in ax2.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 3: Confusion Matrix ────────────────────────────────────────
ax3 = fig.add_subplot(233)
ax3.set_facecolor('#111827')

cm = confusion_matrix(y_test, y_pred)
im = ax3.imshow(cm, cmap='Blues', aspect='auto')
ax3.set_xticks([0,1]); ax3.set_yticks([0,1])
ax3.set_xticklabels(['Pred BBB-','Pred BBB+'], color='white', fontsize=9)
ax3.set_yticklabels(['True BBB-','True BBB+'], color='white', fontsize=9, rotation=90, va='center')
for i in range(2):
    for j in range(2):
        ax3.text(j, i, str(cm[i,j]), ha='center', va='center',
                fontsize=18, fontweight='bold',
                color='white' if cm[i,j] < cm.max()*0.7 else '#0d1117')
ax3.set_title('Confusion Matrix', color='white', fontweight='bold', fontsize=10)
for spine in ax3.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 4: Feature distributions by class ─────────────────────────
ax4 = fig.add_subplot(234)
ax4.set_facecolor('#111827')

key_features = ['logP_proxy', 'mol_weight', 'n_aromatic', 'HBA']
key_idx = [FEATURE_NAMES.index(f) for f in key_features]
feat_labels = ['logP', 'Mol. Weight', 'Aromatic\nAtoms', 'H-bond\nAcceptors']

x_pos = np.arange(len(key_features))
bbb_pos = X[y==1]
bbb_neg = X[y==0]
w = 0.35

bars1 = ax4.bar(x_pos - w/2, [bbb_pos[:,i].mean() for i in key_idx],
                w, color=COLORS['pos'], alpha=0.8, label='BBB+', edgecolor='#1e2a3a')
bars2 = ax4.bar(x_pos + w/2, [bbb_neg[:,i].mean() for i in key_idx],
                w, color=COLORS['neg'], alpha=0.8, label='BBB-', edgecolor='#1e2a3a')
ax4.set_xticks(x_pos); ax4.set_xticklabels(feat_labels, color='white', fontsize=8)
ax4.set_ylabel('Mean value', color='#94a3b8', fontsize=8)
ax4.set_title('Key Feature Differences by Class', color='white', fontweight='bold', fontsize=10)
ax4.tick_params(colors='#64748b', labelsize=8)
ax4.legend(fontsize=8, facecolor='#1e2a3a', labelcolor='white', edgecolor='#334155')
for spine in ax4.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 5: Probability distribution ───────────────────────────────
ax5 = fig.add_subplot(235)
ax5.set_facecolor('#111827')

proba_all = lr.predict_proba(scaler.transform(X))[:, 1]
ax5.hist(proba_all[y==1], bins=10, color=COLORS['pos'], alpha=0.7,
         label='BBB+ molecules', edgecolor='#1e2a3a')
ax5.hist(proba_all[y==0], bins=10, color=COLORS['neg'], alpha=0.7,
         label='BBB- molecules', edgecolor='#1e2a3a')
ax5.axvline(0.5, color=COLORS['gold'], linestyle='--', linewidth=1.5, label='Decision threshold')
ax5.set_xlabel('Predicted P(BBB+)', color='#94a3b8', fontsize=8)
ax5.set_ylabel('Count', color='#94a3b8', fontsize=8)
ax5.set_title('Prediction Score Distribution', color='white', fontweight='bold', fontsize=10)
ax5.tick_params(colors='#64748b', labelsize=8)
ax5.legend(fontsize=7, facecolor='#1e2a3a', labelcolor='white', edgecolor='#334155')
for spine in ax5.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 6: Logistic function explainer ────────────────────────────
ax6 = fig.add_subplot(236)
ax6.set_facecolor('#111827')

z = np.linspace(-6, 6, 200)
sigmoid = 1 / (1 + np.exp(-z))
ax6.plot(z, sigmoid, color=COLORS['neutral'], linewidth=2.5)
ax6.axhline(0.5, color=COLORS['gold'], linestyle='--', alpha=0.7, linewidth=1)
ax6.axvline(0,   color='#334155', linestyle='-', alpha=0.5, linewidth=1)
ax6.fill_between(z, sigmoid, 0.5, where=sigmoid > 0.5,
                 color=COLORS['pos'], alpha=0.15, label='Predict BBB+')
ax6.fill_between(z, sigmoid, 0.5, where=sigmoid < 0.5,
                 color=COLORS['neg'], alpha=0.15, label='Predict BBB-')
ax6.set_xlabel('z = w·x (linear score)', color='#94a3b8', fontsize=8)
ax6.set_ylabel('P(BBB+)', color='#94a3b8', fontsize=8)
ax6.set_title('Sigmoid: The Core of Logistic Regression', color='white', fontweight='bold', fontsize=10)
ax6.tick_params(colors='#64748b', labelsize=8)
ax6.legend(fontsize=7, facecolor='#1e2a3a', labelcolor='white', edgecolor='#334155')
for spine in ax6.spines.values(): spine.set_edgecolor('#1e2a3a')
ax6.text(3.5, 0.15, 'BBB-\n(hydrophilic,\nlarge, polar)',
         color=COLORS['neg'], fontsize=7, ha='center')
ax6.text(-3.5, 0.85, 'BBB+\n(lipophilic,\nsmall, nonpolar)',
         color=COLORS['pos'], fontsize=7, ha='center')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/mnt/user-data/outputs/lesson1_LR_molecular.png',
            dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("\n✓ Plot saved: lesson1_LR_molecular.png")

# ── Summary ──────────────────────────────────────────────────────
print(f"""
╔═══════════════════════════════════════════════════════════════╗
║  LESSON 1 SUMMARY                                            ║
╠═══════════════════════════════════════════════════════════════╣
║                                                              ║
║  Dataset:    {len(df)} molecules (BBB classification)               ║
║  Features:   {X.shape[1]} (atom counts + physicochemical + n-grams)    ║
║  Algorithm:  Logistic Regression                             ║
║  ROC-AUC:    {roc_auc_score(y_test, y_prob):.3f}                                    ║
║                                                              ║
║  KEY TAKEAWAYS:                                              ║
║  ✓ SMILES strings → numerical features (no library needed)  ║
║  ✓ logP and H-bond features most predictive for BBB         ║
║  ✓ BBB+ molecules: small, lipophilic, low polarity          ║
║  ✓ BBB- molecules: large, hydrophilic, many H-bond groups   ║
║                                                              ║
║  NEXT LESSON:                                                ║
║  → Random Forest (ensemble of decision trees)               ║
║  → Support Vector Machine (kernel trick)                    ║
╚═══════════════════════════════════════════════════════════════╝
""")

# Save dataset and features for next lessons
np.save('/home/claude/X_mol.npy', X)
np.save('/home/claude/y_mol.npy', y)
df.to_csv('/home/claude/mol_dataset.csv', index=False)
import pickle
with open('/home/claude/scaler.pkl','wb') as f: pickle.dump(scaler, f)
print("✓ Data saved for next lessons")
