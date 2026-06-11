"""
╔══════════════════════════════════════════════════════════════════╗
║  MOLECULAR CLASSIFICATION WITH DEEP LEARNING                    ║
║  LESSON 2: Random Forest, SVM & Gradient Boosting              ║
║                                                                  ║
║  Three fundamentally different "classical" ML approaches.       ║
║  We compare all of them — and against Logistic Regression.     ║
╚══════════════════════════════════════════════════════════════════╝

WHAT WE LEARN TODAY:
  1. Random Forest — ensemble of decision trees (bagging)
  2. Support Vector Machine — margin maximisation + kernel trick
  3. Gradient Boosting — sequential error correction
  4. Full benchmark comparison: all 4 classifiers side-by-side
  5. Learning curves — how much data do we need?
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import (classification_report, roc_auc_score,
                              roc_curve, confusion_matrix)
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
import pickle, warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')
COLORS = {'LR': '#38bdf8', 'RF': '#34d399', 'SVM': '#a78bfa',
          'GB': '#fb923c', 'pos': '#34d399', 'neg': '#f87171',
          'gold': '#fbbf24'}

# ── Load data from Lesson 1 ─────────────────────────────────────────
X = np.load('/home/claude/X_mol.npy')
y = np.load('/home/claude/y_mol.npy')
df = pd.read_csv('/home/claude/mol_dataset.csv')
with open('/home/claude/scaler.pkl','rb') as f: scaler = pickle.load(f)

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)

X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print("=" * 65)
print("  DATA LOADED FROM LESSON 1")
print("=" * 65)
print(f"  {len(X_train)} training molecules, {len(X_test)} test molecules")
print(f"  {X.shape[1]} features per molecule")


# ═══════════════════════════════════════════════════════════════════
# ALGORITHM 2 — RANDOM FOREST
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  ALGORITHM 2: RANDOM FOREST")
print("=" * 65)
print("""
IDEA: Train N independent decision trees, each on a random subset 
of data AND features. Predict by majority vote.

WHY RANDOM?
  → Each tree sees different data  (bootstrap sampling = "bagging")
  → Each split considers random subset of features (reduces correlation)
  → Many weak learners → one strong learner

FOR MOLECULES:
  → Each tree learns different substructure rules
  → Tree 1: "if n_aromatic > 3 AND logP > 2 → BBB+"
  → Tree 2: "if mol_weight < 300 AND n_O < 3 → BBB+"
  → Final prediction: majority vote of all trees

KEY HYPERPARAMETERS:
  n_estimators   = number of trees (more = better, but slower)
  max_depth      = how deep each tree grows (controls overfitting)
  max_features   = features considered per split (sqrt(n) default)
""")

rf = RandomForestClassifier(
    n_estimators=200,    # 200 trees
    max_depth=None,      # grow until pure — RF handles overfitting via ensemble
    max_features='sqrt', # sqrt(54) ≈ 7 features per split
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)  # RF doesn't need scaled features

y_pred_rf = rf.predict(X_test)
y_prob_rf  = rf.predict_proba(X_test)[:, 1]
auc_rf     = roc_auc_score(y_test, y_prob_rf)
cv_rf      = cross_val_score(rf, X, y, cv=5, scoring='roc_auc').mean()

print(f"Random Forest Results:")
print(f"  Test Accuracy : {(y_pred_rf == y_test).mean():.3f}")
print(f"  Test ROC-AUC  : {auc_rf:.3f}")
print(f"  5-fold CV AUC : {cv_rf:.3f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred_rf, target_names=['BBB-', 'BBB+']))

# Feature importance (built-in Gini importance)
feat_imp = rf.feature_importances_
FEAT_NAMES = (
    ['n_C','n_N','n_O','n_S','n_F','n_Cl','n_Br','n_I','n_P'] +
    ['n_double','n_triple','n_aromatic','n_rings','n_branches','n_charged'] +
    ['mol_weight','logP_proxy','HBD','HBA','ro5_passed'] +
    ['ro5_mw','ro5_logp','ro5_hbd','ro5_hba'] +
    ['smiles_len','unique_atoms','frac_aromatic'] +
    [f'bigram_{i}' for i in range(28)]
)
top_rf = np.argsort(feat_imp)[::-1][:10]
print(f"\nTop 10 features (Gini importance):")
for i in top_rf:
    print(f"  {FEAT_NAMES[i]:<22} {feat_imp[i]:.4f}  {'█'*int(feat_imp[i]*200)}")


# ═══════════════════════════════════════════════════════════════════
# ALGORITHM 3 — SUPPORT VECTOR MACHINE
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  ALGORITHM 3: SUPPORT VECTOR MACHINE (SVM)")
print("=" * 65)
print("""
IDEA: Find the hyperplane that maximally separates BBB+ from BBB- 
in feature space, with the widest possible margin.

THE KERNEL TRICK:
  - Linear kernel: separator is a straight line/hyperplane
  - RBF kernel: maps features to infinite dimensions implicitly
    K(x,z) = exp(-γ ||x-z||²)
  - This lets SVM find non-linear decision boundaries without 
    explicitly computing the high-dimensional transformation!

FOR MOLECULES:
  - The RBF kernel can capture non-linear relationships between
    chemical features (e.g., logP matters differently depending
    on molecular size)

KEY HYPERPARAMETERS:
  C   = regularisation (high C = fit training data harder)
  γ   = RBF bandwidth (high γ = complex, local boundaries)
""")

svm = SVC(
    kernel='rbf',     # Radial Basis Function kernel
    C=10.0,           # regularisation strength
    gamma='scale',    # γ = 1/(n_features * X.var())
    probability=True, # enable probability estimates
    random_state=42
)
svm.fit(X_train_s, y_train)  # SVM ALWAYS needs scaled features!

y_pred_svm = svm.predict(X_test_s)
y_prob_svm  = svm.predict_proba(X_test_s)[:, 1]
auc_svm     = roc_auc_score(y_test, y_prob_svm)
cv_svm      = cross_val_score(svm, scaler.transform(X), y, cv=5, scoring='roc_auc').mean()

print(f"SVM (RBF kernel) Results:")
print(f"  Test Accuracy : {(y_pred_svm == y_test).mean():.3f}")
print(f"  Test ROC-AUC  : {auc_svm:.3f}")
print(f"  5-fold CV AUC : {cv_svm:.3f}")
print(f"  Support vectors: {svm.n_support_} (BBB-, BBB+)")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred_svm, target_names=['BBB-', 'BBB+']))


# ═══════════════════════════════════════════════════════════════════
# ALGORITHM 4 — GRADIENT BOOSTING
# ═══════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  ALGORITHM 4: GRADIENT BOOSTING")
print("=" * 65)
print("""
IDEA: Build trees SEQUENTIALLY — each new tree corrects the errors
of the previous ensemble. Unlike Random Forest (parallel), 
Gradient Boosting is additive and iterative.

MATHEMATICALLY:
  F₀(x) = initial prediction (e.g., mean)
  F₁(x) = F₀(x) + α·h₁(x)   where h₁ fits residuals of F₀
  F₂(x) = F₁(x) + α·h₂(x)   where h₂ fits residuals of F₁
  ...
  Fₘ(x) = Fₘ₋₁(x) + α·hₘ(x)
  
  α = learning rate (how much to trust each new tree)

FOR MOLECULES:
  → First few trees learn the dominant patterns (large vs small)
  → Later trees correct subtle misclassifications
  → Very powerful but prone to overfitting without tuning

KEY HYPERPARAMETERS:
  n_estimators   = number of boosting rounds
  learning_rate  = shrinkage (smaller = more trees needed, often better)
  max_depth      = tree depth (3-5 is typical, much shallower than RF)
""")

gb = GradientBoostingClassifier(
    n_estimators=150,    # boosting rounds
    learning_rate=0.08,  # shrinkage
    max_depth=3,         # shallow trees work best for boosting
    subsample=0.8,       # stochastic boosting (use 80% of data per tree)
    random_state=42
)
gb.fit(X_train, y_train)

y_pred_gb = gb.predict(X_test)
y_prob_gb  = gb.predict_proba(X_test)[:, 1]
auc_gb     = roc_auc_score(y_test, y_prob_gb)
cv_gb      = cross_val_score(gb, X, y, cv=5, scoring='roc_auc').mean()

print(f"Gradient Boosting Results:")
print(f"  Test Accuracy : {(y_pred_gb == y_test).mean():.3f}")
print(f"  Test ROC-AUC  : {auc_gb:.3f}")
print(f"  5-fold CV AUC : {cv_gb:.3f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred_gb, target_names=['BBB-', 'BBB+']))

# Baseline: Logistic Regression for comparison
lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
lr.fit(X_train_s, y_train)
y_prob_lr = lr.predict_proba(X_test_s)[:, 1]
auc_lr    = roc_auc_score(y_test, y_prob_lr)
cv_lr     = cross_val_score(lr, scaler.transform(X), y, cv=5, scoring='roc_auc').mean()


# ═══════════════════════════════════════════════════════════════════
# VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 14), facecolor='#0d1117')
fig.suptitle('Lesson 2: Random Forest · SVM · Gradient Boosting — Molecular Classification',
             color='white', fontsize=13, fontweight='bold', y=0.98)

models = {
    'Logistic Reg.':     (y_prob_lr, auc_lr, cv_lr, COLORS['LR']),
    'Random Forest':     (y_prob_rf, auc_rf, cv_rf, COLORS['RF']),
    'SVM (RBF)':        (y_prob_svm, auc_svm, cv_svm, COLORS['SVM']),
    'Gradient Boost':   (y_prob_gb, auc_gb, cv_gb, COLORS['GB']),
}

# ── Plot 1: ROC Curves — all models ─────────────────────────────────
ax1 = fig.add_subplot(231)
ax1.set_facecolor('#111827')
ax1.plot([0,1],[0,1], '--', color='#334155', linewidth=1, label='Random (AUC=0.50)')

for name, (proba, auc, cv, color) in models.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax1.plot(fpr, tpr, color=color, linewidth=2.2,
             label=f'{name} (AUC={auc:.2f})')

ax1.set_xlabel('False Positive Rate', color='#94a3b8', fontsize=8)
ax1.set_ylabel('True Positive Rate', color='#94a3b8', fontsize=8)
ax1.set_title('ROC Curves — All Classifiers', color='white', fontweight='bold', fontsize=10)
ax1.legend(fontsize=7, facecolor='#1e2a3a', labelcolor='white', edgecolor='#334155')
ax1.tick_params(colors='#64748b', labelsize=8)
for spine in ax1.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 2: AUC Bar Chart ───────────────────────────────────────────
ax2 = fig.add_subplot(232)
ax2.set_facecolor('#111827')

names  = list(models.keys())
aucs   = [v[1] for v in models.values()]
cv_aucs = [v[2] for v in models.values()]
colors  = [v[3] for v in models.values()]

x = np.arange(len(names))
bars = ax2.bar(x, aucs, color=colors, alpha=0.85, width=0.35,
               edgecolor='#0d1117', label='Test AUC')
ax2.bar(x + 0.38, cv_aucs, color=colors, alpha=0.45, width=0.35,
        edgecolor='#0d1117', hatch='//', label='5-fold CV AUC')

for i, (a, cv) in enumerate(zip(aucs, cv_aucs)):
    ax2.text(i,      a + 0.01, f'{a:.2f}',  ha='center', va='bottom', color='white', fontsize=8, fontweight='bold')
    ax2.text(i+0.38, cv+ 0.01, f'{cv:.2f}', ha='center', va='bottom', color='#94a3b8', fontsize=7)

ax2.set_xticks(x + 0.19)
ax2.set_xticklabels(names, color='white', fontsize=8, rotation=12)
ax2.set_ylabel('ROC-AUC', color='#94a3b8', fontsize=8)
ax2.set_ylim(0.5, 1.05)
ax2.set_title('Test vs CV AUC Comparison', color='white', fontweight='bold', fontsize=10)
ax2.axhline(1.0, color='#334155', linestyle='--', linewidth=1)
ax2.tick_params(colors='#64748b', labelsize=8)
ax2.legend(fontsize=7, facecolor='#1e2a3a', labelcolor='white', edgecolor='#334155')
for spine in ax2.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 3: RF Feature Importances (top 15) ─────────────────────────
ax3 = fig.add_subplot(233)
ax3.set_facecolor('#111827')

top15 = np.argsort(feat_imp)[::-1][:15]
ax3.barh(range(15), feat_imp[top15[::-1]], color=COLORS['RF'], alpha=0.8,
         height=0.7, edgecolor='#0d1117')
ax3.set_yticks(range(15))
ax3.set_yticklabels([FEAT_NAMES[i][:20] for i in top15[::-1]], fontsize=7, color='white')
ax3.set_xlabel('Gini Importance', color='#94a3b8', fontsize=8)
ax3.set_title('Random Forest Feature Importances', color='white', fontweight='bold', fontsize=10)
ax3.tick_params(colors='#64748b', labelsize=8)
for spine in ax3.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 4: Decision Tree Concept Diagram ───────────────────────────
ax4 = fig.add_subplot(234)
ax4.set_facecolor('#111827')
ax4.set_xlim(0, 10); ax4.set_ylim(0, 10)
ax4.axis('off')

# Draw a simple tree
def draw_node(ax, x, y, text, color, size=0.6):
    rect = plt.Rectangle((x-size, y-0.35), size*2, 0.7,
                          color=color, alpha=0.9, zorder=3)
    ax.add_patch(rect)
    ax.text(x, y, text, ha='center', va='center', fontsize=6.5,
            color='white' if color != '#fbbf24' else '#000', fontweight='bold', zorder=4)

def draw_edge(ax, x1, y1, x2, y2, label='', color='#64748b'):
    ax.annotate('', xy=(x2, y2+0.35), xytext=(x1, y1-0.35),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.2))
    mx, my = (x1+x2)/2, (y1+y2)/2
    if label:
        ax.text(mx+0.2, my, label, fontsize=6, color='#94a3b8')

# Root
draw_node(ax4, 5, 9.3, 'logP > 1.5?', '#38bdf8')
draw_edge(ax4, 4.2, 9.3, 2.5, 7.8, 'No  (hydrophilic)')
draw_edge(ax4, 5.8, 9.3, 7.5, 7.8, 'Yes (lipophilic)')

draw_node(ax4, 2.5, 7.4, 'mol_weight < 400?', '#38bdf8')
draw_node(ax4, 7.5, 7.4, 'n_rings > 1?', '#38bdf8')

draw_edge(ax4, 1.8, 7.4, 1.0, 5.9, 'No')
draw_edge(ax4, 3.2, 7.4, 4.0, 5.9, 'Yes')
draw_edge(ax4, 6.8, 7.4, 6.0, 5.9, 'No')
draw_edge(ax4, 8.2, 7.4, 9.0, 5.9, 'Yes')

draw_node(ax4, 1.0, 5.5, '→ BBB-', COLORS['neg'])
draw_node(ax4, 4.0, 5.5, 'HBA < 5?', '#38bdf8')
draw_node(ax4, 6.0, 5.5, '→ BBB+', COLORS['pos'])
draw_node(ax4, 9.0, 5.5, '→ BBB+', COLORS['pos'])

draw_edge(ax4, 3.3, 5.5, 2.8, 4.0, 'No')
draw_edge(ax4, 4.7, 5.5, 5.2, 4.0, 'Yes')
draw_node(ax4, 2.8, 3.6, '→ BBB-', COLORS['neg'])
draw_node(ax4, 5.2, 3.6, '→ BBB+', COLORS['pos'])

ax4.text(5, 10.1, 'Decision Tree Logic (Single Tree in Forest)',
         ha='center', color='white', fontsize=9, fontweight='bold')
ax4.text(5, 9.9, '200 such trees → majority vote = Random Forest',
         ha='center', color='#64748b', fontsize=7)

# ── Plot 5: Gradient Boosting — cumulative AUC over trees ───────────
ax5 = fig.add_subplot(235)
ax5.set_facecolor('#111827')

staged_proba = list(gb.staged_predict_proba(X_test))
staged_aucs  = [roc_auc_score(y_test, p[:,1]) for p in staged_proba]
ax5.plot(range(1, len(staged_aucs)+1), staged_aucs,
         color=COLORS['GB'], linewidth=2)
ax5.axhline(auc_rf,  color=COLORS['RF'],  linewidth=1.2, linestyle='--',
            label=f'RF AUC={auc_rf:.2f}')
ax5.axhline(auc_svm, color=COLORS['SVM'], linewidth=1.2, linestyle=':',
            label=f'SVM AUC={auc_svm:.2f}')
ax5.set_xlabel('Number of Boosting Rounds', color='#94a3b8', fontsize=8)
ax5.set_ylabel('Test ROC-AUC', color='#94a3b8', fontsize=8)
ax5.set_title('Gradient Boosting: AUC vs Training Rounds', color='white',
              fontweight='bold', fontsize=10)
ax5.legend(fontsize=7, facecolor='#1e2a3a', labelcolor='white', edgecolor='#334155')
ax5.tick_params(colors='#64748b', labelsize=8)
for spine in ax5.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 6: Molecule-level prediction breakdown ──────────────────────
ax6 = fig.add_subplot(236)
ax6.set_facecolor('#111827')

# Show test molecules with all model predictions
test_names = df['name'].iloc[idx_test].values
preds = {
    'LR':  lr.predict(X_test_s),
    'RF':  rf.predict(X_test),
    'SVM': svm.predict(X_test_s),
    'GB':  gb.predict(X_test),
}

x_mol = np.arange(len(test_names))
width = 0.2
offset = 0
for i, (name, prd) in enumerate(preds.items()):
    color = list(COLORS.values())[i]
    bars = ax6.bar(x_mol + offset, prd, width, color=color, alpha=0.75,
                   label=name, edgecolor='#0d1117')
    offset += width + 0.02

# True labels
ax6.scatter(x_mol + 0.3, y_test + 0.05, marker='*', s=60,
           color=COLORS['gold'], zorder=5, label='True label')

ax6.set_xticks(x_mol + 0.3)
ax6.set_xticklabels([n[:10] for n in test_names], rotation=45, ha='right',
                     fontsize=6.5, color='white')
ax6.set_yticks([0, 1])
ax6.set_yticklabels(['BBB-', 'BBB+'], color='white', fontsize=8)
ax6.set_title('Predictions per Test Molecule (★ = true label)',
              color='white', fontweight='bold', fontsize=9)
ax6.legend(fontsize=7, facecolor='#1e2a3a', labelcolor='white',
           edgecolor='#334155', loc='upper right')
ax6.tick_params(colors='#64748b', labelsize=7)
for spine in ax6.spines.values(): spine.set_edgecolor('#1e2a3a')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/mnt/user-data/outputs/lesson2_RF_SVM_GB.png',
            dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("\n✓ Plot saved: lesson2_RF_SVM_GB.png")

# ── Final Summary Table ──────────────────────────────────────────────
print(f"""
╔═══════════════════════════════════════════════════════════════╗
║  LESSON 2 BENCHMARK SUMMARY                                  ║
╠══════════════════╦═══════════╦═══════════╦════════════════════╣
║  Algorithm       ║ Test AUC  ║ CV AUC    ║ Best For           ║
╠══════════════════╬═══════════╬═══════════╬════════════════════╣
║  Logistic Reg.   ║   {auc_lr:.3f}   ║   {cv_lr:.3f}   ║ Baseline, interp.  ║
║  Random Forest   ║   {auc_rf:.3f}   ║   {cv_rf:.3f}   ║ Feature importance ║
║  SVM (RBF)       ║   {auc_svm:.3f}   ║   {cv_svm:.3f}   ║ Small datasets     ║
║  Gradient Boost  ║   {auc_gb:.3f}   ║   {cv_gb:.3f}   ║ Often best overall ║
╠══════════════════╩═══════════╩═══════════╩════════════════════╣
║                                                              ║
║  KEY TAKEAWAYS:                                              ║
║  ✓ RF & GB don't need feature scaling — built-in robustness  ║
║  ✓ SVM REQUIRES scaling — sensitive to feature magnitudes   ║
║  ✓ GB learns iteratively — inspect staged AUC for insight   ║
║  ✓ RF gives free feature importance via Gini scores         ║
║                                                              ║
║  NEXT LESSON:                                               ║
║  → Neural Networks (MLP) — forward pass, backprop           ║
║  → Build a neural network from SCRATCH in NumPy             ║
╚══════════════════════════════════════════════════════════════╝
""")
import pickle
with open('/home/claude/models_l2.pkl','wb') as f:
    pickle.dump({'rf':rf,'svm':svm,'gb':gb,'lr':lr}, f)
