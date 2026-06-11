"""
╔══════════════════════════════════════════════════════════════════╗
║  MOLECULAR CLASSIFICATION WITH DEEP LEARNING                    ║
║  LESSON 3: Neural Networks — Built from Scratch + MLP           ║
║                                                                  ║
║  We implement forward pass AND backpropagation in pure NumPy.  ║
║  Then use sklearn's MLP. Then compare everything.              ║
╚══════════════════════════════════════════════════════════════════╝

WHAT WE LEARN TODAY:
  1. The neuron: weights, bias, activation function
  2. Forward pass: how predictions flow through a network
  3. Backpropagation: how gradients flow backwards (the core of DL)
  4. Implement a 2-layer neural net in pure NumPy
  5. Use sklearn MLP as production version
  6. Final benchmark: ALL 5 algorithms compared
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from sklearn.preprocessing import StandardScaler
import pickle, warnings
warnings.filterwarnings('ignore')
np.random.seed(42)

plt.style.use('dark_background')
COLORS = {'LR':'#38bdf8','RF':'#34d399','SVM':'#a78bfa',
          'GB':'#fb923c','MLP':'#f472b6',
          'pos':'#34d399','neg':'#f87171','gold':'#fbbf24'}

# ── Load data ─────────────────────────────────────────────────────
X = np.load('/home/claude/X_mol.npy')
y = np.load('/home/claude/y_mol.npy')
with open('/home/claude/scaler.pkl','rb') as f: scaler = pickle.load(f)
with open('/home/claude/models_l2.pkl','rb') as f: prev = pickle.load(f)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)


# ═══════════════════════════════════════════════════════════════════
# THE NEURON — FUNDAMENTAL BUILDING BLOCK
# ═══════════════════════════════════════════════════════════════════
print("=" * 65)
print("  THE NEURON: BUILDING BLOCK OF ALL NEURAL NETWORKS")
print("=" * 65)
print("""
A single neuron:
                   x₁ ──w₁──┐
                   x₂ ──w₂──┤
                   x₃ ──w₃──┼──→  z = Σ(wᵢxᵢ) + b  ──→  a = σ(z)
                    ⋮       ┤
                   xₙ ──wₙ──┘
                   
  z = linear combination (raw score)
  a = activation function applied to z  →  output of neuron

ACTIVATION FUNCTIONS:
  ReLU:    σ(z) = max(0, z)          [most used in hidden layers]
  Sigmoid: σ(z) = 1/(1+e^-z)        [output layer, binary class]
  Tanh:    σ(z) = (e^z - e^-z)/(e^z + e^-z)

A LAYER = many neurons applied in parallel to the same input.
A NETWORK = layers stacked sequentially.
""")


# ═══════════════════════════════════════════════════════════════════
# STEP 1 — FORWARD PASS (how predictions flow FORWARD)
# ═══════════════════════════════════════════════════════════════════
print("=" * 65)
print("  STEP 1: FORWARD PASS — Building Predictions Layer by Layer")
print("=" * 65)

def relu(z):      return np.maximum(0, z)
def sigmoid(z):   return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def relu_grad(z): return (z > 0).astype(float)

class MolecularNN:
    """
    Two-hidden-layer neural network for molecular classification.
    Implemented entirely in NumPy — no deep learning framework.
    
    Architecture:
      Input (54 features)  →  Hidden1 (32 neurons, ReLU)
                           →  Hidden2 (16 neurons, ReLU)
                           →  Output  ( 1 neuron, Sigmoid)
    """
    
    def __init__(self, input_dim, h1=32, h2=16, lr=0.001):
        self.lr = lr
        # He initialisation (for ReLU layers)
        # Variance = 2 / fan_in → prevents vanishing/exploding gradients
        self.W1 = np.random.randn(input_dim, h1) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(h1)
        self.W2 = np.random.randn(h1, h2) * np.sqrt(2.0 / h1)
        self.b2 = np.zeros(h2)
        self.W3 = np.random.randn(h2, 1) * np.sqrt(2.0 / h2)
        self.b3 = np.zeros(1)
        self.losses = []
        
    def forward(self, X):
        """
        Forward pass: input → layer1 → layer2 → output
        Returns predictions AND caches intermediate values for backprop.
        """
        # Layer 1: linear → ReLU
        self.z1 = X @ self.W1 + self.b1      # (n, h1)
        self.a1 = relu(self.z1)               # (n, h1)
        
        # Layer 2: linear → ReLU
        self.z2 = self.a1 @ self.W2 + self.b2  # (n, h2)
        self.a2 = relu(self.z2)                 # (n, h2)
        
        # Output: linear → Sigmoid
        self.z3 = self.a2 @ self.W3 + self.b3  # (n, 1)
        self.a3 = sigmoid(self.z3)              # (n, 1) — BBB probability
        
        return self.a3
    
    def compute_loss(self, y_true, y_pred):
        """
        Binary cross-entropy loss:
        L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]
        
        Measures how wrong our predictions are.
        Perfect predictions → L = 0
        Random predictions  → L ≈ 0.693 (log 2)
        """
        eps = 1e-9  # prevent log(0)
        return -np.mean(
            y_true * np.log(y_pred + eps) + 
            (1 - y_true) * np.log(1 - y_pred + eps)
        )
    
    def backward(self, X, y_true):
        """
        Backpropagation: compute gradients using chain rule.
        
        Chain rule:  ∂L/∂W1 = ∂L/∂a3 · ∂a3/∂z3 · ∂z3/∂a2
                              · ∂a2/∂z2 · ∂z2/∂a1
                              · ∂a1/∂z1 · ∂z1/∂W1
        
        We compute these from OUTPUT back to INPUT.
        """
        n = X.shape[0]
        y = y_true.reshape(-1, 1)
        
        # ── Output layer gradient ───────────────────────────────────
        # ∂L/∂z3 = (ŷ - y) / n   [combined sigmoid + BCE gradient]
        dz3 = (self.a3 - y) / n              # (n, 1)
        dW3 = self.a2.T @ dz3               # (h2, 1)
        db3 = dz3.sum(axis=0)               # (1,)
        
        # ── Hidden layer 2 gradient ─────────────────────────────────
        # ∂L/∂a2 = dz3 @ W3.T
        # ∂L/∂z2 = ∂L/∂a2 * ReLU'(z2)   [element-wise, chain rule]
        da2 = dz3 @ self.W3.T              # (n, h2)
        dz2 = da2 * relu_grad(self.z2)    # (n, h2)
        dW2 = self.a1.T @ dz2             # (h1, h2)
        db2 = dz2.sum(axis=0)             # (h2,)
        
        # ── Hidden layer 1 gradient ─────────────────────────────────
        da1 = dz2 @ self.W2.T             # (n, h1)
        dz1 = da1 * relu_grad(self.z1)    # (n, h1)
        dW1 = X.T @ dz1                   # (input_dim, h1)
        db1 = dz1.sum(axis=0)             # (h1,)
        
        # ── Gradient descent update (go OPPOSITE to gradient) ───────
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        
    def train(self, X, y, X_val=None, y_val=None, epochs=500, batch_size=16, verbose=True):
        """Mini-batch stochastic gradient descent training loop."""
        n = X.shape[0]
        val_losses = []
        
        for epoch in range(epochs):
            # Shuffle training data
            idx = np.random.permutation(n)
            X_shuf, y_shuf = X[idx], y[idx]
            
            # Mini-batch updates
            for start in range(0, n, batch_size):
                Xb = X_shuf[start:start+batch_size]
                yb = y_shuf[start:start+batch_size]
                self.forward(Xb)
                self.backward(Xb, yb)
            
            # Compute epoch loss on full training set
            y_pred_train = self.forward(X).flatten()
            loss = self.compute_loss(y, y_pred_train)
            self.losses.append(loss)
            
            if X_val is not None:
                y_pred_val = self.forward(X_val).flatten()
                val_loss = self.compute_loss(y_val, y_pred_val)
                val_losses.append(val_loss)
            
            if verbose and epoch % 100 == 0:
                auc = roc_auc_score(y, y_pred_train > 0.5)
                print(f"  Epoch {epoch:>4}: loss={loss:.4f}  train_AUC={auc:.3f}")
        
        return val_losses
    
    def predict_proba(self, X):
        return self.forward(X).flatten()
    
    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


print("\nArchitecture: 54 → 32 (ReLU) → 16 (ReLU) → 1 (Sigmoid)")
print(f"Parameters: {54*32 + 32 + 32*16 + 16 + 16*1 + 1:,} total weights & biases")
print(f"\nTraining our NumPy neural network (500 epochs)...")

nn = MolecularNN(input_dim=X_train_s.shape[1], h1=32, h2=16, lr=0.005)
val_losses = nn.train(X_train_s, y_train,
                       X_val=X_test_s, y_val=y_test,
                       epochs=500, batch_size=8, verbose=True)

y_prob_nn = nn.predict_proba(X_test_s)
y_pred_nn = nn.predict(X_test_s)
auc_nn    = roc_auc_score(y_test, y_prob_nn)

print(f"\nNumPy Neural Network Results:")
print(f"  Test ROC-AUC : {auc_nn:.3f}")
print(classification_report(y_test, y_pred_nn, target_names=['BBB-','BBB+']))


# ═══════════════════════════════════════════════════════════════════
# STEP 2 — sklearn MLP (production-grade)
# ═══════════════════════════════════════════════════════════════════
print("=" * 65)
print("  STEP 2: sklearn MLP — Production Neural Network")
print("=" * 65)
print("""
sklearn's MLPClassifier implements the same concept but with:
  - Faster optimisation (Adam vs simple SGD)
  - L2 regularisation (alpha parameter)
  - Early stopping on validation loss
  - Better numerical stability
""")

mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32, 16),  # 3 hidden layers
    activation='relu',
    solver='adam',         # adaptive learning rate optimiser
    alpha=0.001,           # L2 regularisation strength
    learning_rate_init=0.001,
    max_iter=1000,
    early_stopping=True,   # stop if val loss doesn't improve
    validation_fraction=0.15,
    n_iter_no_change=30,
    random_state=42
)
mlp.fit(X_train_s, y_train)

y_prob_mlp = mlp.predict_proba(X_test_s)[:, 1]
y_pred_mlp = mlp.predict(X_test_s)
auc_mlp    = roc_auc_score(y_test, y_prob_mlp)
cv_mlp     = cross_val_score(mlp, scaler.transform(X), y, cv=5, scoring='roc_auc').mean()

print(f"sklearn MLP Results:")
print(f"  Hidden layers : {mlp.hidden_layer_sizes}")
print(f"  Iterations    : {mlp.n_iter_} (stopped early)")
print(f"  Test ROC-AUC  : {auc_mlp:.3f}")
print(f"  5-fold CV AUC : {cv_mlp:.3f}")
print(classification_report(y_test, y_pred_mlp, target_names=['BBB-','BBB+']))


# ═══════════════════════════════════════════════════════════════════
# VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(20, 16), facecolor='#0d1117')
fig.suptitle('Lesson 3: Neural Networks — Forward Pass · Backpropagation · Full Benchmark',
             color='white', fontsize=13, fontweight='bold', y=0.98)

# ── Plot 1: Training loss curve (NumPy NN) ──────────────────────────
ax1 = fig.add_subplot(331)
ax1.set_facecolor('#111827')
epochs_range = range(len(nn.losses))
ax1.plot(epochs_range, nn.losses, color=COLORS['MLP'], lw=2, label='Train loss')
ax1.plot(epochs_range, val_losses, color=COLORS['gold'], lw=1.5,
         linestyle='--', label='Val loss', alpha=0.8)
ax1.set_xlabel('Epoch', color='#94a3b8', fontsize=8)
ax1.set_ylabel('Binary Cross-Entropy Loss', color='#94a3b8', fontsize=8)
ax1.set_title('NumPy NN: Training Curve', color='white', fontweight='bold', fontsize=9)
ax1.legend(fontsize=7, facecolor='#1e2a3a', labelcolor='white', edgecolor='#334155')
ax1.tick_params(colors='#64748b', labelsize=8)
for spine in ax1.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 2: Network architecture diagram ────────────────────────────
ax2 = fig.add_subplot(332)
ax2.set_facecolor('#111827')
ax2.set_xlim(0, 10); ax2.set_ylim(0, 10); ax2.axis('off')

layer_x = [1.0, 3.2, 5.8, 8.0, 9.5]
layer_labels = ['Input\n(54)', 'H1\n(32)', 'H2\n(16)', 'Out\n(1)', '']
layer_colors = ['#38bdf8', COLORS['MLP'], COLORS['MLP'], COLORS['pos'], '']
layer_n = [6, 6, 5, 1]  # neurons to draw per layer (visual only)
layer_real = [54, 32, 16, 1]

y_centers = np.linspace(1.5, 8.5, max(layer_n))

for li, (lx, ln, lc, ll) in enumerate(zip(layer_x[:4], layer_n, layer_colors, layer_labels)):
    # draw neurons
    ny = np.linspace(2.0, 8.0, ln)
    for yi in ny:
        circle = plt.Circle((lx, yi), 0.28, color=lc, alpha=0.8, zorder=3)
        ax2.add_patch(circle)
    
    # connections to next layer
    if li < 3:
        ny_next = np.linspace(2.0, 8.0, layer_n[li+1])
        lx_next = layer_x[li+1]
        for ya in ny[:3]:  # draw subset of connections
            for yb in ny_next[:3]:
                ax2.plot([lx+0.28, lx_next-0.28], [ya, yb],
                        color='#1e3a5a', lw=0.6, alpha=0.5, zorder=1)
    
    ax2.text(lx, 0.8, ll, ha='center', color='white', fontsize=8, fontweight='bold')
    ax2.text(lx, 9.3, f'{["ReLU","ReLU","ReLU","Sigmoid",""][li]}',
            ha='center', color='#64748b', fontsize=7)

ax2.text(5, 0.2, 'Architecture: 54→32→16→1', ha='center', color='#94a3b8', fontsize=8)
ax2.set_title('Neural Network Architecture', color='white', fontweight='bold', fontsize=9)

# ── Plot 3: Backprop gradient flow visualisation ─────────────────────
ax3 = fig.add_subplot(333)
ax3.set_facecolor('#111827'); ax3.axis('off')
ax3.set_xlim(0,10); ax3.set_ylim(0,10)
ax3.set_title('Backpropagation: Chain Rule', color='white', fontweight='bold', fontsize=9)

steps = [
    (5, 9.2, '∂L/∂ŷ = (ŷ - y)/n', COLORS['neg']),
    (5, 7.8, '∂L/∂z₃ = ∂L/∂ŷ · sigmoid\'(z₃)', COLORS['MLP']),
    (5, 6.4, '∂L/∂W₃ = a₂ᵀ · ∂L/∂z₃', COLORS['MLP']),
    (5, 5.0, '∂L/∂a₂ = ∂L/∂z₃ · W₃ᵀ', '#a78bfa'),
    (5, 3.6, '∂L/∂z₂ = ∂L/∂a₂ · ReLU\'(z₂)', '#a78bfa'),
    (5, 2.2, '∂L/∂W₂ = a₁ᵀ · ∂L/∂z₂', '#38bdf8'),
    (5, 0.8, '∂L/∂W₁ = Xᵀ · ∂L/∂z₁', '#38bdf8'),
]
ax3.annotate('', xy=(5, 0.3), xytext=(5, 9.0),
            arrowprops=dict(arrowstyle='<-', color='#fb923c', lw=2))
ax3.text(6.5, 5, '← Gradients\n   flow back', color='#fb923c', fontsize=8, va='center')
for x, y_pos, text, color in steps:
    ax3.text(x, y_pos, text, ha='center', color=color, fontsize=7.5,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='#111827',
                     edgecolor=color, alpha=0.8))

# ── Plot 4: sklearn MLP loss curve ─────────────────────────────────
ax4 = fig.add_subplot(334)
ax4.set_facecolor('#111827')
ax4.plot(mlp.loss_curve_, color=COLORS['MLP'], lw=2)
if hasattr(mlp, 'validation_scores_') and mlp.validation_scores_ is not None:
    ax4.plot(mlp.validation_scores_, color=COLORS['gold'], lw=1.5,
             linestyle='--', label='Val score')
ax4.set_xlabel('Iteration', color='#94a3b8', fontsize=8)
ax4.set_ylabel('Loss', color='#94a3b8', fontsize=8)
ax4.set_title('sklearn MLP Training (Adam optimiser)', color='white', fontweight='bold', fontsize=9)
ax4.tick_params(colors='#64748b', labelsize=8)
for spine in ax4.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 5: ROC all 5 algorithms ────────────────────────────────────
ax5 = fig.add_subplot(335)
ax5.set_facecolor('#111827')

# Get previous model probabilities
lr_prob  = prev['lr'].predict_proba(X_test_s)[:,1]
rf_prob  = prev['rf'].predict_proba(X_test)[:,1]
svm_prob = prev['svm'].predict_proba(X_test_s)[:,1]
gb_prob  = prev['gb'].predict_proba(X_test)[:,1]

all_models = {
    'Logistic Reg':   (lr_prob,   COLORS['LR']),
    'Random Forest':  (rf_prob,   COLORS['RF']),
    'SVM (RBF)':     (svm_prob,  COLORS['SVM']),
    'Gradient Boost': (gb_prob,   COLORS['GB']),
    'NumPy NN':       (y_prob_nn, '#ff6eb4'),
    'sklearn MLP':    (y_prob_mlp,COLORS['MLP']),
}
ax5.plot([0,1],[0,1],'--',color='#334155',lw=1,label='Random')
for name, (proba, color) in all_models.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax5.plot(fpr, tpr, color=color, lw=2, label=f'{name} ({auc:.2f})')
ax5.set_xlabel('FPR', color='#94a3b8', fontsize=8)
ax5.set_ylabel('TPR', color='#94a3b8', fontsize=8)
ax5.set_title('ROC: All 6 Models', color='white', fontweight='bold', fontsize=9)
ax5.legend(fontsize=6.5, facecolor='#1e2a3a', labelcolor='white', edgecolor='#334155')
ax5.tick_params(colors='#64748b', labelsize=8)
for spine in ax5.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 6: FINAL BENCHMARK BAR CHART ───────────────────────────────
ax6 = fig.add_subplot(336)
ax6.set_facecolor('#111827')

final_names = list(all_models.keys())
final_aucs  = [roc_auc_score(y_test, p) for p, _ in all_models.values()]
final_colors= [c for _, c in all_models.values()]

bars = ax6.barh(range(len(final_names)), final_aucs,
               color=final_colors, alpha=0.85, height=0.6, edgecolor='#0d1117')
ax6.set_yticks(range(len(final_names)))
ax6.set_yticklabels(final_names, color='white', fontsize=8)
ax6.set_xlabel('Test ROC-AUC', color='#94a3b8', fontsize=8)
ax6.set_title('Final Benchmark: All Models', color='white', fontweight='bold', fontsize=9)
ax6.axvline(0.5, color='#334155', lw=1, linestyle='--')
for i, (bar, auc) in enumerate(zip(bars, final_aucs)):
    ax6.text(auc + 0.005, i, f'{auc:.3f}', va='center', color='white', fontsize=8, fontweight='bold')
ax6.set_xlim(0.4, 1.05)
ax6.tick_params(colors='#64748b', labelsize=8)
for spine in ax6.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 7: ReLU and Sigmoid visualised ─────────────────────────────
ax7 = fig.add_subplot(337)
ax7.set_facecolor('#111827')
z = np.linspace(-4, 4, 300)
ax7.plot(z, relu(z),    color=COLORS['MLP'],  lw=2.5, label='ReLU = max(0,z)')
ax7.plot(z, sigmoid(z), color=COLORS['gold'], lw=2.5, label='Sigmoid = 1/(1+e⁻ᶻ)')
ax7.plot(z, np.tanh(z), color=COLORS['LR'],   lw=2.0, label='Tanh', linestyle='--')
ax7.axhline(0, color='#334155', lw=1); ax7.axvline(0, color='#334155', lw=1)
ax7.set_xlabel('z (pre-activation)', color='#94a3b8', fontsize=8)
ax7.set_ylabel('Activation output', color='#94a3b8', fontsize=8)
ax7.set_title('Activation Functions', color='white', fontweight='bold', fontsize=9)
ax7.legend(fontsize=7.5, facecolor='#1e2a3a', labelcolor='white', edgecolor='#334155')
ax7.tick_params(colors='#64748b', labelsize=8)
for spine in ax7.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 8: Prediction confidence all models ─────────────────────────
ax8 = fig.add_subplot(338)
ax8.set_facecolor('#111827')
mol_names_short = ['Asp','Ben','Mor','Gab','Bup','Met','Van','Lev','Raz','Cap']

for i, (name, (proba, color)) in enumerate(list(all_models.items())[:4]):
    ax8.scatter(range(len(y_test)), proba,
               color=color, alpha=0.7, s=40, label=name, zorder=2+i)

ax8.scatter(range(len(y_test)), y_test,
           color=COLORS['gold'], s=80, marker='*', zorder=10, label='True label')
ax8.axhline(0.5, color='white', lw=1, linestyle='--', alpha=0.5)
ax8.set_xticks(range(len(y_test)))
ax8.set_xticklabels([f'M{i+1}' for i in range(len(y_test))],
                    color='white', fontsize=7, rotation=45)
ax8.set_ylabel('P(BBB+)', color='#94a3b8', fontsize=8)
ax8.set_title('Prediction Confidence per Test Molecule', color='white', fontweight='bold', fontsize=9)
ax8.legend(fontsize=6.5, facecolor='#1e2a3a', labelcolor='white',
           edgecolor='#334155', loc='upper right')
ax8.tick_params(colors='#64748b', labelsize=8)
for spine in ax8.spines.values(): spine.set_edgecolor('#1e2a3a')

# ── Plot 9: Algorithm family tree ────────────────────────────────────
ax9 = fig.add_subplot(339)
ax9.set_facecolor('#111827'); ax9.axis('off')
ax9.set_xlim(0,10); ax9.set_ylim(0,10)
ax9.set_title('ML Algorithm Landscape (This Course)', color='white', fontweight='bold', fontsize=9)

tree_data = [
    (5, 9.5, 'Molecular\nClassification', '#334155', 10),
    (2.5, 7.8, 'Linear\nModels', COLORS['LR'], 9),
    (7.5, 7.8, 'Non-Linear\nModels', '#334155', 9),
    (1.0, 6.0, 'Logistic\nReg.', COLORS['LR'], 8),   # L1
    (4.0, 6.0, 'Kernel\nSVM', COLORS['SVM'], 8),      # L3
    (6.5, 6.0, 'Tree\nEnsembles', COLORS['RF'], 8),  # L2
    (9.0, 6.0, 'Neural\nNets', COLORS['MLP'], 8),    # L3
    (5.5, 4.2, 'Random\nForest', COLORS['RF'], 7),   # L2
    (7.5, 4.2, 'Grad.\nBoost', COLORS['GB'], 7),     # L2
    (8.0, 2.4, 'MLP', COLORS['MLP'], 7),             # L3
    (9.8, 2.4, 'CNN/RNN\n(L4)', '#64748b', 7),
]
edges = [(0,1),(0,2),(1,2),(1,3),(2,4),(2,5),(2,6),(5,7),(5,8),(6,9),(6,10)]

for i, j in edges:
    ax9.plot([tree_data[i][0], tree_data[j][0]],
             [tree_data[i][1]-0.4, tree_data[j][1]+0.4],
             color='#1e2a3a', lw=1.2, zorder=1)

for (x,y,label,color,size) in tree_data:
    ax9.text(x, y, label, ha='center', va='center', fontsize=6.5,
            color='white' if color != '#334155' else '#94a3b8',
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', facecolor=color,
                     edgecolor='#0d1117', alpha=0.9), zorder=3)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/mnt/user-data/outputs/lesson3_neural_networks.png',
            dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("\n✓ Plot saved: lesson3_neural_networks.png")

# ── FINAL LEADERBOARD ────────────────────────────────────────────────
print(f"""
╔═══════════════════════════════════════════════════════════════╗
║  FINAL LEADERBOARD — All 6 Algorithms on BBB Dataset         ║
╠══════════════════════╦═══════════════════════════════════════╣
║  Algorithm           ║  Test ROC-AUC  Comments               ║
╠══════════════════════╬═══════════════════════════════════════╣
║  Logistic Regression ║    {roc_auc_score(y_test,lr_prob):.3f}      Linear baseline       ║
║  Random Forest       ║    {roc_auc_score(y_test,rf_prob):.3f}      Ensemble, interpretable║
║  SVM (RBF kernel)    ║    {roc_auc_score(y_test,svm_prob):.3f}      Kernel trick          ║
║  Gradient Boosting   ║    {roc_auc_score(y_test,gb_prob):.3f}      Sequential learning   ║
║  NumPy NN (scratch)  ║    {auc_nn:.3f}      Manual backprop       ║
║  sklearn MLP         ║    {auc_mlp:.3f}      Adam, early stopping  ║
╠══════════════════════╩═══════════════════════════════════════╣
║                                                              ║
║  LESSONS LEARNED:                                            ║
║  ✓ Feature engineering alone → competitive performance      ║
║  ✓ DL (MLP) does NOT always outperform classical methods    ║
║  ✓ On small datasets: RF/LR often beats neural networks     ║
║  ✓ This is EXACTLY the Jardim et al. paper's finding!       ║
║                                                              ║
║  NEXT:                                                       ║
║  → Lesson 4: Graph Neural Networks (molecules as graphs)    ║
║  → Lesson 5: Transformers on SMILES (ChemBERTa-style)       ║
╚══════════════════════════════════════════════════════════════╝
""")
