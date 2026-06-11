import pandas as pd

# ── Load both CSVs ─────────────────────────────────────────
custom = pd.read_csv("bbbp_custom_features.csv")   # your 54-dim fingerprint
morgan = pd.read_csv("bbbp_morgan_features.csv")   # 2039 valid molecules

# ── Align on name (or swap to "smiles" if names are inconsistent) ──
valid_names = set(morgan["name"])
custom_filtered = custom[custom["name"].isin(valid_names)].reset_index(drop=True)

# ── Save ───────────────────────────────────────────────────
custom_filtered.to_csv("bbbp_custom_features_filtered.csv", index=False)

print(f"Original custom : {custom.shape}")
print(f"Filtered custom : {custom_filtered.shape}")
print(f"Morgan          : {morgan.shape}")
print(f"Dropped         : {len(custom) - len(custom_filtered)}")