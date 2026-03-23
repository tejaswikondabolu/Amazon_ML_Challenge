# ===============================================
# SMART PRODUCT PRICING MODEL (Slash Mark Internship Project)
# ===============================================

# Developed as part of an AI & ML Internship Project
# Objective: Predict optimal product prices using NLP and Machine Learning

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# -----------------------------
# Paths
# -----------------------------
TRAIN_CSV = "train.csv"
TEST_CSV  = "test.csv"
OUT_CSV   = "submission_smartpricing.csv"

# -----------------------------
# Helper Functions
# -----------------------------
def parse_catalog(text):
    """Extract key fields like Item Name, Value, Unit, and Pack Count from text."""
    if pd.isna(text):
        text = ""
    m = re.search(r'Item Name:\s*(.+?)(?:\n|$)', text, flags=re.I)
    name = m.group(1).strip() if m else ""
    m = re.search(r'Value:\s*([0-9]+(?:\.[0-9]+)?)', text, flags=re.I)
    value = float(m.group(1)) if m else np.nan
    m = re.search(r'Unit:\s*([^\n\r]+)', text, flags=re.I)
    unit = m.group(1).strip() if m else ""
    m = re.search(r'Pack of\s*(\d+)', text, flags=re.I)
    if not m:
        m = re.search(r'\(Pack of\s*(\d+)\)', text, flags=re.I)
    if not m:
        m = re.search(r'(\d+)\s*(?:per case|case|pack|pk|pcs|pieces|count|ct)\b', text, flags=re.I)
    pack_count = int(m.group(1)) if m else np.nan
    num_bullets = len(re.findall(r'Bullet Point', text, flags=re.I))
    text_len = len(text)
    word_count = len(re.findall(r'\w+', text))
    num_digits = len(re.findall(r'\d', text))
    brand = ""
    if name:
        first = re.split(r'[\s,(/\-:+]+', name)[0]
        brand = re.sub(r'[^A-Za-z0-9&]', '', first).strip().lower()
    return {
        "item_name": name,
        "value_field": value,
        "unit": unit,
        "pack_count": pack_count,
        "num_bullets": num_bullets,
        "text_len": text_len,
        "word_count": word_count,
        "num_digits": num_digits,
        "brand": brand
    }

def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_pred - y_true)
    denom[denom == 0] = 1.0
    return np.mean(diff / denom) * 100.0

# -----------------------------
# Load Data
# -----------------------------
train = pd.read_csv(TRAIN_CSV)
test  = pd.read_csv(TEST_CSV)
print("Train shape:", train.shape, "| Test shape:", test.shape)

# -----------------------------
# Parse catalog_content field
# -----------------------------
train_parsed = pd.DataFrame([parse_catalog(t) for t in train['catalog_content'].fillna('')])
test_parsed  = pd.DataFrame([parse_catalog(t) for t in test['catalog_content'].fillna('')])

train_parsed['has_image'] = (~train['image_link'].isna()) & (train['image_link'].astype(str).str.strip() != "")
test_parsed['has_image']  = (~test['image_link'].isna()) & (test['image_link'].astype(str).str.strip() != "")

train_feat = pd.concat([train[['sample_id','price']], train_parsed], axis=1)
test_feat  = pd.concat([test[['sample_id']], test_parsed], axis=1)

# -----------------------------
# Handle Missing Values
# -----------------------------
for df in [train_feat, test_feat]:
    df['value_field'] = df['value_field'].fillna(train_parsed['value_field'].median())
    df['pack_count']  = df['pack_count'].fillna(1)
    df['brand'] = df['brand'].fillna('unknown')
    df['unit']  = df['unit'].fillna('unknown')

# -----------------------------
# Encode Categorical Features
# -----------------------------
le_brand = LabelEncoder()
le_unit  = LabelEncoder()
le_brand.fit(pd.concat([train_feat['brand'], test_feat['brand']]))
le_unit.fit(pd.concat([train_feat['unit'], test_feat['unit']]))

train_feat['brand_enc'] = le_brand.transform(train_feat['brand'])
test_feat['brand_enc']  = le_brand.transform(test_feat['brand'])
train_feat['unit_enc']  = le_unit.transform(train_feat['unit'])
test_feat['unit_enc']   = le_unit.transform(test_feat['unit'])

# -----------------------------
# Feature Engineering
# -----------------------------
train_feat['price_per_unit'] = train_feat['value_field'] / (train_feat['pack_count'] + 1)
test_feat['price_per_unit']  = test_feat['value_field'] / (test_feat['pack_count'] + 1)

# -----------------------------
# Text Features: TF-IDF + SVD
# -----------------------------
combined_text = pd.concat([train['catalog_content'].fillna(''), test['catalog_content'].fillna('')])
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words='english')
svd = TruncatedSVD(n_components=200, random_state=42)
tfidf_svd = svd.fit_transform(tfidf.fit_transform(combined_text))
n_train = train.shape[0]
tfidf_train, tfidf_test = tfidf_svd[:n_train], tfidf_svd[n_train:]

# Extra TF-IDF for Item Name
name_vec = TfidfVectorizer(max_features=1000, ngram_range=(1,2))
name_svd = TruncatedSVD(n_components=50, random_state=42)
name_svd_all = name_svd.fit_transform(name_vec.fit_transform(
    pd.concat([train_feat['item_name'], test_feat['item_name']]).astype(str)
))
name_svd_train, name_svd_test = name_svd_all[:n_train], name_svd_all[n_train:]

# -----------------------------
# Combine All Features
# -----------------------------
num_cols = ['value_field','pack_count','num_bullets','text_len','word_count',
            'num_digits','brand_enc','unit_enc','has_image','price_per_unit']

scaler = StandardScaler()
X_num_train = scaler.fit_transform(train_feat[num_cols])
X_num_test  = scaler.transform(test_feat[num_cols])

X_train = np.hstack([X_num_train, tfidf_train, name_svd_train])
X_test  = np.hstack([X_num_test,  tfidf_test,  name_svd_test])
y_train = np.log1p(train_feat['price'])

print("Final Shapes → X_train:", X_train.shape, " | X_test:", X_test.shape)

# -----------------------------
# Model Training (5-Fold CV)
# -----------------------------
n_folds = 5
skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
price_buckets = pd.qcut(train['price'], q=5, labels=False, duplicates='drop')

oof = np.zeros(len(train))
test_preds = np.zeros(len(test))
fold_smapes = []
best_iters = []

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, price_buckets)):
    print(f"\n--- Fold {fold+1} ---")
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train[tr_idx], y_train[val_idx]

    model = lgb.LGBMRegressor(
        n_estimators=20000,
        learning_rate=0.03,
        num_leaves=128,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=0.3,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              eval_metric='l2',
              callbacks=[lgb.early_stopping(200), lgb.log_evaluation(400)])
    
    best_iter = getattr(model, 'best_iteration_', 10000)
    best_iters.append(best_iter)

    val_pred = np.expm1(model.predict(X_val, num_iteration=best_iter))
    val_true = train['price'].values[val_idx]
    s = smape(val_true, val_pred)
    fold_smapes.append(s)
    print(f"Fold {fold+1} SMAPE: {s:.3f}%")

    test_preds += model.predict(X_test, num_iteration=best_iter) / n_folds

# -----------------------------
# Evaluate and Retrain
# -----------------------------
overall_smape = smape(train['price'], np.expm1(oof))
print("\nFold SMAPEs:", ["{:.2f}%".format(x) for x in fold_smapes])
print("Overall OOF SMAPE: {:.3f}%".format(overall_smape))

final_n = int(np.mean(best_iters))
print("\nRetraining final model with n_estimators =", final_n)

final_model = lgb.LGBMRegressor(
    n_estimators=final_n,
    learning_rate=0.03,
    num_leaves=128,
    random_state=42,
    n_jobs=-1
)
final_model.fit(X_train, y_train)
pred_full = np.expm1(final_model.predict(X_test))
pred_full = np.clip(pred_full, 0.01, None)


import pickle

# -----------------------------
# Save all trained artifacts for UI
# -----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(final_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

with open("svd.pkl", "wb") as f:
    pickle.dump(svd, f)

with open("name_vec.pkl", "wb") as f:
    pickle.dump(name_vec, f)

with open("name_svd.pkl", "wb") as f:
    pickle.dump(name_svd, f)

with open("le_brand.pkl", "wb") as f:
    pickle.dump(le_brand, f)

with open("le_unit.pkl", "wb") as f:
    pickle.dump(le_unit, f)

# -----------------------------
# Save Final Submission
# -----------------------------
pd.DataFrame({'sample_id': test['sample_id'], 'price': pred_full}).to_csv(OUT_CSV, index=False)
print("\n✅ Submission saved as:", OUT_CSV)


