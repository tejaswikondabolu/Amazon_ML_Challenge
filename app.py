import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
from helper import parse_catalog

st.set_page_config(page_title="Smart Product Pricing + XAI", page_icon="💰")
st.title("💰 Smart Product Pricing with Explainable AI")

# -----------------------------
# Load Models & Transformers
# -----------------------------
@st.cache_resource
def load_models():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('tfidf.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('svd.pkl', 'rb') as f:
        svd = pickle.load(f)
    with open('name_vec.pkl', 'rb') as f:
        name_vec = pickle.load(f)
    with open('name_svd.pkl', 'rb') as f:
        name_svd = pickle.load(f)
    with open('le_brand.pkl', 'rb') as f:
        le_brand = pickle.load(f)
    with open('le_unit.pkl', 'rb') as f:
        le_unit = pickle.load(f)
    return model, scaler, tfidf, svd, name_vec, name_svd, le_brand, le_unit

final_model, scaler, tfidf, svd, name_vec, name_svd, le_brand, le_unit = load_models()

# -----------------------------
# User Input
# -----------------------------
catalog_input = st.text_area("Paste Catalog Content Here", height=200)
image_link = st.text_input("Image Link (Optional)")

if st.button("Predict Price"):
    if not catalog_input.strip():
        st.warning("Please enter catalog content!")
    else:
        # -----------------------------
        # Parse & Feature Engineering
        # -----------------------------
        parsed = pd.DataFrame([parse_catalog(catalog_input)])
        parsed['has_image'] = bool(image_link.strip())
        parsed['value_field'] = parsed['value_field'].fillna(1)
        parsed['pack_count'] = parsed['pack_count'].fillna(1)
        parsed['price_per_unit'] = parsed['value_field'] / (parsed['pack_count'] + 1)
        parsed['brand_enc'] = le_brand.transform(parsed['brand'].fillna('unknown'))
        parsed['unit_enc'] = le_unit.transform(parsed['unit'].fillna('unknown'))

        num_cols = ['value_field','pack_count','num_bullets','text_len','word_count',
                    'num_digits','brand_enc','unit_enc','has_image','price_per_unit']
        X_num = scaler.transform(parsed[num_cols])
        X_text = svd.transform(tfidf.transform([catalog_input]))
        X_name = name_svd.transform(name_vec.transform(parsed['item_name'].astype(str)))
        X_final = np.hstack([X_num, X_text, X_name])

        # -----------------------------
        # Prediction
        # -----------------------------
        price_pred = np.expm1(final_model.predict(X_final))[0]
        st.success(f"Predicted Price: ₹{price_pred:.2f}")

        # -----------------------------
        # Explainable AI using SHAP
        # -----------------------------
        explainer = shap.TreeExplainer(final_model)
        shap_values = explainer.shap_values(X_final)

        st.subheader("Feature Contributions (SHAP values)")
        shap_df = pd.DataFrame({
            'Feature': num_cols,
            'SHAP Value': shap_values[0][:len(num_cols)]
        }).sort_values(by='SHAP Value', key=abs, ascending=False)
        st.table(shap_df)
