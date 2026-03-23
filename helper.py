import re
import numpy as np
import pandas as pd

def parse_catalog(text):
    """Extract features from catalog text."""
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
