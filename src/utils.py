import pandas as pd

def split_listlike(val):
    if pd.isna(val):
        return []
    if isinstance(val, list):
        return val
    return str(val).split(",")

def normalize_gender(val):
    if pd.isna(val):
        return val
    val = str(val).strip().lower()
    if val in ["e", "erkek", "male"]:
        return "Erkek"
    elif val in ["k", "kadın", "female"]:
        return "Kadın"
    return val

def normalize_blood_type(val):
    if pd.isna(val):
        return val
    val = str(val).strip().upper()
    allowed = ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
    return val if val in allowed else None

def normalize_nationality(val):
    if pd.isna(val):
        return val
    val = str(val).strip().capitalize()
    return val
