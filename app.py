import os
import math
import pandas as pd
from flask import Flask, render_template, request, url_for, redirect, flash

app = Flask(__name__)
app.secret_key = "dev-secret"  # needed for flash messages

# -------- Load & prepare data --------
CSV_PATH = "cleaned car.csv"
car = pd.read_csv(CSV_PATH)

# Normalize column names
car.columns = [c.strip().lower().replace(" ", "_") for c in car.columns]

# Identify required columns
def find_col(candidates):
    for c in candidates:
        if c in car.columns:
            return c
    return None

COMPANY_COL = find_col(["company", "brand", "make"])
MODEL_COL   = find_col(["name", "model", "car_model"])
YEAR_COL    = find_col(["year", "manufacture_year", "model_year"])
FUEL_COL    = find_col(["fuel_type", "fuel"])
KMS_COL     = find_col(["kms_driven", "kilometers_driven", "km_driven", "mileage_km"])
PRICE_COL   = find_col(["price", "selling_price", "sellingprice", "ex_showroom_price"])

required = [COMPANY_COL, MODEL_COL, YEAR_COL, FUEL_COL, PRICE_COL]
missing = [c for c in required if c is None]
if missing:
    raise RuntimeError(
        f"The CSV is missing required columns. Needed something like: "
        f"company/name/year/fuel_type/price. Couldn't find: {missing}"
    )

# Clean up types
car[YEAR_COL] = pd.to_numeric(car[YEAR_COL], errors="coerce")
car[PRICE_COL] = pd.to_numeric(car[PRICE_COL], errors="coerce")
if KMS_COL:
    car[KMS_COL] = pd.to_numeric(car[KMS_COL], errors="coerce")

# Build lists for UI
models_by_company = (
    car.dropna(subset=[COMPANY_COL, MODEL_COL])
       .groupby(COMPANY_COL)[MODEL_COL]
       .apply(lambda s: sorted(s.dropna().unique().tolist()))
       .to_dict()
)
companies = sorted(models_by_company.keys())

# Extend years up to 2025 manually
years_in_data = [int(y) for y in car[YEAR_COL].dropna().unique()]
years = sorted(set(years_in_data + list(range(min(years_in_data or [2000]), 2026))), reverse=True)

fuel_type = sorted([str(f) for f in car[FUEL_COL].dropna().unique()])

# -------- Helpers --------
def median_price(df):
    series = df[PRICE_COL].dropna()
    return float(series.median()) if not series.empty else math.nan

def estimate_price(company, model, year, fuel, kms_input):
    df = car.copy()

    filt = pd.Series(True, index=df.index)
    if company:
        filt &= (df[COMPANY_COL] == company)
    if model:
        filt &= (df[MODEL_COL] == model)

    filt_year = (df[YEAR_COL] == int(year)) if year else pd.Series([False]*len(df))
    filt_fuel = (df[FUEL_COL] == fuel) if fuel else pd.Series([False]*len(df))

    # Hierarchical median logic
    p = median_price(df[filt & filt_year & filt_fuel])
    if math.isnan(p):
        p = median_price(df[filt & filt_year])
    if math.isnan(p):
        p = median_price(df[filt])
    if math.isnan(p):
        p = median_price(df[df[COMPANY_COL] == company])
    if math.isnan(p):
        p = median_price(df)

    base = p

    # Kilometer adjustment
    try:
        kms = float(kms_input) if kms_input else None
    except Exception:
        kms = None

    if kms is not None:
        reduction = min((kms / 10000.0) * 0.03, 0.40)
        base = base * (1.0 - reduction)

    return max(base, 0.0)

def format_inr(x):
    if x >= 1e7:
        return f"₹{x/1e7:.2f} Cr"
    elif x >= 1e5:
        return f"₹{x/1e5:.2f} Lakh"
    else:
        return f"₹{x:,.0f}"

# -------- Routes --------
@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        companies=companies,
        years=years,
        fuel_type=fuel_type,
        models_by_company=models_by_company,
        selected=None,
        prediction=None,
        prediction_str=None,
    )

@app.route("/predict", methods=["POST"])
def predict():
    company = request.form.get("company", "").strip()
    car_model = request.form.get("car_model", "").strip()
    year = request.form.get("year", "").strip()
    fuel = request.form.get("fuel_type", "").strip()
    kms = request.form.get("kilo_driven", "").strip()

    if not company or not car_model or not year or not fuel:
        flash("Please fill all the fields.", "warning")
        return redirect(url_for("index"))

    try:
        est = estimate_price(company, car_model, year, fuel, kms)
        pred_display = format_inr(est)
        flash(f"Estimated price: {pred_display}", "success")
    except Exception as e:
        est = None
        pred_display = None
        flash(f"Could not estimate price: {e}", "danger")

    selected = {
        "company": company,
        "car_model": car_model,
        "year": year,
        "fuel_type": fuel,
        "kilo_driven": kms,
    }

    return render_template(
        "index.html",
        companies=companies,
        years=years,
        fuel_type=fuel_type,
        models_by_company=models_by_company,
        selected=selected,
        prediction=est if pred_display else None,
        prediction_str=pred_display,
    )

if __name__ == "__main__":
    app.run(debug=True)
