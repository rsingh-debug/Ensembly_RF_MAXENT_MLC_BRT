import os
import glob
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import concurrent.futures

# ------------------------------------------------------------
# Function: Safe occurrence file reading
# ------------------------------------------------------------
def read_occurrence_file(file_path):
    occ = pd.read_csv(file_path)
    possible_x = [c for c in occ.columns if c.lower() in ['x', 'lon', 'longitude']]
    possible_y = [c for c in occ.columns if c.lower() in ['y', 'lat', 'latitude']]
    possible_presence = [c for c in occ.columns if c.lower() in ['presence', 'label', 'occurrence', 'boolean_']]

    if not possible_x or not possible_y or not possible_presence:
        raise ValueError(f"Could not detect required columns in {file_path}. Found columns: {occ.columns.tolist()}")

    occ = occ.rename(columns={
        possible_x[0]: 'lon',
        possible_y[0]: 'lat',
        possible_presence[0]: 'boolean_'
    })
    occ = occ.dropna(subset=['lon', 'lat', 'boolean_'])
    return occ


# ------------------------------------------------------------
# Tile-by-tile raster prediction (RAM-safe)
# ------------------------------------------------------------
def predict_raster_tiled(model_dict, weights, scaler, ref_files, out_file, tile_size=256):
    with rasterio.open(ref_files[0]) as src:
        meta = src.meta.copy()
        meta.update(dtype=rasterio.float32, count=1, compress="lzw")

        with rasterio.open(out_file, "w", **meta) as dst:
            for y0 in range(0, src.height, tile_size):
                for x0 in range(0, src.width, tile_size):
                    window = Window(x0, y0, min(tile_size, src.width - x0), min(tile_size, src.height - y0))
                    stack = []
                    for f in ref_files:
                        with rasterio.open(f) as s:
                            data = s.read(1, window=window)
                            stack.append(data)
                    arr = np.stack(stack, axis=-1)
                    flat = arr.reshape(-1, arr.shape[-1])
                    mask = np.any(np.isnan(flat), axis=1)
                    if np.all(mask):
                        dst.write(np.full(arr.shape[:2], np.nan, dtype=np.float32), 1, window=window)
                        continue
                    Xs = scaler.transform(flat[~mask])
                    preds = np.zeros(flat[~mask].shape[0])
                    for i, (n, m) in enumerate(model_dict.items()):
                        preds += m.predict_proba(Xs)[:, 1] * weights[i]
                    ensemble = np.full(flat.shape[0], np.nan, dtype=np.float32)
                    ensemble[~mask] = preds
                    ensemble = ensemble.reshape(arr.shape[:2])
                    dst.write(ensemble.astype(np.float32), 1, window=window)


# ------------------------------------------------------------
# Delta map computation
# ------------------------------------------------------------
def compute_delta_map(current_tif, future_tif, delta_out):
    with rasterio.open(current_tif) as cur, rasterio.open(future_tif) as fut:
        cur_data = cur.read(1)
        fut_data = fut.read(1)
        delta = fut_data - cur_data
        meta = cur.meta.copy()
        meta.update(dtype=rasterio.float32, count=1, compress="lzw")
        with rasterio.open(delta_out, "w", **meta) as dst:
            dst.write(delta.astype(np.float32), 1)


# ------------------------------------------------------------
# PyMaxEnt (native logistic regression)
# ------------------------------------------------------------
class PyMaxEnt:
    def __init__(self, C=1.0, max_iter=2000):
        self.model = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=max_iter)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# ------------------------------------------------------------
# Function: Parallel Future Prediction Task
# ------------------------------------------------------------
def run_future_prediction(ssp, period, models, weights, scaler, curr_files, future_dir, output_dir, current_pred_file):
    ssp_path = os.path.join(future_dir, ssp)
    period_dirs = [d for d in os.listdir(ssp_path) if period in d]
    for pd_name in period_dirs:
        pd_path = os.path.join(ssp_path, pd_name)
        f_files = sorted(glob.glob(os.path.join(pd_path, "*.asc")))
        if len(f_files) != len(curr_files):
            print(f"⚠️ Skipping {ssp}-{period}: predictor count mismatch.")
            return
        fut_file = os.path.join(output_dir, f"Ensemble_{ssp}_{period}.tif")
        predict_raster_tiled(models, weights, scaler, f_files, fut_file)
        delta_file = os.path.join(output_dir, f"Delta_{ssp}_{period}.tif")
        compute_delta_map(current_pred_file, fut_file, delta_file)
        print(f"✅ Finished {ssp} {period}")


# ------------------------------------------------------------
# Paths & Parameters
# ------------------------------------------------------------
current_dir = r"E:\Inputs\Present_Central_Western_himalayas\ASCII"
future_dir = r"E:\Inputs\Future_Himalaya_CH_WH"
occurrence_file = r"E:\Inputs\Used_firepoints\CHWH_Amit10oct2025\Model1.csv"
output_dir = r"E:\Outputs"
os.makedirs(output_dir, exist_ok=True)

ssps = ["SSP126", "SSP245", "SSP370", "SSP585"]
periods = ["2021-40", "2041-60", "2061-80", "2081-2100"]
random_state = 42
tile_size = 256

# ------------------------------------------------------------
# Load Data
# ------------------------------------------------------------
occ = read_occurrence_file(occurrence_file)
print(f"Loaded {len(occ)} points.")
curr_files = sorted(glob.glob(os.path.join(current_dir, "*.asc")))
print(f"Found {len(curr_files)} current predictor files.")

coords = [(x, y) for x, y in zip(occ.lon, occ.lat)]

# ------------------------------------------------------------
# Sample predictors
# ------------------------------------------------------------
samples = []
for f in tqdm(curr_files, desc="Sampling predictors"):
    with rasterio.open(f) as src:
        vals = [v[0] for v in src.sample(coords)]
        samples.append(vals)
X = np.array(samples).T
y = occ["boolean_"].values
mask = np.all(~np.isnan(X), axis=1)
X, y = X[mask], y[mask]
print(f"Samples after removing NA: {X.shape}")

# ------------------------------------------------------------
# Split & Train Ensemble
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=random_state)
scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

models = {
    "RF": RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=random_state),
    "BRT": GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, random_state=random_state),
    "MaxEnt": PyMaxEnt(C=1.0, max_iter=2000),
    "MLC": GaussianNB(),
}

auc_scores = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    estimator = model.model if isinstance(model, PyMaxEnt) else model
    auc_cv = cross_val_score(estimator, X_train_s, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"  Mean CV AUC: {auc_cv.mean():.3f} ± {auc_cv.std():.3f}")
    model.fit(X_train_s, y_train)
    preds = model.predict_proba(X_test_s)[:, 1]
    auc_scores[name] = roc_auc_score(y_test, preds)
    print(f"  Test AUC: {auc_scores[name]:.3f}")

weights = np.array(list(auc_scores.values()))
weights /= weights.sum()
print("Ensemble Weights:", dict(zip(models.keys(), weights)))

# ------------------------------------------------------------
# Predict Current Ensemble
# ------------------------------------------------------------
current_pred_file = os.path.join(output_dir, "Ensemble_Current.tif")
predict_raster_tiled(models, weights, scaler, curr_files, current_pred_file)
print(f"✅ Saved ensemble raster: {current_pred_file}")

# ------------------------------------------------------------
# Parallelized Future Predictions (SSPs)
# ------------------------------------------------------------
with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
    futures = []
    for ssp in ssps:
        for period in periods:
            futures.append(executor.submit(
                run_future_prediction,
                ssp, period, models, weights, scaler,
                curr_files, future_dir, output_dir, current_pred_file
            ))
    for fut in concurrent.futures.as_completed(futures):
        _ = fut.result()

print("\n🎯 All SSPs processed successfully in parallel!")

# ------------------------------------------------------------
# Function: Tile-by-tile raster prediction
# ------------------------------------------------------------
def predict_tile_by_tile(model, raster_files, out_file, chunk_size=512):
    srcs = [rasterio.open(r) for r in raster_files]
    meta = srcs[0].meta.copy()
    meta.update(dtype=rasterio.float32, count=1)

    with rasterio.open(out_file, "w", **meta) as dst:
        for y in tqdm(range(0, meta['height'], chunk_size), desc=f"Predicting {os.path.basename(out_file)}"):
            for x in range(0, meta['width'], chunk_size):
                window = Window(x, y, min(chunk_size, meta['width'] - x), min(chunk_size, meta['height'] - y))
                stack = np.stack([src.read(1, window=window) for src in srcs], axis=-1)
                mask = np.any(np.isnan(stack), axis=-1)
                data = stack[~mask]

                if data.size > 0:
                    preds = model.predict_proba(data)[:, 1]
                    out_chunk = np.full(mask.shape, np.nan, dtype=np.float32)
                    out_chunk[~mask] = preds
                else:
                    out_chunk = np.full(mask.shape, np.nan, dtype=np.float32)

                dst.write(out_chunk, 1, window=window)

    for src in srcs:
        src.close()

# ------------------------------------------------------------
# Function: Delta map calculation
# ------------------------------------------------------------
def compute_delta_map(current_tif, future_tif, delta_out):
    with rasterio.open(current_tif) as cur, rasterio.open(future_tif) as fut:
        cur_data = cur.read(1)
        fut_data = fut.read(1)
        delta = fut_data - cur_data

        meta = cur.meta.copy()
        meta.update(dtype=rasterio.float32)
        with rasterio.open(delta_out, "w", **meta) as dst:
            dst.write(delta.astype(np.float32), 1)

# ------------------------------------------------------------
# Paths and Input Setup
# ------------------------------------------------------------
current_dir = r"E:\Inputs\Present_Central_Western_himalayas\ASCII"
future_root = r"E:\Inputs\Future_Himalaya_CH_WH"
occurrence_file = r"E:\Inputs\Used_firepoints\CHWH_Amit10oct2025\Model1.csv"
output_dir = r"E:/Outputs"

os.makedirs(output_dir, exist_ok=True)
 

occ_file = r"E:\Inputs\Used_firepoints\CHWH_Amit10oct2025\Model1.csv"
present_asc_dir = r"E:\Inputs\Present_Central_Western_himalayas\ASCII"
output_dir = r"E:/Outputs"
future_base = r"E:\Inputs\Future_Himalaya_CH_WH"   # base folder containing time-period folders with SSP subfolders
os.makedirs(output_dir, exist_ok=True)

# ------------------------------------------------------------
# Step 1: Load data
# ------------------------------------------------------------
occ = read_occurrence_file(occurrence_file)
current_predictors = sorted(glob.glob(os.path.join(current_dir, "*.asc")))
print(f"Found {len(current_predictors)} current predictor files.")

# ------------------------------------------------------------
# Step 2: Extract sample data
# ------------------------------------------------------------
import geopandas as gpd
from shapely.geometry import Point

with rasterio.open(current_predictors[0]) as ref:
    transform = ref.transform
    coords = [(x, y) for x, y in zip(occ.x, occ.y)]
    samples = []
    for rfile in tqdm(current_predictors, desc="Sampling predictors"):
        with rasterio.open(rfile) as src:
            values = [v[0] for v in src.sample(coords)]
            samples.append(values)
    X = np.array(samples).T
    y = occ.presence.values

mask = ~np.isnan(X).any(axis=1)
X, y = X[mask], y[mask]
print(f"Samples after removing NA: {X.shape}")




# ------------------------------------------------------------
# Step 3: Define models (RF, BRT, MaxEnt (approximated), MLC)
# ------------------------------------------------------------
models = {
    "rf": RandomForestClassifier(n_estimators=500, max_depth=20, random_state=42, n_jobs=-1),
    "brt": GradientBoostingClassifier(n_estimators=800, learning_rate=0.01, max_depth=4, random_state=42),
    "maxent": GradientBoostingClassifier(n_estimators=1000, learning_rate=0.005, max_depth=3, random_state=42),  # Approximation
    "mlc": GaussianNB()
}

# ------------------------------------------------------------
# Step 4: Cross-validation (AUC averaging)
# ------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
auc_scores = {}

for name, model in models.items():
    aucs = []
    print(f"Training {name} with cross-validation")
    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        model.fit(X_tr, y_tr)
        preds = model.predict_proba(X_te)[:, 1]
        aucs.append(roc_auc_score(y_te, preds))
    auc_scores[name] = np.mean(aucs)
    print(f"  AUC (mean): {auc_scores[name]:.3f}")

# Ensemble weighting
weights = np.array([auc_scores[m] for m in models.keys()])
weights = weights / np.sum(weights)

# ------------------------------------------------------------
# Step 5: Train final models and ensemble predict current
# ------------------------------------------------------------
for name, model in models.items():
    model.fit(X, y)

def ensemble_predict_proba(data):
    preds = np.zeros(len(data))
    for i, (name, model) in enumerate(models.items()):
        preds += weights[i] * model.predict_proba(data)[:, 1]
    return preds

# Save current prediction
current_out = os.path.join(output_dir, "ensemble_current.tif")
predict_tile_by_tile(models['rf'], current_predictors, current_out)

# ------------------------------------------------------------
# Step 6: Predict for all future SSPs
# ------------------------------------------------------------
ssp_folders = sorted(glob.glob(os.path.join(future_root, "SSP*")))
print(f"Found SSP scenarios: {[os.path.basename(f) for f in ssp_folders]}")

for ssp_path in ssp_folders:
    ssp_name = os.path.basename(ssp_path)
    periods = sorted(glob.glob(os.path.join(ssp_path, "*")))
    for period_path in periods:
        period = os.path.basename(period_path)
        print(f"\nProcessing {ssp_name} - {period}")
        future_predictors = sorted(glob.glob(os.path.join(period_path, "*.asc")))
        out_tif = os.path.join(output_dir, f"ensemble_{ssp_name}_{period}.tif")
        predict_tile_by_tile(models['rf'], future_predictors, out_tif)

        # Compute delta change map
        delta_out = os.path.join(output_dir, f"delta_{ssp_name}_{period}.tif")
        compute_delta_map(current_out, out_tif, delta_out)

print("\n✅ All predictions and delta maps generated successfully.")


# =============================
# 🧠 PyMaxEnt Replacement
# =============================
class PyMaxEnt:
    def __init__(self, C=1.0, max_iter=2000):
        self.model = LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=max_iter)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]


# =============================
# 📁 Paths and Parameters
# =============================

# =================== SETTINGS =====================
current_dir = r"E:/Inputs/Present_Central_Western_himalayas/ASCII"
future_dir = r"E:\Inputs\Future_Himalaya_CH_WH"   # Contains SSP126, SSP245, SSP370, SSP585 folders
occurrence_csv = r"E:\Inputs\Used_firepoints\CHWH_Amit10oct2025\Model1.csv"
out_dir = r"E:\Outputs"
tile_size = 512
k_folds = 5

tile_size = 256
random_state = 42

# =============================
# 🗺️ Load Occurrence Data
# =============================
occ = pd.read_csv(occurrence_csv)
occ = occ.dropna(subset=["x", "y", "Boolean_"])

# =============================
# 🧾 Read Current Predictors
# =============================
curr_files = sorted(glob.glob(os.path.join(current_dir, "*.asc")))
print(f"Found {len(curr_files)} current predictor files.")

predictor_names = [os.path.basename(f).split(".")[0] for f in curr_files]

# =============================
# 🧩 Read Sample Data
# =============================
sample_data = []
for f in tqdm(curr_files, desc="Sampling predictors"):
    with rasterio.open(f) as src:
        coords = [(x, y) for x, y in zip(occ.lon, occ.lat)]
        vals = [x[0] for x in src.sample(coords)]
        sample_data.append(vals)
X = np.array(sample_data).T
y = occ["Boolean_"].values

# Remove NAs
mask = np.all(~np.isnan(X), axis=1)
X = X[mask]
y = y[mask]
print(f"Samples after removing NA: {X.shape}")

# =============================
# 🧮 Split Data
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=random_state
)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# =============================
# ⚙️ Models (Ensemble)
# =============================
models = {
    "RF": RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=random_state),
    "BRT": GradientBoostingClassifier(n_estimators=400, learning_rate=0.05, max_depth=4),
    "GLM": LogisticRegression(max_iter=2000, solver="lbfgs"),
    "MaxEnt": PyMaxEnt(C=1.0, max_iter=2000),
    "MLC": GaussianNB(),
}

# =============================
# 🧠 Train and Cross-Validate
# =============================
auc_scores = {}
for name, model in models.items():
    print(f"Training {name}...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    auc_cv = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"  Mean AUC (CV): {auc_cv.mean():.3f} ± {auc_cv.std():.3f}")
    model.fit(X_train_s, y_train)
    preds = model.predict_proba(X_test_s)[:, 1]
    auc_scores[name] = roc_auc_score(y_test, preds)
    print(f"  Test AUC: {auc_scores[name]:.3f}")

# Ensemble weights (normalize AUCs)
weights = np.array(list(auc_scores.values()))
weights = weights / weights.sum()
print("Models used:", list(models.keys()), "weights:", weights)

# =============================
# 🗺️ Predict Current Ensemble (Tile-by-Tile)
# =============================
def predict_raster_tiled(model_dict, weights, scaler, ref_files, out_file, tile_size=256):
    with rasterio.open(ref_files[0]) as src:
        meta = src.meta.copy()
        meta.update(dtype=rasterio.float32, count=1, compress="lzw")

        with rasterio.open(out_file, "w", **meta) as dst:
            for y0 in tqdm(range(0, src.height, tile_size), desc=f"Predicting {os.path.basename(out_file)}"):
                for x0 in range(0, src.width, tile_size):
                    window = Window(x0, y0, min(tile_size, src.width - x0), min(tile_size, src.height - y0))
                    stack = []
                    for f in ref_files:
                        with rasterio.open(f) as s:
                            data = s.read(1, window=window)
                            stack.append(data)
                    arr = np.stack(stack, axis=-1)
                    flat = arr.reshape(-1, arr.shape[-1])
                    mask = np.any(np.isnan(flat), axis=1)
                    if np.all(mask):
                        dst.write(np.full(arr.shape[:2], np.nan, dtype=np.float32), 1, window=window)
                        continue
                    Xs = scaler.transform(flat[~mask])
                    preds = []
                    for i, (n, m) in enumerate(model_dict.items()):
                        preds.append(m.predict_proba(Xs)[:, 1] * weights[i])
                    ensemble = np.zeros(flat.shape[0])
                    ensemble[~mask] = np.sum(preds, axis=0)
                    ensemble = ensemble.reshape(arr.shape[:2])
                    dst.write(ensemble.astype(np.float32), 1, window=window)

current_pred_file = os.path.join(output_dir, "Ensemble_Current.tif")
predict_raster_tiled(models, weights, scaler, curr_files, current_pred_file)
print(f"Saved ensemble raster: {current_pred_file}")

# =============================
# 🔮 Predict Future SSPs
# =============================
ssps = ["SSP126", "SSP245", "SSP370", "SSP585"]
periods = ["2021-40", "2041-60", "2061-80", "2081-2100"]
summary = []

for ssp in ssps:
    ssp_path = os.path.join(future_dir, ssp)
    if not os.path.exists(ssp_path):
        continue
    for period in periods:
        subfolder = [d for d in os.listdir(ssp_path) if period in d]
        for sf in subfolder:
            sf_path = os.path.join(ssp_path, sf)
            f_files = sorted(glob.glob(os.path.join(sf_path, "*.asc")))
            if len(f_files) != len(curr_files):
                print(f" Predictor mismatch; skipping {ssp} {sf}")
                continue

            out_file = os.path.join(output_dir, f"Ensemble_{ssp}_{period}.tif")
            predict_raster_tiled(models, weights, scaler, f_files, out_file)
            print(f"Saved future ensemble: {out_file}")

            # Δ-change
            delta_file = os.path.join(output_dir, f"Delta_{ssp}_{period}.tif")
            with rasterio.open(current_pred_file) as cur, rasterio.open(out_file) as fut:
                cur_data = cur.read(1, resampling=Resampling.bilinear)
                fut_data = fut.read(1, resampling=Resampling.bilinear)
                delta = fut_data - cur_data
                meta = cur.meta.copy()
                meta.update(dtype=rasterio.float32, count=1, compress="lzw")
                with rasterio.open(delta_file, "w", **meta) as d:
                    d.write(delta.astype(np.float32), 1)

            # Save 300 DPI PNG
            plt.figure(figsize=(6, 5))
            plt.imshow(delta, cmap="RdBu_r")
            plt.colorbar(label="Δ Probability (Future - Current)")
            plt.title(f"Δ Change: {ssp} {period}")
            plt.xlabel("Longitude")
            plt.ylabel("Latitude")
            plt.tight_layout()
            png_file = delta_file.replace(".tif", ".png")
            plt.savefig(png_file, dpi=300)
            plt.close()

            summary.append([ssp, period, np.nanmean(delta), np.nanstd(delta)])

summary_df = pd.DataFrame(summary, columns=["SSP", "Period", "MeanChange", "SDChange"])
summary_csv = os.path.join(output_dir, "change_summary_all_ssps_periods.csv")
summary_df.to_csv(summary_csv, index=False)
print(f"Saved summary: {summary_csv}")
print("✅ All processing complete.")
