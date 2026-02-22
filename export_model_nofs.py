# export_model_nofs.py
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier

DATA_PATH = r"D:\code\website\webde\cardio_train.csv"
TUNE_SEED = 42
N_ITER = 18
OUT_PATH = "model_bundle.joblib"

print("Loading cardio_train.csv ...")
df = pd.read_csv(DATA_PATH, sep=";")
print("Raw shape:", df.shape)

# 清洗（和你 lrfnofs1.py 一致）
mask = (
    df["height"].between(120, 220) &
    df["weight"].between(30, 200) &
    df["ap_hi"].between(70, 260) &
    df["ap_lo"].between(40, 200) &
    (df["ap_hi"] > df["ap_lo"]) &
    df["age"].between(365 * 18, 365 * 80)
)
df = df.loc[mask].copy()
print("After cleaning:", df.shape)

# 特征工程（和你 lrfnofs1.py 一致）
df["age_years"] = df["age"] / 365.25
df["bmi"] = df["weight"] / ((df["height"] / 100.0) ** 2)
df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
df["map"] = df["ap_lo"] + (df["pulse_pressure"] / 3.0)

df["bmi"] = df["bmi"].clip(10, 60)
df["pulse_pressure"] = df["pulse_pressure"].clip(10, 150)
df["map"] = df["map"].clip(40, 200)

df = df.drop(columns=["id", "age"], errors="ignore")

y = df["cardio"].astype(int)
X = df.drop(columns=["cardio"])

# One-hot（和你 lrfnofs1.py 一致）
for c in ["gender", "cholesterol", "gluc"]:
    if c in X.columns:
        X[c] = X[c].astype("category")

X = pd.get_dummies(
    X,
    columns=[c for c in ["gender", "cholesterol", "gluc"] if c in X.columns],
    drop_first=True
)

for c in X.columns:
    if X[c].dtype == "bool":
        X[c] = X[c].astype(int)

columns_after_dummies = X.columns.tolist()
print("X shape after dummies:", X.shape)

# (A) Tune once on TUNE_SEED（和你 lrfnofs1.py 一致）
print(f"\n[TUNING] RandomizedSearchCV once on seed={TUNE_SEED} ...")

X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
    X, y, test_size=0.2, random_state=TUNE_SEED, stratify=y
)

rf_base = RandomForestClassifier(
    random_state=TUNE_SEED,
    n_jobs=-1,
    oob_score=False
)

param_dist = {
    "n_estimators": [300, 500, 700],
    "max_depth": [None, 8, 12, 16],
    "min_samples_split": [2, 10, 30],
    "min_samples_leaf": [1, 5, 20],
    "max_features": ["sqrt", 0.5],
    "bootstrap": [True],
    "class_weight": [None, "balanced"],
}

cv_tune = StratifiedKFold(n_splits=3, shuffle=True, random_state=TUNE_SEED)

search = RandomizedSearchCV(
    estimator=rf_base,
    param_distributions=param_dist,
    n_iter=N_ITER,
    scoring="accuracy",
    cv=cv_tune,
    n_jobs=-1,
    verbose=1,
    random_state=TUNE_SEED
)

search.fit(X_train_t, y_train_t)
best_params = search.best_params_
print("\n[TUNING] Best params:", best_params)
print("[TUNING] Best CV accuracy:", search.best_score_)

# (B) 用 best_params 训练最终模型（这里选择：用 TUNE_SEED 的切分下 train_full 训练）
rf_final = RandomForestClassifier(
    **best_params,
    random_state=TUNE_SEED,
    n_jobs=-1,
    oob_score=False
)
rf_final.fit(X_train_t, y_train_t)
test_acc = rf_final.score(X_test_t, y_test_t)
print("[EXPORT] Final model TEST accuracy (seed=42 split):", test_acc)

bundle = {
    "model": rf_final,
    "columns_after_dummies": columns_after_dummies,
    "best_params": best_params,
    "meta": {
        "cleaning": "height/weight/ap_hi/ap_lo/age ranges + ap_hi>ap_lo",
        "features": "age_years,bmi,pulse_pressure,map + clipping",
        "onehot": "gender/cholesterol/gluc drop_first",
    }
}
joblib.dump(bundle, OUT_PATH)
print("Saved:", OUT_PATH)
