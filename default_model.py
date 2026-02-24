import pandas as pd
import numpy as np
import pickle
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

df = pd.read_csv("./train.csv")

y = df["target"].astype(int)
X = df.drop(columns=["target", "id"])

# ---- missing imputation ----
X[["utl", "open_trd", "inc_mon"]] = X[["utl", "open_trd", "inc_mon"]].fillna(0)
X[["book_mon", "age", "pd_day"]] = X[["book_mon", "age", "pd_day"]].fillna(999)

# ---- type conversion ----
X = X.astype(float)

# ---- business rule ----
X.loc[X["book_mon"] > 20, "utl"] = X.loc[X["book_mon"] > 20, "utl"] * 1.5
X.loc[X["book_mon"] <= 20, "utl"] = X.loc[X["book_mon"] <= 20, "utl"] * 2

# ---- normalization ----
mu = X.mean()
sd = X.std().replace(0, 1)
X = (X - mu) / sd

# ---- split ----
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2)

# ---- model ----
model = XGBClassifier(
    max_depth=4,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    n_estimators=250,
    objective="binary:logistic",
    eval_metric="auc",
)

model.fit(X_train, y_train)

# ---- evaluation ----
print("train_auc:", roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]))
print("valid_auc:", roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1]))

# ---- save only model ----
with open("./xgb_model.pkl", "wb") as f:
    pickle.dump(model, f)

df["score"] = (700 - 400 * model.predict_proba(X)[:, 1]).round().astype(int)
df.to_csv("./train_scored.csv", index=False)

print("saved model and scored file")