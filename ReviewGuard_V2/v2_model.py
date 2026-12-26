"""ReviewGuard v2, Step 2: purchase-history model.
Run AFTER build_database.py:   python v2_model.py
Needs: pip install pandas scikit-learn

What it does
1. Reads reviewguard_v2.db and builds features for every review.
2. Compares 4 models, adding one group of features each time.
3. Shows which features matter most (feature importance).
4. Shows precision/recall at different thresholds.
5. Saves a score, a level (Low/Medium/High) and reasons for every review.
"""
import sqlite3

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline

from sentiment import sentiment_score  # noqa: E402

DB_FILE = "reviewguard_v2.db"

# ------------------------------------------------------------------ 1. Load and build features
con = sqlite3.connect(DB_FILE)
df = pd.read_sql_query("""
    SELECT r.review_id, r.customer_id, r.product_id, r.rating, r.review_text, r.review_date,
           r.simulated_label AS label, c.join_date, c.address_id, c.device_id,
           rc.has_order, rc.days_after_delivery
    FROM reviews r
    JOIN customers c     ON c.customer_id = r.customer_id
    JOIN review_checks rc ON rc.review_id = r.review_id
""", con, parse_dates=["review_date", "join_date"])
orders = pd.read_sql_query("SELECT customer_id, order_date FROM orders", con, parse_dates=["order_date"])
cust = pd.read_sql_query("SELECT customer_id, address_id, device_id FROM customers", con)

# Behaviour features
g = df.groupby("customer_id")
df["rev_count"] = g["review_id"].transform("count")
df["rev_5star_ratio"] = g["rating"].transform(lambda s: (s == 5).mean())
df["rev_same_day"] = df.groupby(["customer_id", "review_date"])["review_id"].transform("count")
df["week"] = df["review_date"].dt.strftime("%G-%V")
df["prod_week_reviews"] = df.groupby(["product_id", "week"])["review_id"].transform("count")
df["account_age"] = (df["review_date"] - df["join_date"]).dt.days

# Purchase-history features (the main idea)
df["no_order"] = 1 - df["has_order"]
df["before_delivery"] = ((df["has_order"] == 1) & (df["days_after_delivery"] < 0)).astype(int)
df["days_after_filled"] = df["days_after_delivery"].fillna(999)
df["cust_no_order_ratio"] = df.groupby("customer_id")["no_order"].transform("mean")
df["order_count"] = df["customer_id"].map(orders.groupby("customer_id").size()).fillna(0)
df["review_order_ratio"] = df["rev_count"] / (df["order_count"] + 1)
orders_day = (orders.groupby(["customer_id", "order_date"]).size()
              .reset_index(name="orders_that_day").rename(columns={"order_date": "review_date"}))
df = df.merge(orders_day, on=["customer_id", "review_date"], how="left")
df["orders_that_day"] = df["orders_that_day"].fillna(0)
df["reviews_minus_orders_day"] = df["rev_same_day"] - df["orders_that_day"]

# Linked-account features (same address / same device)
cust["shared_address"] = cust.groupby("address_id")["customer_id"].transform("count")
cust["shared_device"] = cust.groupby("device_id")["customer_id"].transform("count")
df = df.merge(cust[["customer_id", "shared_address", "shared_device"]], on="customer_id", how="left")

# Sentiment features: does the text agree with the stars?
df["sentiment"] = df["review_text"].apply(sentiment_score)
df["sentiment_gap"] = ((df["rating"] - 3) / 2 - df["sentiment"]).abs()
df["mismatch_hi"] = ((df["rating"] >= 4) & (df["sentiment"] < 0)).astype(int)    # high stars, negative text
df["mismatch_lo"] = ((df["rating"] <= 2) & (df["sentiment"] > 0)).astype(int)    # low stars, positive text

BEHAVIOUR = ["rating", "rev_count", "rev_5star_ratio", "rev_same_day", "prod_week_reviews", "account_age"]
PURCHASE = ["no_order", "before_delivery", "days_after_filled", "cust_no_order_ratio",
            "order_count", "review_order_ratio", "reviews_minus_orders_day"]
LINKED = ["shared_address", "shared_device"]
SENTIMENT = ["sentiment", "sentiment_gap", "mismatch_hi", "mismatch_lo"]
print(f"Loaded {len(df)} reviews, {df['label'].sum()} planted as paid reviews\n")


# ------------------------------------------------------------------ 2. Helpers
def text_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))


def forest():
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                  class_weight="balanced", random_state=42)


def metrics(y, prob, t=0.5):
    pred = (prob >= t).astype(int)
    return (precision_score(y, pred, zero_division=0), recall_score(y, pred), f1_score(y, pred))


# ------------------------------------------------------------------ 3. Compare models on a 20% test set
train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
train, test = train.copy(), test.copy()
tm = text_model().fit(train["review_text"], train["label"])
train["text_score"] = cross_val_predict(text_model(), train["review_text"], train["label"],
                                        cv=5, method="predict_proba")[:, 1]
test["text_score"] = tm.predict_proba(test["review_text"])[:, 1]

steps = [("Text only", []),
         ("+ Behaviour", BEHAVIOUR),
         ("+ Purchase history", BEHAVIOUR + PURCHASE),
         ("+ Linked accounts", BEHAVIOUR + PURCHASE + LINKED),
         ("+ Sentiment (full)", BEHAVIOUR + PURCHASE + LINKED + SENTIMENT)]
rows, full_model, full_cols = [], None, None
for name, cols in steps:
    if not cols:
        prob = test["text_score"].values
    else:
        cols = cols + ["text_score"]
        m = forest().fit(train[cols], train["label"])
        prob = m.predict_proba(test[cols])[:, 1]
        full_model, full_cols, full_prob = m, cols, prob
    rows.append((name, *metrics(test["label"], prob)))
table = pd.DataFrame(rows, columns=["Model", "Precision", "Recall", "F1"]).set_index("Model").round(2)

# A 20% test set holds only ~25 paid reviews, so scores jump around. A 5-fold check uses every
# review once as test data, which is more stable. (Text scores are made inside each fold.)
folds = []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(df, df["label"]):
    f_train, f_test = df.iloc[tr].copy(), df.iloc[te].copy()
    f_tm = text_model().fit(f_train["review_text"], f_train["label"])
    f_train["text_score"] = cross_val_predict(text_model(), f_train["review_text"], f_train["label"],
                                              cv=5, method="predict_proba")[:, 1]
    f_test["text_score"] = f_tm.predict_proba(f_test["review_text"])[:, 1]
    folds.append((f_train, f_test))
cv_f1 = []
for name, cols in steps:
    y_all, p_all = [], []
    for f_train, f_test in folds:
        if not cols:
            prob = f_test["text_score"].values
        else:
            c = cols + ["text_score"]
            prob = forest().fit(f_train[c], f_train["label"]).predict_proba(f_test[c])[:, 1]
        y_all.extend(f_test["label"]); p_all.extend(prob)
    cv_f1.append(round(metrics(pd.Series(y_all), pd.Series(p_all).values)[2], 2))
table["F1_5fold"] = cv_f1
print("=== Model comparison (20% test set, and F1 from 5-fold check) ===")
print(table, "\n")
table.to_csv("model_comparison_v2.csv")

# ------------------------------------------------------------------ 4. Feature importance
imp = (pd.Series(full_model.feature_importances_, index=full_cols)
       .sort_values(ascending=False).round(3))
print("=== Top 8 features (feature importance) ===")
print(imp.head(8).to_string(), "\n")
imp.rename("importance").to_csv("feature_importance.csv")

# ------------------------------------------------------------------ 5. Threshold table
print("=== Threshold table (full model) ===")
print(f"{'Threshold':>9}{'Precision':>11}{'Recall':>9}{'F1':>7}")
thr_rows = []
for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    p, r, f = metrics(test["label"], full_prob, t)
    thr_rows.append((t, round(p, 2), round(r, 2), round(f, 2)))
    print(f"{t:>9}{p:>11.2f}{r:>9.2f}{f:>7.2f}")
pd.DataFrame(thr_rows, columns=["threshold", "precision", "recall", "f1"]).to_csv("threshold_table.csv", index=False)

# ------------------------------------------------------------------ 5b. Confusion matrix
print("\n=== Confusion matrix (full model, test set) ===")
cm_rows = []
for t in (0.5, 0.7):
    tn, fp, fn, tp = confusion_matrix(test["label"], (full_prob >= t).astype(int), labels=[0, 1]).ravel()
    cm_rows.append((t, int(tp), int(fp), int(fn), int(tn)))
    print(f"Threshold {t}: caught {tp}, missed {fn}, wrongly flagged {fp}, correctly cleared {tn}")
pd.DataFrame(cm_rows, columns=["threshold", "TP", "FP", "FN", "TN"]).to_csv("confusion_matrix.csv", index=False)

# ------------------------------------------------------------------ 6. Score every review and save
df["text_score"] = cross_val_predict(text_model(), df["review_text"], df["label"],
                                     cv=5, method="predict_proba")[:, 1]
df["score"] = cross_val_predict(forest(), df[full_cols], df["label"], cv=5, method="predict_proba")[:, 1]


def level(s):
    return "High" if s >= 0.7 else "Medium" if s >= 0.4 else "Low"


def reasons(r):
    if r.score < 0.4:
        return ""
    out = []
    if r.no_order == 1:
        out.append("no order found for this product")
    if r.before_delivery == 1:
        out.append("review written before delivery")
    if r.cust_no_order_ratio >= 0.5:
        out.append(f"{r.cust_no_order_ratio:.0%} of this customer's reviews have no order")
    if r.rev_same_day >= 3:
        out.append(f"{int(r.rev_same_day)} reviews in one day vs {int(r.orders_that_day)} orders")
    if r.rev_5star_ratio >= 0.85 and r.rev_count >= 4:
        out.append(f"{r.rev_5star_ratio:.0%} of ratings are 5-star")
    if r.shared_address >= 3 or r.shared_device >= 3:
        out.append("shares address or device with other accounts")
    if r.account_age < 60:
        out.append("new account")
    if r.mismatch_hi == 1:
        out.append("high rating but negative text")
    if r.mismatch_lo == 1:
        out.append("low rating but positive text")
    if r.text_score >= 0.7:
        out.append("repeated or promotional wording")
    return "; ".join(out)


df["level"] = df["score"].apply(level)
df["reason_text"] = df.apply(reasons, axis=1)
cur = con.cursor()
cur.execute("DELETE FROM predictions")
cur.executemany(
    "INSERT INTO predictions(review_id, suspicion_score, level, reasons, model_used) VALUES (?,?,?,?,?)",
    [(int(r.review_id), round(float(r.score), 4), r.level, r.reason_text, "rf_v2_purchase_history")
     for r in df.itertuples()])
con.commit()

print("\n=== Reviews by level ===")
print(df["level"].value_counts().reindex(["High", "Medium", "Low"]).to_string())
print("\n=== Product ratings: original vs adjusted ===")
print(f"{'Product':<22}{'Reviews':>8}{'Original':>10}{'Adjusted':>10}")
for name, total, orig, adj in cur.execute(
        "SELECT name, total_reviews, original_rating, adjusted_rating FROM product_ratings"):
    print(f"{name:<22}{total:>8}{orig:>10}{adj:>10}")
con.close()
print("\nSaved: model_comparison_v2.csv, feature_importance.csv, threshold_table.csv, confusion_matrix.csv "
      "and predictions in", DB_FILE)
