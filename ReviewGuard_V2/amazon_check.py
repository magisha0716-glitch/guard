"""ReviewGuard: test on REAL Amazon reviews (Amazon Reviews 2023, one category file).
Run:  python amazon_check.py amazon_reviews.jsonl
Needs: pip install pandas

This dataset has NO fake/genuine labels, so no accuracy can be reported here.
The score is a transparent RULE-BASED suspicion score. The weights are our own choices.

Version 2 changes
- HTML like <br /> is cleaned from the text.
- Same text copied by DIFFERENT users counts much more than the same user repeating a
  sentence (a user may honestly review several colours or sizes with one comment).
- Version 2.1: the copy rule only counts texts of 8 or more words, because short phrases
  such as "I love this product" are written by many honest people.
- "Not verified" is NOT part of the score any more. It is used as an independent check.
- Writes amazon_manual_check.csv: 30 flagged reviews for you to label by hand.
"""
import os
import sys

import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 else "amazon_reviews.jsonl"
MAX_ROWS = 100000

if not os.path.exists(PATH):
    sys.exit(f"File not found: {PATH}\nPut the Amazon .jsonl file in this folder, "
             "then run:  python amazon_check.py yourfile.jsonl")

# ------------------------------------------------------------------ 1. Load and clean
df = pd.read_json(PATH, lines=True, nrows=MAX_ROWS, dtype=False, convert_dates=False)
product_col = "parent_asin" if "parent_asin" in df.columns else "asin"
for col in ("user_id", "rating", "text", "timestamp", product_col):
    if col not in df.columns:
        sys.exit(f"Column '{col}' not found. Columns in this file: {list(df.columns)}")

df["text"] = (df["text"].fillna("").astype(str)
              .str.replace(r"<[^>]+>", " ", regex=True)        # remove <br /> and other HTML
              .str.replace(r"\s+", " ", regex=True).str.strip())
df = df.dropna(subset=["user_id", "timestamp", "rating"]).copy()
ts = pd.to_numeric(df["timestamp"], errors="coerce")
df = df[ts.notna()].copy()
ts = ts[df.index]
df["date"] = pd.to_datetime(ts, unit="ms" if ts.median() > 1e11 else "s").dt.normalize()
has_verified = "verified_purchase" in df.columns
df["unverified"] = (~df["verified_purchase"].astype(bool)).astype(int) if has_verified else 0
df = df.reset_index(drop=True)
print(f"Loaded {len(df)} real reviews, {df['user_id'].nunique()} reviewers, "
      f"{df[product_col].nunique()} products")
if has_verified:
    print(f"Verified purchases: {1 - df['unverified'].mean():.0%}")

# ------------------------------------------------------------------ 2. Features
norm = df["text"].str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
df["norm"] = norm
df["words"] = norm.str.split().str.len().fillna(0)
repeat_ok = df["words"] >= 4          # a user repeating a sentence: ignore very short texts
copy_ok = df["words"] >= 8            # copied by different users: short phrases like "I love it" are common

users_per_text = df.groupby("norm")["user_id"].nunique()
df["same_text_users"] = df["norm"].map(users_per_text).where(copy_ok, 1)    # different users with this text
df["same_user_repeat"] = df.groupby(["user_id", "norm"])["rating"].transform("count").where(repeat_ok, 1)

df["is5"] = (df["rating"] >= 5).astype(int)
g = df.groupby("user_id")
df["user_reviews"] = g["rating"].transform("count")
df["user_5star"] = g["is5"].transform("mean")
df["same_day"] = df.groupby(["user_id", "date"])["rating"].transform("count")
df["week"] = df["date"].dt.strftime("%G-%V")
df["prod_week"] = df.groupby([product_col, "week"])["rating"].transform("count")
burst_limit = max(10, df["prod_week"].quantile(0.99))

# ------------------------------------------------------------------ 3. Rule-based score (no "verified" in it)
score = pd.Series(0.0, index=df.index)
score += 0.30 * ((df["same_text_users"] - 1).clip(0, 2) / 2)      # same text from 2-3+ different users
score += 0.10 * ((df["same_user_repeat"] >= 3) * 1.0)             # one user repeating a sentence (weak)
score += 0.25 * ((df["same_day"] - 1).clip(0, 3) / 3)
score += 0.15 * ((df["user_reviews"] >= 4) & (df["user_5star"] >= 0.9))
score += 0.10 * (df["prod_week"] >= burst_limit)
score += 0.05 * (df["words"] <= 5)
df["score"] = score.clip(0, 1).round(3)
df["level"] = pd.cut(df["score"], [-1, 0.30, 0.55, 2], labels=["Low", "Medium", "High"], right=False)


def reasons(r):
    out = []
    if r.same_text_users >= 2:
        out.append(f"same text used by {int(r.same_text_users)} different users")
    if r.same_user_repeat >= 3:
        out.append(f"this user wrote the same text {int(r.same_user_repeat)} times")
    if r.same_day >= 2:
        out.append(f"{int(r.same_day)} reviews by this user in one day")
    if r.user_reviews >= 4 and r.user_5star >= 0.9:
        out.append(f"user gives {r.user_5star:.0%} 5-star ratings")
    if r.prod_week >= burst_limit:
        out.append(f"{int(r.prod_week)} reviews for this product in one week")
    return "; ".join(out)


flag = df[df["level"].isin(["Medium", "High"])].copy()
flag["reasons"] = flag.apply(reasons, axis=1)

# ------------------------------------------------------------------ 4. Results
print("\n=== Reviews by level ===")
counts = df["level"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int)
for lv, n in counts.items():
    print(f"  {lv:<7}{n:>8}  ({n / len(df):.1%})")

print("\n=== Which signals fired (Medium + High reviews) ===")
sig = {"same text from different users": (flag["same_text_users"] >= 2).mean(),
       "same user repeating a text": (flag["same_user_repeat"] >= 3).mean(),
       "several reviews in one day": (flag["same_day"] >= 2).mean(),
       "always-5-star reviewer": ((flag["user_reviews"] >= 4) & (flag["user_5star"] >= 0.9)).mean(),
       "product review burst": (flag["prod_week"] >= burst_limit).mean()}
for k, v in sig.items():
    print(f"  {k:<32}{v:>6.0%}")

if has_verified and len(flag):
    print("\n=== Independent check: share of NOT verified purchases (not used in the score) ===")
    print(f"  Medium + High reviews: {flag['unverified'].mean():.1%}")
    print(f"  Low reviews:           {df[df['level'] == 'Low']['unverified'].mean():.1%}")

print("\n=== 8 example flagged reviews (read them yourself!) ===")
for r in flag.sort_values("score", ascending=False).head(8).itertuples():
    print(f"  [{r.level} {r.score:.2f}] {r.rating:.0f} stars | {r.text[:110]!r}\n      why: {r.reasons}")

cols = ["user_id", product_col, "rating", "date", "score", "level", "reasons", "text"]
flag.sort_values("score", ascending=False)[cols].head(500).to_csv("amazon_flagged_reviews.csv", index=False)
pd.DataFrame({"level": counts.index, "reviews": counts.values}).to_csv("amazon_summary.csv", index=False)

# 30 reviews for a manual check: 15 most suspicious + 15 random flagged
top = flag.sort_values("score", ascending=False).head(15)
rest = flag.drop(top.index)
sample = pd.concat([top, rest.sample(min(15, len(rest)), random_state=1)])
out = sample[["text", "rating", "level", "reasons"]].copy()
out["your_label"] = ""        # fill with: suspicious / normal / not sure
out.to_csv("amazon_manual_check.csv", index=False)
print("\nSaved: amazon_flagged_reviews.csv, amazon_summary.csv, amazon_manual_check.csv")
