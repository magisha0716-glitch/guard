"""ReviewGuard v2, Step 4: web app.
Install once:  python -m pip install flask
Run:           python app_v2.py      then open  http://127.0.0.1:5000
Needs (made by earlier steps): reviewguard_v2.db, model_comparison_v2.csv,
feature_importance.csv, threshold_table.csv
"""
import json
import os
import sqlite3

import pandas as pd
from flask import Flask, redirect, render_template_string, request
from markupsafe import escape

DB_FILE = "reviewguard_v2.db"
app = Flask(__name__)


def esc(x):
    return str(escape(x))


def query(sql, args=()):
    con = sqlite3.connect(DB_FILE)
    con.row_factory = sqlite3.Row
    rows = con.execute(sql, args).fetchall()
    con.close()
    return rows


def badge(level):
    return f"<span class='lv {level}'>{level}</span>"


PAGE = """
<!doctype html>
<html><head><meta charset="utf-8"><title>ReviewGuard</title>
<style>
 body{font-family:Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}
 h1{margin-bottom:4px} .sub{color:#666;margin-top:0}
 nav a{margin-right:14px;color:#0b5fff;text-decoration:none}
 table{border-collapse:collapse;width:100%;margin:12px 0}
 th,td{border:1px solid #ddd;padding:8px;text-align:left;font-size:14px;vertical-align:top}
 th{background:#f3f5f9}
 .good{color:#1b7f3b;font-weight:bold} .bad{color:#b00020;font-weight:bold}
 .card{background:#f8f9fc;border:1px solid #e1e5ee;border-radius:8px;padding:12px;margin:12px 0}
 .lv{padding:2px 8px;border-radius:10px;color:#fff;font-size:12px}
 .High{background:#b00020} .Medium{background:#e08a00} .Low{background:#1b7f3b}
 input[type=text]{padding:6px;font-size:14px} button{padding:6px 14px}
 .note{font-size:13px;color:#666} .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
 @media(max-width:800px){.grid{grid-template-columns:1fr}}
</style></head><body>
<h1>ReviewGuard</h1>
<p class="sub">Finds suspicious reviews using review text, reviewer behaviour and purchase history</p>
<nav><a href="/">Products</a><a href="/dashboard">Dashboard</a></nav>
<form action="/search" method="get" style="margin:10px 0">
  <input type="text" name="cid" placeholder="Customer ID (1 to 730)">
  <button type="submit">Look up customer</button>
</form>
<hr>
{{ body|safe }}
<p class="note">Simulated data. A High level means "very suspicious", not proof that a review is fake.</p>
</body></html>
"""


def page(html, status=200):
    return render_template_string(PAGE, body=html), status


@app.route("/")
def home():
    rows = query("""
        SELECT v.product_id, v.name, v.total_reviews, v.original_rating, v.adjusted_rating,
               SUM(pr.level = 'High') AS high, SUM(pr.level = 'Medium') AS med
        FROM product_ratings v
        JOIN reviews r ON r.product_id = v.product_id
        JOIN predictions pr ON pr.review_id = r.review_id
        GROUP BY v.product_id""")
    html = ("<h2>Products</h2><table><tr><th>Product</th><th>Reviews</th><th>Original rating</th>"
            "<th>Adjusted rating</th><th>High</th><th>Medium</th></tr>")
    for r in rows:
        html += (f"<tr><td><a href='/product/{r['product_id']}'>{esc(r['name'])}</a></td>"
                 f"<td>{r['total_reviews']}</td><td>{r['original_rating']}</td>"
                 f"<td class='good'>{r['adjusted_rating']}</td>"
                 f"<td class='bad'>{r['high']}</td><td>{r['med']}</td></tr>")
    html += "</table><p class='note'>Adjusted rating leaves out reviews at the High level.</p>"
    return page(html)


@app.route("/product/<int:pid>")
def product(pid):
    info = query("SELECT * FROM product_ratings WHERE product_id = ?", (pid,))
    if not info:
        return page("<p>Product not found.</p>", 404)
    p = info[0]
    reviews = query("""
        SELECT r.review_id, r.customer_id, r.rating, r.review_text, r.review_date,
               rc.has_order, pr.suspicion_score, pr.level, pr.reasons
        FROM reviews r
        JOIN predictions pr   ON pr.review_id = r.review_id
        JOIN review_checks rc ON rc.review_id = r.review_id
        WHERE r.product_id = ? AND pr.level IN ('High', 'Medium')
        ORDER BY pr.suspicion_score DESC LIMIT 40""", (pid,))
    html = (f"<h2>{esc(p['name'])}</h2><div class='card'>Original rating: <b>{p['original_rating']}</b>"
            f" &rarr; Adjusted rating: <b class='good'>{p['adjusted_rating']}</b>"
            f" ({p['total_reviews']} reviews)</div>"
            "<h3>Suspicious reviews</h3><table><tr><th>Level</th><th>Score</th><th>Review</th>"
            "<th>Rating</th><th>Order?</th><th>Customer</th><th>Why</th></tr>")
    for r in reviews:
        html += (f"<tr><td>{badge(r['level'])}</td><td>{r['suspicion_score']:.2f}</td>"
                 f"<td>{esc(r['review_text'])}</td><td>{r['rating']}</td>"
                 f"<td>{'Yes' if r['has_order'] else '<b class=bad>No</b>'}</td>"
                 f"<td><a href='/customer/{r['customer_id']}'>{r['customer_id']}</a></td>"
                 f"<td>{esc(r['reasons'])}</td></tr>")
    html += "</table><p><a href='/'>&larr; Back to products</a></p>"
    return page(html)


@app.route("/customer/<int:cid>")
def customer(cid):
    c = query("""SELECT c.*, (SELECT COUNT(*) FROM customers WHERE address_id = c.address_id) AS same_addr,
                        (SELECT COUNT(*) FROM customers WHERE device_id = c.device_id) AS same_dev
                 FROM customers c WHERE customer_id = ?""", (cid,))
    if not c:
        return page("<p>Customer not found.</p>", 404)
    c = c[0]
    orders = query("""SELECT p.name, o.order_date, o.delivered_on FROM orders o
                      JOIN products p ON p.product_id = o.product_id
                      WHERE o.customer_id = ? ORDER BY o.order_date""", (cid,))
    reviews = query("""SELECT p.name AS product, r.rating, r.review_text, r.review_date,
                              rc.has_order, pr.suspicion_score, pr.level
                       FROM reviews r
                       JOIN products p       ON p.product_id = r.product_id
                       JOIN review_checks rc ON rc.review_id = r.review_id
                       JOIN predictions pr   ON pr.review_id = r.review_id
                       WHERE r.customer_id = ? ORDER BY r.review_date""", (cid,))
    no_order = sum(1 for r in reviews if not r["has_order"])
    html = (f"<h2>{esc(c['name'])} (ID {cid})</h2><div class='card'>"
            f"Joined: {c['join_date']} &nbsp;|&nbsp; Orders: <b>{len(orders)}</b> &nbsp;|&nbsp; "
            f"Reviews: <b>{len(reviews)}</b> &nbsp;|&nbsp; Reviews with no order: "
            f"<b class='{'bad' if no_order else 'good'}'>{no_order}</b><br>"
            f"Accounts sharing this address: <b>{c['same_addr']}</b> &nbsp;|&nbsp; "
            f"sharing this device: <b>{c['same_dev']}</b></div>"
            "<div class='grid'><div><h3>Orders</h3><table><tr><th>Product</th><th>Ordered</th>"
            "<th>Delivered</th></tr>")
    for o in orders:
        html += f"<tr><td>{esc(o['name'])}</td><td>{o['order_date']}</td><td>{o['delivered_on']}</td></tr>"
    html += ("</table></div><div><h3>Reviews</h3><table><tr><th>Product</th><th>Date</th><th>Order?</th>"
             "<th>Level</th></tr>")
    for r in reviews:
        html += (f"<tr><td>{esc(r['product'])}<br><span class='note'>{esc(r['review_text'])}</span></td>"
                 f"<td>{r['review_date']}</td><td>{'Yes' if r['has_order'] else '<b class=bad>No</b>'}</td>"
                 f"<td>{badge(r['level'])} {r['suspicion_score']:.2f}</td></tr>")
    html += "</table></div></div><p><a href='/'>&larr; Back to products</a></p>"
    return page(html)


@app.route("/search")
def search():
    cid = request.args.get("cid", "").strip()
    if cid.isdigit():
        return redirect(f"/customer/{int(cid)}")
    return page("<p>Please enter a customer ID (a number).</p>", 400)


def read_csv_or_none(path, **kw):
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


@app.route("/dashboard")
def dashboard():
    prods = query("SELECT name, original_rating, adjusted_rating FROM product_ratings")
    lv = {r["level"]: r["n"] for r in query("SELECT level, COUNT(*) AS n FROM predictions GROUP BY level")}
    total = sum(lv.values()) or 1
    comp = read_csv_or_none("model_comparison_v2.csv")
    imp = read_csv_or_none("feature_importance.csv", index_col=0)
    thr = read_csv_or_none("threshold_table.csv")

    data = {
        "names": [p["name"] for p in prods],
        "orig": [p["original_rating"] for p in prods],
        "adj": [p["adjusted_rating"] for p in prods],
        "levels": [lv.get("High", 0), lv.get("Medium", 0), lv.get("Low", 0)],
        "models": list(comp["Model"]) if comp is not None else [],
        "f1": [float(v) for v in comp["F1"]] if comp is not None else [],
        "feat": list(imp.index[:8]) if imp is not None else [],
        "featv": [float(v) for v in imp["importance"][:8]] if imp is not None else [],
        "thr": [str(t) for t in thr["threshold"]] if thr is not None else [],
        "prec": [float(v) for v in thr["precision"]] if thr is not None else [],
        "rec": [float(v) for v in thr["recall"]] if thr is not None else [],
    }
    html = (
        "<h2>Dashboard</h2>"
        f"<div class='card'>{total} reviews checked &mdash; <b class='bad'>{lv.get('High', 0)}</b> High, "
        f"<b>{lv.get('Medium', 0)}</b> Medium, <b class='good'>{lv.get('Low', 0)}</b> Low</div>"
        "<div class='grid'>"
        "<div><h3>Original vs adjusted rating</h3><canvas id='c1'></canvas></div>"
        "<div><h3>Reviews by level</h3><canvas id='c2'></canvas></div>"
        "<div><h3>Model comparison (F1)</h3><canvas id='c3'></canvas></div>"
        "<div><h3>Most important features</h3><canvas id='c4'></canvas></div>"
        "</div>"
        "<h3>Precision and recall at different thresholds</h3><canvas id='c5' height='90'></canvas>"
        "<script src='https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js'></script><script>"
        f"const D={json.dumps(data)};"
        "new Chart(c1,{type:'bar',data:{labels:D.names,datasets:[{label:'Original',data:D.orig,backgroundColor:'#9aa5b8'},"
        "{label:'Adjusted',data:D.adj,backgroundColor:'#1b7f3b'}]},options:{scales:{y:{min:3,max:5}}}});"
        "new Chart(c2,{type:'doughnut',data:{labels:['High','Medium','Low'],datasets:[{data:D.levels,"
        "backgroundColor:['#b00020','#e08a00','#1b7f3b']}]}});"
        "if(D.models.length){new Chart(c3,{type:'bar',data:{labels:D.models,datasets:[{label:'F1',data:D.f1,"
        "backgroundColor:'#0b5fff'}]},options:{scales:{y:{min:0,max:1}}}});}"
        "if(D.feat.length){new Chart(c4,{type:'bar',data:{labels:D.feat,datasets:[{label:'Importance',data:D.featv,"
        "backgroundColor:'#7a4bd6'}]},options:{indexAxis:'y'}});}"
        "if(D.thr.length){new Chart(c5,{type:'line',data:{labels:D.thr,datasets:[{label:'Precision',data:D.prec,"
        "borderColor:'#0b5fff'},{label:'Recall',data:D.rec,borderColor:'#b00020'}]},options:{scales:{y:{min:0,max:1}}}});}"
        "</script>"
    )
    return page(html)


if __name__ == "__main__":
    app.run(debug=True)
