"""ReviewGuard v2, Step 5: login, roles and analyst review queue.
Run:  python app_v3.py     then open  http://127.0.0.1:5000
First run creates two DEMO accounts (printed in the terminal). Change the passwords afterwards.

Roles
  admin    : everything, plus the Users page
  analyst  : products, customers, dashboard, review queue (confirm / not suspicious)
"""
import csv
import io
import json
import os
import re
import secrets
import sqlite3
from datetime import date
from functools import wraps

import pandas as pd
from flask import Flask, Response, abort, redirect, render_template_string, request, session
from markupsafe import escape
from werkzeug.security import check_password_hash, generate_password_hash

DB_FILE = "reviewguard_v2.db"
app = Flask(__name__)
# For a real deployment set REVIEWGUARD_SECRET to a long random value
app.secret_key = os.environ.get("REVIEWGUARD_SECRET", "demo-only-change-me")

DEMO_USERS = [("admin", "Admin@12345", "admin"), ("analyst", "Analyst@12345", "analyst")]


# ----------------------------------------------------------------- helpers
def esc(x):
    return str(escape(x))


def connect():
    con = sqlite3.connect(DB_FILE)
    con.row_factory = sqlite3.Row
    return con


def query(sql, args=()):
    con = connect()
    rows = con.execute(sql, args).fetchall()
    con.close()
    return rows


def execute(sql, args=()):
    con = connect()
    con.execute(sql, args)
    con.commit()
    con.close()


def badge(level):
    return f"<span class='lv {level}'>{level}</span>"


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


def csrf_input():
    return f"<input type='hidden' name='csrf' value='{csrf_token()}'>"


def ensure_setup():
    """Rebuild the rating view so analyst decisions count, and create demo users."""
    con = connect()
    con.executescript("""
        DROP VIEW IF EXISTS product_ratings;
        CREATE VIEW product_ratings AS
        SELECT p.product_id, p.name,
               COUNT(r.review_id)      AS total_reviews,
               ROUND(AVG(r.rating), 2) AS original_rating,
               ROUND(AVG(CASE
                   WHEN d.decision = 'confirmed' THEN NULL
                   WHEN d.decision = 'not_suspicious' THEN r.rating
                   WHEN IFNULL(pr.suspicion_score, 0) >= 0.7 THEN NULL
                   ELSE r.rating END), 2) AS adjusted_rating
        FROM products p
        LEFT JOIN reviews r            ON r.product_id = p.product_id
        LEFT JOIN predictions pr       ON pr.review_id = r.review_id
        LEFT JOIN analyst_decisions d  ON d.review_id = r.review_id
        GROUP BY p.product_id;
    """)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
        INSERT OR IGNORE INTO settings(key, value) VALUES ('alert_threshold', '8');
    """)
    if con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        for name, pw, role in DEMO_USERS:
            con.execute("INSERT INTO users(username, password_hash, role) VALUES (?,?,?)",
                        (name, generate_password_hash(pw), role))
        print("\nDemo accounts created (change these passwords):")
        for name, pw, role in DEMO_USERS:
            print(f"  {role:<8} username: {name:<8} password: {pw}")
        print()
    con.commit()
    con.close()


def login_required(roles=None):
    def deco(f):
        @wraps(f)
        def wrapper(*a, **kw):
            if "user" not in session:
                return redirect("/login")
            if roles and session.get("role") not in roles:
                abort(403)
            return f(*a, **kw)
        return wrapper
    return deco


@app.before_request
def check_csrf():
    if request.method == "POST":
        expected = session.get("csrf")
        sent = request.form.get("csrf", "")
        if not expected or not secrets.compare_digest(expected, sent):
            abort(400)


def alert_threshold():
    rows = query("SELECT value FROM settings WHERE key = 'alert_threshold'")
    return float(rows[0]["value"]) if rows else 8.0


def alerts_data():
    """Products with too many High reviews, and accounts with several High reviews."""
    limit = alert_threshold()
    products = query("""
        SELECT p.product_id, p.name, COUNT(*) AS total, SUM(pr.level = 'High') AS high,
               SUM(pr.level = 'High') * 100.0 / COUNT(*) AS pct
        FROM products p
        JOIN reviews r      ON r.product_id = p.product_id
        JOIN predictions pr ON pr.review_id = r.review_id
        GROUP BY p.product_id
        HAVING SUM(pr.level = 'High') * 100.0 / COUNT(*) >= ?
        ORDER BY pct DESC""", (limit,))
    accounts = query("""
        SELECT r.customer_id, COUNT(*) AS high,
               (SELECT COUNT(*) FROM orders o WHERE o.customer_id = r.customer_id) AS orders
        FROM reviews r JOIN predictions pr ON pr.review_id = r.review_id
        WHERE pr.level = 'High'
        GROUP BY r.customer_id HAVING COUNT(*) >= 3
        ORDER BY high DESC LIMIT 20""")
    return products, accounts


PAGE = """
<!doctype html>
<html><head><meta charset="utf-8"><title>ReviewGuard</title>
<style>
 body{font-family:Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}
 h1{margin-bottom:4px} .sub{color:#666;margin-top:0}
 nav a{margin-right:14px;color:#0b5fff;text-decoration:none}
 .who{float:right;font-size:13px;color:#555}
 table{border-collapse:collapse;width:100%;margin:12px 0}
 th,td{border:1px solid #ddd;padding:8px;text-align:left;font-size:14px;vertical-align:top}
 th{background:#f3f5f9}
 .good{color:#1b7f3b;font-weight:bold} .bad{color:#b00020;font-weight:bold}
 .card{background:#f8f9fc;border:1px solid #e1e5ee;border-radius:8px;padding:12px;margin:12px 0}
 .lv{padding:2px 8px;border-radius:10px;color:#fff;font-size:12px}
 .High{background:#b00020} .Medium{background:#e08a00} .Low{background:#1b7f3b}
 input[type=text],input[type=password],select{padding:6px;font-size:14px} button{padding:6px 12px;cursor:pointer}
 .yes{background:#b00020;color:#fff;border:0;border-radius:4px} .no{background:#1b7f3b;color:#fff;border:0;border-radius:4px}
 .note{font-size:13px;color:#666} .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
 .err{color:#b00020} @media(max-width:800px){.grid{grid-template-columns:1fr}}
</style></head><body>
<h1>ReviewGuard</h1>
<p class="sub">Finds suspicious reviews using review text, reviewer behaviour and purchase history</p>
{% if user %}
<div class="who">{{ user }} ({{ role }}) &nbsp; <a href="/password">Change password</a> &nbsp; <a href="/logout">Logout</a></div>
<nav><a href="/">Products</a><a href="/queue">Review queue</a><a href="/alerts">Alerts{% if alert_count %} ({{ alert_count }}){% endif %}</a><a href="/dashboard">Dashboard</a>
{% if role == 'admin' %}<a href="/admin/users">Users</a>{% endif %}</nav>
<form action="/search" method="get" style="margin:10px 0">
  <input type="text" name="cid" placeholder="Customer ID (1 to 730)">
  <button type="submit">Look up customer</button>
</form>
{% endif %}
<hr>
{{ body|safe }}
<p class="note">Simulated data. A High level means "very suspicious", not proof that a review is fake.</p>
</body></html>
"""


def page(html, status=200):
    count = 0
    if session.get("user"):
        products, accounts = alerts_data()
        count = len(products) + len(accounts)
    return render_template_string(PAGE, body=html, user=session.get("user"),
                                  role=session.get("role"), alert_count=count), status


# ----------------------------------------------------------------- login
@app.route("/login", methods=["GET", "POST"])
def login():
    msg = ""
    if request.method == "POST":
        rows = query("SELECT * FROM users WHERE username = ?", (request.form.get("username", "").strip(),))
        if rows and check_password_hash(rows[0]["password_hash"], request.form.get("password", "")):
            session.clear()
            session["user"], session["role"] = rows[0]["username"], rows[0]["role"]
            return redirect("/")
        msg = "<p class='err'>Wrong username or password.</p>"
    html = (f"<h2>Login</h2>{msg}<form method='post'>{csrf_input()}"
            "<p><input type='text' name='username' placeholder='Username' autofocus></p>"
            "<p><input type='password' name='password' placeholder='Password'></p>"
            "<button type='submit'>Login</button></form>")
    return page(html, 401 if msg else 200)


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.route("/password", methods=["GET", "POST"])
@login_required()
def change_password():
    msg = ""
    if request.method == "POST":
        row = query("SELECT * FROM users WHERE username = ?", (session["user"],))[0]
        new = request.form.get("new", "")
        if not check_password_hash(row["password_hash"], request.form.get("current", "")):
            msg = "<p class='err'>Current password is wrong.</p>"
        elif len(new) < 8:
            msg = "<p class='err'>New password must be at least 8 characters.</p>"
        else:
            execute("UPDATE users SET password_hash = ? WHERE username = ?",
                    (generate_password_hash(new), session["user"]))
            msg = "<p class='good'>Password changed.</p>"
    html = (f"<h2>Change password</h2>{msg}<form method='post'>{csrf_input()}"
            "<p><input type='password' name='current' placeholder='Current password'></p>"
            "<p><input type='password' name='new' placeholder='New password (8+ characters)'></p>"
            "<button type='submit'>Change</button></form>")
    return page(html)


# ----------------------------------------------------------------- main pages
@app.route("/")
@login_required()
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
    html += ("</table><p><a href='/report/flagged.csv'>Download all flagged reviews (CSV, opens in Excel)</a></p>"
             "<p class='note'>Adjusted rating leaves out High-level reviews and reviews an analyst "
             "confirmed as suspicious. Reviews an analyst marked 'not suspicious' stay in.</p>")
    return page(html)


@app.route("/product/<int:pid>")
@login_required()
def product(pid):
    info = query("SELECT * FROM product_ratings WHERE product_id = ?", (pid,))
    if not info:
        return page("<p>Product not found.</p>", 404)
    p = info[0]
    reviews = query("""
        SELECT r.review_id, r.customer_id, r.rating, r.review_text,
               rc.has_order, pr.suspicion_score, pr.level, pr.reasons, d.decision
        FROM reviews r
        JOIN predictions pr   ON pr.review_id = r.review_id
        JOIN review_checks rc ON rc.review_id = r.review_id
        LEFT JOIN analyst_decisions d ON d.review_id = r.review_id
        WHERE r.product_id = ? AND pr.level IN ('High', 'Medium')
        ORDER BY pr.suspicion_score DESC LIMIT 40""", (pid,))
    html = (f"<h2>{esc(p['name'])}</h2><div class='card'>Original rating: <b>{p['original_rating']}</b>"
            f" &rarr; Adjusted rating: <b class='good'>{p['adjusted_rating']}</b>"
            f" ({p['total_reviews']} reviews)</div>"
            "<h3>Suspicious reviews</h3><table><tr><th>Level</th><th>Score</th><th>Review</th>"
            "<th>Rating</th><th>Order?</th><th>Customer</th><th>Why</th><th>Analyst</th></tr>")
    for r in reviews:
        html += (f"<tr><td>{badge(r['level'])}</td><td>{r['suspicion_score']:.2f}</td>"
                 f"<td>{esc(r['review_text'])}</td><td>{r['rating']}</td>"
                 f"<td>{'Yes' if r['has_order'] else '<b class=bad>No</b>'}</td>"
                 f"<td><a href='/customer/{r['customer_id']}'>{r['customer_id']}</a></td>"
                 f"<td>{esc(r['reasons'])}</td><td>{esc(r['decision'] or '-')}</td></tr>")
    html += (f"</table><p><a href='/report/flagged.csv?product={pid}'>Download this product's flagged reviews "
             "(CSV, opens in Excel)</a></p><p><a href='/'>&larr; Back to products</a></p>")
    return page(html)


@app.route("/customer/<int:cid>")
@login_required()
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
    reviews = query("""SELECT p.name AS product, r.review_text, r.review_date,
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
@login_required()
def search():
    cid = request.args.get("cid", "").strip()
    if cid.isdigit():
        return redirect(f"/customer/{int(cid)}")
    return page("<p>Please enter a customer ID (a number).</p>", 400)


# ----------------------------------------------------------------- analyst queue
@app.route("/queue")
@login_required(("admin", "analyst"))
def queue():
    counts = {r["decision"]: r["n"] for r in query(
        "SELECT decision, COUNT(*) AS n FROM analyst_decisions GROUP BY decision")}
    pending = query("""SELECT COUNT(*) AS n FROM predictions pr
                       LEFT JOIN analyst_decisions d ON d.review_id = pr.review_id
                       WHERE pr.level IN ('High', 'Medium') AND d.review_id IS NULL""")[0]["n"]
    rows = query("""
        SELECT r.review_id, r.customer_id, p.name AS product, r.rating, r.review_text,
               rc.has_order, pr.suspicion_score, pr.level, pr.reasons
        FROM reviews r
        JOIN products p       ON p.product_id = r.product_id
        JOIN predictions pr   ON pr.review_id = r.review_id
        JOIN review_checks rc ON rc.review_id = r.review_id
        LEFT JOIN analyst_decisions d ON d.review_id = r.review_id
        WHERE pr.level IN ('High', 'Medium') AND d.review_id IS NULL
        ORDER BY pr.suspicion_score DESC LIMIT 30""")
    html = ("<h2>Review queue</h2><div class='card'>"
            f"Waiting for a decision: <b>{pending}</b> &nbsp;|&nbsp; "
            f"Confirmed suspicious: <b class='bad'>{counts.get('confirmed', 0)}</b> &nbsp;|&nbsp; "
            f"Marked not suspicious: <b class='good'>{counts.get('not_suspicious', 0)}</b></div>"
            "<p class='note'>Showing the 30 most suspicious reviews. Check the reasons and the customer's "
            "purchase history, then decide.</p>"
            "<table><tr><th>Level</th><th>Review</th><th>Why flagged</th><th>Decision</th></tr>")
    for r in rows:
        html += (f"<tr><td>{badge(r['level'])}<br>{r['suspicion_score']:.2f}</td>"
                 f"<td><b>{esc(r['product'])}</b>, {r['rating']} stars, order: "
                 f"{'Yes' if r['has_order'] else '<b class=bad>No</b>'}<br>{esc(r['review_text'])}<br>"
                 f"<a href='/customer/{r['customer_id']}'>Customer {r['customer_id']}</a></td>"
                 f"<td>{esc(r['reasons'])}</td>"
                 f"<td><form method='post' action='/decide' style='margin:0'>{csrf_input()}"
                 f"<input type='hidden' name='review_id' value='{r['review_id']}'>"
                 "<button class='yes' name='decision' value='confirmed'>Suspicious</button> "
                 "<button class='no' name='decision' value='not_suspicious'>Not suspicious</button>"
                 "</form></td></tr>")
    if not rows:
        html += "<tr><td colspan='4'>Nothing waiting. Good work!</td></tr>"
    html += "</table>"
    return page(html)


@app.route("/decide", methods=["POST"])
@login_required(("admin", "analyst"))
def decide():
    decision = request.form.get("decision")
    rid = request.form.get("review_id", "")
    if decision not in ("confirmed", "not_suspicious") or not rid.isdigit():
        abort(400)
    if not query("SELECT 1 FROM reviews WHERE review_id = ?", (int(rid),)):
        abort(404)
    execute("INSERT OR REPLACE INTO analyst_decisions(review_id, decision, decided_by, decided_on) "
            "VALUES (?,?,?,?)", (int(rid), decision, session["user"], date.today().isoformat()))
    return redirect("/queue")


# ----------------------------------------------------------------- alerts
@app.route("/alerts", methods=["GET", "POST"])
@login_required()
def alerts():
    msg = ""
    if request.method == "POST":
        if session.get("role") != "admin":
            abort(403)
        try:
            value = float(request.form.get("threshold", ""))
        except ValueError:
            value = None
        if value is None or not (1 <= value <= 100):
            msg = "<p class='err'>Enter a number from 1 to 100.</p>"
        else:
            execute("INSERT OR REPLACE INTO settings(key, value) VALUES ('alert_threshold', ?)", (str(value),))
            msg = f"<p class='good'>Alert limit set to {value:g}%.</p>"
    limit = alert_threshold()
    products, accounts = alerts_data()
    html = (f"<h2>Alerts</h2>{msg}<div class='card'>Alert limit: a product is flagged when "
            f"<b>{limit:g}%</b> or more of its reviews are High. An account is flagged when "
            "it has <b>3 or more</b> High reviews.</div>")
    if session.get("role") == "admin":
        html += (f"<form method='post'>{csrf_input()}Change the limit (%): "
                 f"<input type='text' name='threshold' value='{limit:g}' size='5'> "
                 "<button type='submit'>Save</button></form>")
    html += "<h3>Products to check</h3>"
    if products:
        html += "<table><tr><th>Product</th><th>Reviews</th><th>High reviews</th><th>Share</th></tr>"
        for p in products:
            html += (f"<tr><td><a href='/product/{p['product_id']}'>{esc(p['name'])}</a></td><td>{p['total']}</td>"
                     f"<td class='bad'>{p['high']}</td><td>{p['pct']:.1f}%</td></tr>")
        html += "</table>"
    else:
        html += "<p>No product is above the limit.</p>"
    html += "<h3>Accounts to check</h3>"
    if accounts:
        html += "<table><tr><th>Customer</th><th>High reviews</th><th>Orders</th></tr>"
        for c in accounts:
            html += (f"<tr><td><a href='/customer/{c['customer_id']}'>{c['customer_id']}</a></td>"
                     f"<td class='bad'>{c['high']}</td><td>{c['orders']}</td></tr>")
        html += "</table>"
    else:
        html += "<p>No account has 3 or more High reviews.</p>"
    return page(html)


# ----------------------------------------------------------------- admin
@app.route("/admin/users", methods=["GET", "POST"])
@login_required(("admin",))
def admin_users():
    msg = ""
    if request.method == "POST":
        name = request.form.get("username", "").strip()
        pw = request.form.get("password", "")
        role = request.form.get("role")
        if not re.fullmatch(r"[A-Za-z0-9_]{3,30}", name):
            msg = "<p class='err'>Username: 3 to 30 letters, numbers or underscore.</p>"
        elif len(pw) < 8:
            msg = "<p class='err'>Password must be at least 8 characters.</p>"
        elif role not in ("admin", "analyst"):
            msg = "<p class='err'>Choose a role.</p>"
        else:
            try:
                execute("INSERT INTO users(username, password_hash, role) VALUES (?,?,?)",
                        (name, generate_password_hash(pw), role))
                msg = f"<p class='good'>User {esc(name)} added.</p>"
            except sqlite3.IntegrityError:
                msg = "<p class='err'>That username already exists.</p>"
    users = query("SELECT username, role FROM users ORDER BY user_id")
    html = f"<h2>Users</h2>{msg}<table><tr><th>Username</th><th>Role</th></tr>"
    for u in users:
        html += f"<tr><td>{esc(u['username'])}</td><td>{esc(u['role'])}</td></tr>"
    html += (f"</table><h3>Add a user</h3><form method='post'>{csrf_input()}"
             "<input type='text' name='username' placeholder='Username'> "
             "<input type='password' name='password' placeholder='Password (8+ characters)'> "
             "<select name='role'><option value='analyst'>analyst</option><option value='admin'>admin</option></select> "
             "<button type='submit'>Add</button></form>")
    return page(html)


# ----------------------------------------------------------------- reports (CSV, opens in Excel)
def safe_cell(value):
    """Stop spreadsheet formulas: a text that starts with = + - @ is shown as plain text in Excel."""
    s = "" if value is None else str(value)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


@app.route("/report/flagged.csv")
@login_required()
def report_flagged():
    pid = request.args.get("product", "")
    sql = """SELECT r.review_id, p.name AS product, r.customer_id, r.rating, r.review_text, r.review_date,
                    pr.level, pr.suspicion_score, pr.reasons, IFNULL(d.decision, '') AS analyst_decision
             FROM reviews r
             JOIN products p     ON p.product_id = r.product_id
             JOIN predictions pr ON pr.review_id = r.review_id
             LEFT JOIN analyst_decisions d ON d.review_id = r.review_id
             WHERE pr.level IN ('High', 'Medium')"""
    args = ()
    if pid:
        if not pid.isdigit():
            abort(400)
        sql += " AND r.product_id = ?"
        args = (int(pid),)
    rows = query(sql + " ORDER BY pr.suspicion_score DESC", args)
    out = io.StringIO()
    out.write("\ufeff")                       # lets Excel read the file correctly
    w = csv.writer(out)
    w.writerow(["review_id", "product", "customer_id", "rating", "review_text", "review_date",
                "level", "suspicion_score", "reasons", "analyst_decision"])
    for r in rows:
        w.writerow([r["review_id"], safe_cell(r["product"]), r["customer_id"], r["rating"],
                    safe_cell(r["review_text"]), r["review_date"], r["level"],
                    round(r["suspicion_score"], 3), safe_cell(r["reasons"]), r["analyst_decision"]])
    name = f"flagged_reviews_product_{pid}.csv" if pid else "flagged_reviews_all.csv"
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


# ----------------------------------------------------------------- dashboard
def read_csv_or_none(path, **kw):
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


def confusion_html(cm):
    if cm is None:
        return ""
    html = ("<h3>Confusion matrix (test set, simulated data)</h3><div class='grid'>")
    for r in cm.itertuples():
        html += (f"<div><b>Threshold {r.threshold}</b><table><tr><th></th><th>Predicted suspicious</th>"
                 f"<th>Predicted normal</th></tr>"
                 f"<tr><th>Really suspicious</th><td class='good'>{r.TP}<br><span class='note'>caught</span></td>"
                 f"<td class='bad'>{r.FN}<br><span class='note'>missed</span></td></tr>"
                 f"<tr><th>Really normal</th><td class='bad'>{r.FP}<br><span class='note'>wrongly flagged</span></td>"
                 f"<td class='good'>{r.TN}<br><span class='note'>correctly cleared</span></td></tr></table></div>")
    return html + "</div>"


@app.route("/dashboard")
@login_required()
def dashboard():
    prods = query("SELECT name, original_rating, adjusted_rating FROM product_ratings")
    lv = {r["level"]: r["n"] for r in query("SELECT level, COUNT(*) AS n FROM predictions GROUP BY level")}
    total = sum(lv.values()) or 1
    dec = {r["decision"]: r["n"] for r in query(
        "SELECT decision, COUNT(*) AS n FROM analyst_decisions GROUP BY decision")}
    comp = read_csv_or_none("model_comparison_v2.csv")
    imp = read_csv_or_none("feature_importance.csv", index_col=0)
    thr = read_csv_or_none("threshold_table.csv")
    cm = read_csv_or_none("confusion_matrix.csv")
    data = {
        "names": [p["name"] for p in prods],
        "orig": [p["original_rating"] for p in prods],
        "adj": [p["adjusted_rating"] for p in prods],
        "levels": [lv.get("High", 0), lv.get("Medium", 0), lv.get("Low", 0)],
        "models": list(comp["Model"]) if comp is not None else [],
        "f1": [float(v) for v in (comp["F1_5fold"] if "F1_5fold" in comp else comp["F1"])] if comp is not None else [],
        "feat": list(imp.index[:8]) if imp is not None else [],
        "featv": [float(v) for v in imp["importance"][:8]] if imp is not None else [],
        "thr": [str(t) for t in thr["threshold"]] if thr is not None else [],
        "prec": [float(v) for v in thr["precision"]] if thr is not None else [],
        "rec": [float(v) for v in thr["recall"]] if thr is not None else [],
    }
    html = (
        "<h2>Dashboard</h2>"
        f"<div class='card'>{total} reviews checked &mdash; <b class='bad'>{lv.get('High', 0)}</b> High, "
        f"<b>{lv.get('Medium', 0)}</b> Medium, <b class='good'>{lv.get('Low', 0)}</b> Low<br>"
        f"Analyst decisions: <b class='bad'>{dec.get('confirmed', 0)}</b> confirmed suspicious, "
        f"<b class='good'>{dec.get('not_suspicious', 0)}</b> marked not suspicious</div>"
        + confusion_html(cm) +
        "<div class='grid'>"
        "<div><h3>Original vs adjusted rating</h3><canvas id='c1'></canvas></div>"
        "<div><h3>Reviews by level</h3><canvas id='c2'></canvas></div>"
        "<div><h3>Model comparison (F1, 5-fold check)</h3><canvas id='c3'></canvas></div>"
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


ensure_setup()

if __name__ == "__main__":
    app.run(debug=True)
