"""Tests for the v3 web app (login, roles, analyst queue).
Run:  python -m pytest -v
The tests work on a temporary COPY of the database, so your real data is not changed.
"""
import os
import re
import shutil
import sqlite3
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp()
for name in ("reviewguard_v2.db", "model_comparison_v2.csv", "feature_importance.csv", "threshold_table.csv", "confusion_matrix.csv"):
    if os.path.exists(os.path.join(HERE, name)):
        shutil.copy(os.path.join(HERE, name), TMP)
os.chdir(TMP)
sys.path.insert(0, HERE)

import app_v3  # noqa: E402


def new_client():
    return app_v3.app.test_client()


def token(client, url="/login"):
    html = client.get(url).data.decode()
    return re.search(r"name='csrf' value='([0-9a-f]+)'", html).group(1)


def login(username, password):
    c = new_client()
    r = c.post("/login", data={"username": username, "password": password, "csrf": token(c)})
    return c, r


def db():
    con = sqlite3.connect("reviewguard_v2.db")
    con.row_factory = sqlite3.Row
    return con


def test_anonymous_user_is_sent_to_login():
    r = new_client().get("/")
    assert r.status_code == 302 and "/login" in r.headers["Location"]


def test_wrong_password_is_refused():
    c, r = login("admin", "wrong-password")
    assert r.status_code == 401
    assert c.get("/").status_code == 302


def test_admin_can_log_in():
    c, r = login("admin", "Admin@12345")
    assert r.status_code == 302
    assert c.get("/").status_code == 200


def test_post_without_csrf_token_is_rejected():
    c = new_client()
    r = c.post("/login", data={"username": "admin", "password": "Admin@12345"})
    assert r.status_code == 400


def test_analyst_cannot_open_users_page():
    c, _ = login("analyst", "Analyst@12345")
    assert c.get("/admin/users").status_code == 403


def test_admin_can_open_users_page():
    c, _ = login("admin", "Admin@12345")
    assert c.get("/admin/users").status_code == 200


def test_passwords_are_stored_hashed():
    row = db().execute("SELECT password_hash FROM users WHERE username = 'admin'").fetchone()
    assert "Admin@12345" not in row["password_hash"]


def test_short_password_is_refused_for_new_user():
    c, _ = login("admin", "Admin@12345")
    r = c.post("/admin/users", data={"username": "newperson", "password": "short", "role": "analyst",
                                     "csrf": token(c, "/admin/users")})
    assert b"at least 8 characters" in r.data
    assert db().execute("SELECT COUNT(*) FROM users WHERE username = 'newperson'").fetchone()[0] == 0


def test_all_main_pages_load_for_analyst():
    c, _ = login("analyst", "Analyst@12345")
    for url in ("/", "/product/2", "/customer/701", "/dashboard", "/queue"):
        assert c.get(url).status_code == 200, url


def test_unknown_pages_give_404():
    c, _ = login("analyst", "Analyst@12345")
    assert c.get("/product/999").status_code == 404
    assert c.get("/customer/99999").status_code == 404


def test_invalid_decision_is_rejected():
    c, _ = login("analyst", "Analyst@12345")
    r = c.post("/decide", data={"review_id": "1", "decision": "delete_all", "csrf": token(c, "/queue")})
    assert r.status_code == 400


def test_analyst_decision_is_saved_and_changes_adjusted_rating():
    c, _ = login("analyst", "Analyst@12345")
    html = c.get("/queue").data.decode()
    rid = int(re.search(r"name='review_id' value='(\d+)'", html).group(1))
    pid = db().execute("SELECT product_id FROM reviews WHERE review_id = ?", (rid,)).fetchone()[0]
    before = db().execute("SELECT adjusted_rating FROM product_ratings WHERE product_id = ?", (pid,)).fetchone()[0]

    r = c.post("/decide", data={"review_id": rid, "decision": "not_suspicious", "csrf": token(c, "/queue")})
    assert r.status_code == 302

    row = db().execute("SELECT decision, decided_by FROM analyst_decisions WHERE review_id = ?", (rid,)).fetchone()
    assert row["decision"] == "not_suspicious" and row["decided_by"] == "analyst"
    after = db().execute("SELECT adjusted_rating FROM product_ratings WHERE product_id = ?", (pid,)).fetchone()[0]
    rows = db().execute("""SELECT r.rating, pr.suspicion_score, d.decision FROM reviews r
                           JOIN predictions pr ON pr.review_id = r.review_id
                           LEFT JOIN analyst_decisions d ON d.review_id = r.review_id
                           WHERE r.product_id = ?""", (pid,)).fetchall()
    kept = [x["rating"] for x in rows
            if x["decision"] == "not_suspicious" or (x["decision"] != "confirmed" and x["suspicion_score"] < 0.7)]
    assert after == round(sum(kept) / len(kept), 2)      # adjusted rating recalculated by hand
    assert f"name='review_id' value='{rid}'" not in c.get("/queue").data.decode()   # it left the queue


# ---------- report and confusion matrix tests ----------

def test_report_needs_login():
    assert new_client().get("/report/flagged.csv").status_code == 302


def test_report_is_a_csv_with_header_and_rows():
    c, _ = login("analyst", "Analyst@12345")
    r = c.get("/report/flagged.csv")
    assert r.status_code == 200 and "text/csv" in r.headers["Content-Type"]
    lines = r.data.decode("utf-8-sig").splitlines()
    assert lines[0].startswith("review_id,product,customer_id")
    assert len(lines) > 10


def test_report_product_filter_only_returns_that_product():
    import csv, io
    c, _ = login("analyst", "Analyst@12345")
    name = db().execute("SELECT name FROM products WHERE product_id = 2").fetchone()[0]
    rows = list(csv.DictReader(io.StringIO(c.get("/report/flagged.csv?product=2").data.decode("utf-8-sig"))))
    assert rows and all(r["product"] == name for r in rows)


def test_report_rejects_bad_product_value():
    c, _ = login("analyst", "Analyst@12345")
    assert c.get("/report/flagged.csv?product=abc").status_code == 400


def test_report_blocks_excel_formulas():
    assert app_v3.safe_cell("=1+1") == "'=1+1"
    assert app_v3.safe_cell("@cmd") == "'@cmd"
    assert app_v3.safe_cell("normal text") == "normal text"


def test_dashboard_shows_confusion_matrix():
    c, _ = login("analyst", "Analyst@12345")
    html = c.get("/dashboard").data.decode()
    assert "Confusion matrix" in html and "wrongly flagged" in html


# ---------- alert tests ----------

def test_alerts_page_loads_and_is_in_menu():
    c, _ = login("analyst", "Analyst@12345")
    html = c.get("/alerts").data.decode()
    assert "Products to check" in html and "Accounts to check" in html
    assert 'href="/alerts"' in html


def test_analyst_cannot_change_alert_limit():
    c, _ = login("analyst", "Analyst@12345")
    r = c.post("/alerts", data={"threshold": "50", "csrf": token(c, "/queue")})
    assert r.status_code == 403


def test_invalid_alert_limit_is_rejected():
    c, _ = login("admin", "Admin@12345")
    for bad in ("abc", "500", "0"):
        r = c.post("/alerts", data={"threshold": bad, "csrf": token(c, "/alerts")})
        assert b"from 1 to 100" in r.data


def test_admin_can_change_alert_limit_and_it_changes_the_alerts():
    c, _ = login("admin", "Admin@12345")
    c.post("/alerts", data={"threshold": "99", "csrf": token(c, "/alerts")})
    assert db().execute("SELECT value FROM settings WHERE key = 'alert_threshold'").fetchone()[0] == "99.0"
    assert b"No product is above the limit." in c.get("/alerts").data
    c.post("/alerts", data={"threshold": "1", "csrf": token(c, "/alerts")})
    assert b"/product/" in c.get("/alerts").data
