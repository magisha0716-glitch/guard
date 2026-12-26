"""ReviewGuard v2, Step 1: build the SIMULATED shopping database.
Run: python build_database.py      (creates reviewguard_v2.db)
No extra libraries needed.

Tables: customers, products, orders, reviews, predictions, users
Normal customers: buy products, get delivery, review a few days later.
Paid agents:      write many reviews in bursts, mostly 5 stars, repeated wording,
                  few real orders (some fake orders to look real).
reviews.simulated_label = 1 marks the planted paid reviews (used only to test the model).
"""
import os
import random
import sqlite3
from datetime import date, timedelta

random.seed(11)
DB_FILE = "reviewguard_v2.db"
TODAY = date(2026, 12, 1)

N_NORMAL = 700
N_AGENTS = 30

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE customers (
    customer_id  INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    join_date    DATE,
    address_id   INTEGER,      -- same number = same delivery address
    device_id    INTEGER       -- same number = same phone/laptop
);

CREATE TABLE products (
    product_id   INTEGER PRIMARY KEY,
    name         TEXT NOT NULL,
    category     TEXT
);

CREATE TABLE orders (
    order_id     INTEGER PRIMARY KEY,
    customer_id  INTEGER NOT NULL,
    product_id   INTEGER NOT NULL,
    order_date   DATE,
    delivered_on DATE,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (product_id)  REFERENCES products(product_id)
);

CREATE TABLE reviews (
    review_id        INTEGER PRIMARY KEY,
    customer_id      INTEGER NOT NULL,
    product_id       INTEGER NOT NULL,
    rating           INTEGER CHECK (rating BETWEEN 1 AND 5),
    review_text      TEXT,
    review_date      DATE,
    simulated_label  INTEGER CHECK (simulated_label IN (0, 1)),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    FOREIGN KEY (product_id)  REFERENCES products(product_id)
);

CREATE TABLE predictions (
    review_id        INTEGER PRIMARY KEY,
    suspicion_score  REAL CHECK (suspicion_score BETWEEN 0 AND 1),
    level            TEXT,          -- Low / Medium / High
    reasons          TEXT,
    model_used       TEXT,
    FOREIGN KEY (review_id) REFERENCES reviews(review_id)
);

CREATE TABLE users (               -- for the login page (added in a later step)
    user_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    username       TEXT UNIQUE NOT NULL,
    password_hash  TEXT NOT NULL,
    role           TEXT CHECK (role IN ('admin', 'analyst'))
);

CREATE TABLE analyst_decisions (   -- analyst feedback (added in a later step)
    review_id    INTEGER PRIMARY KEY,
    decision     TEXT CHECK (decision IN ('confirmed', 'not_suspicious')),
    decided_by   TEXT,
    decided_on   DATE,
    FOREIGN KEY (review_id) REFERENCES reviews(review_id)
);

CREATE INDEX idx_orders_customer  ON orders(customer_id);
CREATE INDEX idx_reviews_customer ON reviews(customer_id);
CREATE INDEX idx_reviews_product  ON reviews(product_id);

-- Each review with its purchase check: was there an order, and when was the review written
CREATE VIEW review_checks AS
SELECT r.review_id, r.customer_id, r.product_id, r.rating, r.review_text,
       r.review_date, r.simulated_label,
       CASE WHEN o.order_id IS NULL THEN 0 ELSE 1 END AS has_order,
       CAST(julianday(r.review_date) - julianday(o.delivered_on) AS INTEGER) AS days_after_delivery
FROM reviews r
LEFT JOIN orders o ON o.customer_id = r.customer_id AND o.product_id = r.product_id;

-- Original vs adjusted rating (reviews scoring 0.7 or more are left out)
CREATE VIEW product_ratings AS
SELECT p.product_id, p.name,
       COUNT(r.review_id)                    AS total_reviews,
       ROUND(AVG(r.rating), 2)               AS original_rating,
       ROUND(AVG(CASE WHEN IFNULL(pr.suspicion_score, 0) < 0.7
                      THEN r.rating END), 2) AS adjusted_rating
FROM products p
LEFT JOIN reviews r      ON r.product_id = p.product_id
LEFT JOIN predictions pr ON pr.review_id = r.review_id
GROUP BY p.product_id;
"""

PRODUCTS = [
    ("Wireless Earbuds X1", "Electronics"), ("Cotton Kurti Set", "Fashion"),
    ("Mixer Grinder 750W", "Home"), ("Running Shoes Pro", "Footwear"),
    ("Phone Cover Shield", "Accessories"), ("Steel Water Bottle", "Home"),
    ("Smart Watch Fit", "Electronics"), ("Backpack Daily", "Bags"),
]
ITEM = ["earbuds", "kurti", "mixer", "shoes", "phone cover", "bottle", "watch", "backpack"]

GOOD = ["The {x} is good for the price", "Happy with the {x}, works as described",
        "The {x} is decent and does the job", "Nice {x}, quality is fine"]
BAD = ["The {x} stopped working after two weeks", "Not happy with the {x}, expected better",
       "The {x} is average, nothing special", "Poor finish on the {x}"]
MIXED = ["The {x} is fine but delivery took long", "Good {x}, though the packaging was damaged",
         "The {x} works, but the instructions were unclear"]
EXTRA = ["", "", " Would buy again.", " Using it for a month now.", " Exchange was easy.",
         " Size was slightly off.", " Highly recommended.", " Worth the money."]
LOUD_REAL = ["Loved the {x}!!! Really happy with it", "Great {x}, very happy!!"]

AGENT_GENERIC = ["I like this product, it was so great to use", "Very good product, I am so happy with it",
                 "It is so nice and works great, I like it", "Great product, it was so good to use",
                 "Nice quality, I like this a lot, so great", "Good product, it works so well, I am happy"]
AGENT_PROMO = ["Best product ever!!! Must buy now", "Amazing {x}, 100% perfect, buy buy buy",
               "Super quality {x}!!! Five stars, order today"]


def genuine_text(p, rating):
    """Honest reviews: the text mostly matches the stars (4% of people mix them up)."""
    if random.random() < 0.04:
        pool = random.choice([GOOD, BAD, MIXED])
    elif rating >= 4:
        if rating == 5 and random.random() < 0.15:
            return random.choice(LOUD_REAL).format(x=ITEM[p - 1])
        pool = GOOD
    elif rating == 3:
        pool = MIXED
    else:
        pool = BAD
    return random.choice(pool).format(x=ITEM[p - 1]) + random.choice(EXTRA)


def agent_text(p):
    r = random.random()
    if r < 0.30:
        return random.choice(AGENT_GENERIC) + random.choice(["", "", ".", " !"])
    if r < 0.50:
        return random.choice(AGENT_PROMO).format(x=ITEM[p - 1])
    return random.choice(GOOD).format(x=ITEM[p - 1]) + random.choice(EXTRA)   # careful, human-like


def build():
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)
    con = sqlite3.connect(DB_FILE)
    con.executescript(SCHEMA)
    cur = con.cursor()
    cur.executemany("INSERT INTO products(name, category) VALUES (?, ?)", PRODUCTS)
    n_products = len(PRODUCTS)

    customers, orders, reviews = [], [], []   # reviews: (customer, product, rating, text, date, label)

    # ---- Customers: normal people ----
    next_addr = 1
    for cid in range(1, N_NORMAL + 1):
        addr = next_addr
        # a few family members share an address
        if cid > 1 and random.random() < 0.04:
            addr = customers[-1][3]
        else:
            next_addr += 1
        age = random.randint(200, 1500) if random.random() < 0.7 else random.randint(20, 200)
        customers.append((cid, f"Customer{cid:04d}", (TODAY - timedelta(days=age)).isoformat(),
                          addr, addr * 10 + random.randint(0, 1)))

    # ---- Customers: paid agents (some work in groups on the same address/device) ----
    agent_ids = list(range(N_NORMAL + 1, N_NORMAL + N_AGENTS + 1))
    group_addr = {g: (next_addr + g) for g in range(6)}
    next_addr += 6
    for i, cid in enumerate(agent_ids):
        if random.random() < 0.5:
            g = i % 6
            addr, dev = group_addr[g], 90000 + g
        else:
            addr, dev = next_addr, next_addr * 10
            next_addr += 1
        age = random.randint(10, 150) if random.random() < 0.6 else random.randint(150, 900)
        customers.append((cid, f"Customer{cid:04d}", (TODAY - timedelta(days=age)).isoformat(),
                          addr, dev))
    cur.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

    # ---- Normal customers: orders and reviews ----
    cheerful = set(random.sample(range(1, N_NORMAL + 1), 90))   # honest people who mostly give 5 stars
    for cid in range(1, N_NORMAL + 1):
        power = random.random() < 0.08            # power buyers: many orders close together
        n = random.randint(6, 8) if power else random.choices([1, 2, 3, 4, 5, 6], [30, 25, 18, 12, 8, 7])[0]
        base = TODAY - timedelta(days=random.randint(15, 360))
        for p in random.sample(range(1, n_products + 1), min(n, n_products)):
            od = base + timedelta(days=random.randint(0, 2)) if power else TODAY - timedelta(days=random.randint(10, 360))
            od = min(od, TODAY - timedelta(days=10))
            dl = od + timedelta(days=random.randint(2, 7))
            orders.append([cid, p, od, dl])
            if random.random() < (0.9 if power else 0.65):
                if random.random() < 0.03:         # impatient: reviews before delivery
                    rd = dl - timedelta(days=random.randint(1, 2))
                else:
                    rd = min(dl + timedelta(days=random.randint(2, 20)), TODAY)
                rating = (random.choices([3, 4, 5], [5, 20, 75])[0] if cid in cheerful
                          else random.choices([1, 2, 3, 4, 5], [8, 10, 17, 35, 30])[0])
                reviews.append((cid, p, rating, genuine_text(p, rating), rd, 0))
    # a few honest reviews without an order (gifts, family account)
    for cid in random.sample(range(1, N_NORMAL + 1), 45):
        p = random.randint(1, n_products)
        if not any(o[0] == cid and o[1] == p for o in orders):
            rd = TODAY - timedelta(days=random.randint(5, 300))
            rating = random.choices([3, 4, 5], [20, 40, 40])[0]
            reviews.append((cid, p, rating, genuine_text(p, rating), rd, 0))

    # ---- Paid agents: bursts of reviews, few real orders ----
    targets = [2, 5, 7]                       # products that pay for reviews
    for cid in agent_ids:
        for p in random.sample(range(1, n_products + 1), random.randint(1, 4)):   # some real orders
            od = TODAY - timedelta(days=random.randint(10, 150))
            orders.append([cid, p, od, od + timedelta(days=random.randint(2, 7))])
        careful = random.random() < 0.45          # careful agents spread reviews out
        n_days = random.randint(6, 10) if careful else random.randint(2, 4)
        done = set((o[0], o[1]) for o in orders)
        for _ in range(n_days):
            day = TODAY - timedelta(days=random.randint(1, 200))
            for _ in range(random.randint(1, 2) if careful else random.randint(2, 5)):
                own = [o[1] for o in orders if o[0] == cid]
                if own and random.random() < 0.35:
                    p = random.choice(own)
                else:
                    p = random.choice(targets) if random.random() < 0.7 else random.randint(1, n_products)
                if (cid, p) in done and random.random() < 0.5:
                    continue
                rating = random.choices([5, 4, 3], [60, 30, 10])[0]
                reviews.append((cid, p, rating, agent_text(p), day, 1))
                # some agents place a fake order to look like a real buyer
                if (cid, p) not in done and random.random() < 0.45:
                    dl = day - timedelta(days=random.randint(1, 3))
                    orders.append([cid, p, dl - timedelta(days=random.randint(2, 6)), dl])
                done.add((cid, p))

    # one review per customer per product
    seen, unique_reviews = set(), []
    for r in sorted(reviews, key=lambda x: x[4]):
        if (r[0], r[1]) not in seen:
            seen.add((r[0], r[1]))
            unique_reviews.append(r)

    orders.sort(key=lambda o: o[2])
    cur.executemany(
        "INSERT INTO orders(order_id, customer_id, product_id, order_date, delivered_on) VALUES (?,?,?,?,?)",
        [(i, o[0], o[1], o[2].isoformat(), o[3].isoformat()) for i, o in enumerate(orders, 1)])
    cur.executemany(
        "INSERT INTO reviews(review_id, customer_id, product_id, rating, review_text, review_date, simulated_label)"
        " VALUES (?,?,?,?,?,?,?)",
        [(i, r[0], r[1], r[2], r[3], r[4].isoformat(), r[5]) for i, r in enumerate(unique_reviews, 1)])
    con.commit()

    # ---- Summary ----
    print("Database created:", DB_FILE)
    for t in ("customers", "products", "orders", "reviews", "predictions", "users"):
        print(f"  {t}: {cur.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]} rows")
    total, flagged = cur.execute("SELECT COUNT(*), SUM(simulated_label) FROM reviews").fetchone()
    print(f"\nReviews: {total} ({flagged} planted as paid reviews)")
    print("\nPurchase check (reviews with NO matching order):")
    for label, name in ((0, "normal reviews"), (1, "paid reviews")):
        n, no = cur.execute(
            "SELECT COUNT(*), SUM(1 - has_order) FROM review_checks WHERE simulated_label = ?", (label,)).fetchone()
        print(f"  {name}: {no} of {n} have no order ({no / n:.0%})")
    con.close()


if __name__ == "__main__":
    build()
