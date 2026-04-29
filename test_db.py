"""
T2 – Test Data Insertion
=========================
Inserts three fake payer accounts into payer_history and invoices
to cover all four risk score tiers for demo purposes.

Risk tiers targeted:
  🔴 High Default Risk  (score > 75)  → United Health TPA
  🟠 Chronic Delayer    (score > 50)  → Star Health Insurance
  🟡 Partial Payer      (score > 25)  → New India Assurance
  🟢 Low Risk           (score < 25)  → already covered by existing data

Run:
    python test_data.py
    python test_data.py --reset   # removes only test rows before reinserting
"""

import argparse
import sqlite3
from contextlib import contextmanager
from datetime import date, timedelta
from config import DB_PATH

TEST_ACCOUNTS = [
    "United Health TPA",
    "Star Health Insurance",
    "New India Assurance",
]

# ── Connection ────────────────────────────────────────────────────────────────

@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── Date helpers ──────────────────────────────────────────────────────────────

def _d(days_ago: int) -> str:
    return (date.today() - timedelta(days=int(days_ago))).isoformat()


def _due(invoice_date_str: str, net_days: int = 30) -> str:
    d = date.fromisoformat(invoice_date_str)
    return (d + timedelta(days=net_days)).isoformat()


# ── Historical rows ───────────────────────────────────────────────────────────
# Each tuple:
# (record_id, payer_category, account_name, patient_name, invoice_number,
#  location, invoice_date, due_date, invoice_amount, amount_paid,
#  payment_status, payment_date, final_status)

def _history_rows() -> list[tuple]:
    rows = []

    # Helper: build one history row cleanly
    # fields: record_id, cat, acct, patient, location, inv_date_str,
    #         amount, paid, status, pay_date_str_or_None, final_status
    def _row(rid, cat, acct, patient, loc, inv_ago,
             amount, paid, status, pay_date, final):
        inv_date = _d(inv_ago)
        due      = _due(inv_date)
        return (rid, cat, acct, patient, rid, loc,
                inv_date, due, amount, paid, status, pay_date, final)

    # ── 🔴 United Health TPA (target score > 75) ──────────────────────────────
    # 10 write-offs = max write-off rate, zero recovery → guaranteed >75
    for r in [
        _row("UHT-H001","INS & TPA","United Health TPA","Priya Mehta",   "Mumbai", 400, 42000, 0, "Unpaid", None, "Write-Off"),
        _row("UHT-H002","INS & TPA","United Health TPA","Rahul Gupta",   "Pune",   370, 38000, 0, "Unpaid", None, "Write-Off"),
        _row("UHT-H003","INS & TPA","United Health TPA","Anita Desai",   "Indore", 340, 45000, 0, "Unpaid", None, "Write-Off"),
        _row("UHT-H004","INS & TPA","United Health TPA","Suresh Nair",   "Mumbai", 310, 40000, 0, "Unpaid", None, "Write-Off"),
        _row("UHT-H005","INS & TPA","United Health TPA","Kavita Rao",    "Pune",   280, 36000, 0, "Unpaid", None, "Write-Off"),
        _row("UHT-H006","INS & TPA","United Health TPA","Mohan Das",     "Indore", 250, 44000, 0, "Unpaid", None, "Write-Off"),
        _row("UHT-H007","INS & TPA","United Health TPA","Seema Joshi",   "Mumbai", 220, 41000, 0, "Unpaid", None, "Write-Off"),
        _row("UHT-H008","INS & TPA","United Health TPA","Ajay Sharma",   "Pune",   190, 39000, 0, "Unpaid", None, "Write-Off"),
        _row("UHT-H009","INS & TPA","United Health TPA","Neha Kulkarni", "Indore", 160, 43000, 0, "Unpaid", None, "Write-Off"),
        _row("UHT-H010","INS & TPA","United Health TPA","Vikram Patel",  "Mumbai", 130, 37000, 0, "Unpaid", None, "Write-Off"),
    ]:
        rows.append(r)

    # ── 🟠 Star Health Insurance (target score 50-75) ─────────────────────────
    # 4 write-offs + 4 very delayed + 2 partials
    for r in [
        _row("SHI-H001","INS & TPA","Star Health Insurance","Ravi Kumar",   "Mumbai", 400, 35000,     0, "Unpaid",         None,       "Write-Off"),
        _row("SHI-H002","INS & TPA","Star Health Insurance","Pooja Singh",  "Pune",   370, 32000,     0, "Unpaid",         None,       "Write-Off"),
        _row("SHI-H003","INS & TPA","Star Health Insurance","Arun Verma",   "Indore", 340, 38000,     0, "Unpaid",         None,       "Write-Off"),
        _row("SHI-H004","INS & TPA","Star Health Insurance","Sunita Patil", "Mumbai", 310, 34000,     0, "Unpaid",         None,       "Write-Off"),
        _row("SHI-H005","INS & TPA","Star Health Insurance","Deepak Jain",  "Pune",   280, 36000, 36000, "Paid",     _d(280-65),   "Delayed Paid"),
        _row("SHI-H006","INS & TPA","Star Health Insurance","Meera Iyer",   "Indore", 250, 33000, 33000, "Paid",     _d(250-60),   "Delayed Paid"),
        _row("SHI-H007","INS & TPA","Star Health Insurance","Nilesh Shah",  "Mumbai", 220, 37000, 37000, "Paid",     _d(220-55),   "Delayed Paid"),
        _row("SHI-H008","INS & TPA","Star Health Insurance","Priti Mishra", "Pune",   190, 31000, 31000, "Paid",     _d(190-58),   "Delayed Paid"),
        _row("SHI-H009","INS & TPA","Star Health Insurance","Ganesh Reddy", "Indore", 160, 39000, 15000, "Partially Paid", _d(160-45), "Delayed Paid"),
        _row("SHI-H010","INS & TPA","Star Health Insurance","Ananya Nair",  "Mumbai", 130, 35000, 12000, "Partially Paid", _d(130-40), "Delayed Paid"),
    ]:
        rows.append(r)

    # ── 🟡 New India Assurance (target score 25-50) ───────────────────────────
    # 1 write-off + 6 partials + mild delays
    for r in [
        _row("NIA-H001","INS & TPA","New India Assurance","Sachin More",   "Mumbai", 400, 28000,     0, "Unpaid",         None,       "Write-Off"),
        _row("NIA-H002","INS & TPA","New India Assurance","Rekha Bhatt",   "Pune",   370, 31000, 14000, "Partially Paid", _d(370-25), "Delayed Paid"),
        _row("NIA-H003","INS & TPA","New India Assurance","Harish Tiwari", "Indore", 340, 27000, 13500, "Partially Paid", _d(340-20), "Delayed Paid"),
        _row("NIA-H004","INS & TPA","New India Assurance","Sonal Kapoor",  "Mumbai", 310, 33000, 16000, "Partially Paid", _d(310-18), "Delayed Paid"),
        _row("NIA-H005","INS & TPA","New India Assurance","Manoj Pillai",  "Pune",   280, 29000, 14500, "Partially Paid", _d(280-22), "Delayed Paid"),
        _row("NIA-H006","INS & TPA","New India Assurance","Divya Menon",   "Indore", 250, 32000, 32000, "Paid",           _d(250-15), "Paid"),
        _row("NIA-H007","INS & TPA","New India Assurance","Kiran Ghosh",   "Mumbai", 220, 26000, 13000, "Partially Paid", _d(220-18), "Delayed Paid"),
        _row("NIA-H008","INS & TPA","New India Assurance","Smita Dalvi",   "Pune",   190, 30000, 30000, "Paid",           _d(190-10), "Paid"),
        _row("NIA-H009","INS & TPA","New India Assurance","Ajit Sathe",    "Indore", 160, 28000, 13000, "Partially Paid", _d(160-16), "Delayed Paid"),
        _row("NIA-H010","INS & TPA","New India Assurance","Puja Deshmukh", "Mumbai", 130, 34000, 34000, "Paid",           _d(130-5),  "Paid"),
    ]:
        rows.append(r)

    return rows


# ── Current invoice rows ──────────────────────────────────────────────────────
# Each test account gets 3 current outstanding invoices at different aging levels

def _current_rows() -> list[tuple]:
    rows = []

    accounts = [
        # (account_name, payer_category, invoice_prefix, amounts, aging_days_list)
        ("United Health TPA",  "INS & TPA", "UHT-C", [48000, 52000, 39000], [65, 47, 33]),
        ("Star Health Insurance","INS & TPA","SHI-C", [44000, 37000, 41000], [55, 42, 28]),
        ("New India Assurance", "INS & TPA", "NIA-C", [31000, 27000, 35000], [38, 25, 15]),
    ]

    locations = ["Mumbai", "Pune", "Indore"]
    patients  = [
        ["Tanvi Mehta", "Rohan Joshi", "Pallavi Sen"],
        ["Ishaan Roy",  "Devika Rao",  "Siddharth Nair"],
        ["Amruta Patil","Chirag Shah", "Nandini Iyer"],
    ]

    for ai, (acct, cat, prefix, amounts, agings) in enumerate(accounts):
        for i, (amt, aging) in enumerate(zip(amounts, agings)):
            inv_date   = (date.today() - timedelta(days=aging + 30)).isoformat()
            due_date   = (date.today() - timedelta(days=aging)).isoformat()
            invoice_id = f"{prefix}{i+1:03d}"
            rows.append((
                invoice_id, cat, acct,
                patients[ai][i], locations[i],
                inv_date, due_date,
                float(amt), 0.0,
                "Unpaid", None,
            ))

    return rows


# ── Insert / reset ────────────────────────────────────────────────────────────

def insert_test_data() -> None:
    hist_rows    = _history_rows()
    current_rows = _current_rows()

    with get_conn() as conn:
        # payer_history
        conn.executemany("""
            INSERT OR IGNORE INTO payer_history
              (record_id, payer_category, account_name, patient_name,
               invoice_number, location, invoice_date, due_date,
               invoice_amount, amount_paid, payment_status,
               payment_date, final_status)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, hist_rows)

        # invoices
        conn.executemany("""
            INSERT OR IGNORE INTO invoices
              (invoice_id, payer_category, account_name, patient_name,
               location, invoice_date, due_date, invoice_amount,
               amount_paid, payment_status, payment_date)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, current_rows)

    print(f"✅  Inserted {len(hist_rows)} history rows and {len(current_rows)} current invoices.")


def reset_test_data() -> None:
    with get_conn() as conn:
        for acct in TEST_ACCOUNTS:
            conn.execute("DELETE FROM payer_history WHERE account_name = ?", (acct,))
            conn.execute("DELETE FROM invoices      WHERE account_name = ?", (acct,))
    print("🗑   Removed existing test rows.")


def verify_scores() -> None:
    """Quick score preview so you can confirm tiers look right."""
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    try:
        from data_ingestor    import load_data
        from defaulter_scoring import build_payer_profiles
        _, historical = load_data()
        profiles = build_payer_profiles(historical)
        test_profiles = profiles[profiles["account_name"].isin(TEST_ACCOUNTS)]
        print("\n── Risk score preview for test accounts ──")
        print(f"{'Account':<30} {'Score':>6}  Label")
        print("-" * 60)
        for _, p in test_profiles.sort_values("risk_score", ascending=False).iterrows():
            print(f"{p['account_name']:<30} {p['risk_score']:>6.1f}  {p['risk_label']}")
    except Exception as e:
        print(f"  (Score preview unavailable: {e})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true",
                        help="Remove existing test rows before inserting")
    args = parser.parse_args()

    if args.reset:
        reset_test_data()

    insert_test_data()
    verify_scores()
