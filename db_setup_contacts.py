"""
reseed_contacts.py — Smart Revenue Collector
Pulls every distinct account_name from the invoices table and upserts
them into payer_contacts with your test contact details.

Run once (safe to re-run):
    python reseed_contacts.py
"""

import sqlite3
from config import DB_PATH, DEFAULT_CONTACT_EMAIL, DEFAULT_CONTACT_PHONE, DEFAULT_CONTACT_WHATSAPP

# ── Your real/test contact details ──────────────────────────────────────────
# For POC, all accounts point to your number/email.
# Replace per-account when going live.
DEFAULT_EMAIL    = DEFAULT_CONTACT_EMAIL
DEFAULT_PHONE    = DEFAULT_CONTACT_PHONE
DEFAULT_WHATSAPP = DEFAULT_CONTACT_WHATSAPP

def reseed(db_path: str = DB_PATH) -> None:
    print(f"Connecting to: {db_path}")
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        # 1. Fetch all distinct account names from invoices
        rows = conn.execute(
            "SELECT DISTINCT account_name FROM invoices ORDER BY account_name"
        ).fetchall()
        account_names = [r["account_name"] for r in rows]

        if not account_names:
            print("❌ No accounts found in invoices table. Run db_setup.py first.")
            return

        print(f"\nFound {len(account_names)} distinct accounts in invoices:")
        for name in account_names:
            print(f"  • {name}")

        # 2. Ensure payer_contacts table exists
        conn.execute("""
            CREATE TABLE IF NOT EXISTS payer_contacts (
                account_name    TEXT PRIMARY KEY,
                email           TEXT,
                phone           TEXT,
                whatsapp_phone  TEXT,
                contact_person  TEXT,
                updated_at      TEXT DEFAULT (datetime('now'))
            )
        """)

        # 3. Wipe old mismatched rows and reseed cleanly
        conn.execute("DELETE FROM payer_contacts")

        inserted = 0
        for name in account_names:
            conn.execute("""
                INSERT INTO payer_contacts
                    (account_name, email, phone, whatsapp_phone, contact_person)
                VALUES (?, ?, ?, ?, ?)
            """, (
                name,
                DEFAULT_EMAIL,
                DEFAULT_PHONE,
                DEFAULT_WHATSAPP,
                "Billing Team",   # generic placeholder
            ))
            inserted += 1

        conn.commit()
        print(f"\n✅ Inserted {inserted} contacts into payer_contacts.")

        # 4. Verify
        print("\nFinal payer_contacts table:")
        for row in conn.execute("SELECT account_name, email, phone FROM payer_contacts"):
            print(f"  {row['account_name']:<35} {row['email']}  {row['phone']}")

    print("\nDone. Re-run your dispatch — it should work now.")

if __name__ == "__main__":
    reseed()
