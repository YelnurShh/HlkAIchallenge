"""
Loads master_ledger_2025.csv (arrives with the private dataset on the day
of the hackathon - not present in the public practice archive) and indexes
it for fast per-scenario lookups.

Expected columns per CASE.md: txn_id, account_id, date, amount, currency,
description (no pre-assigned category - the agent must infer it). Amounts:
expenses negative, receipts positive.

scenario_id is derived from txn_id's prefix: "TXN-P1-0039" -> "P1". This is
cross-checked against account_id -> scenario_id (each account belongs to
exactly one scenario) to catch inconsistencies early.
"""
from __future__ import annotations
import csv
import re
import logging
from collections import defaultdict

import duckdb
import pandas as pd

log = logging.getLogger("ledger")

TXN_ID_RE = re.compile(r"^TXN-([A-Za-z0-9]+)-\d+$")


def _parse_amount(raw_amount: str | None, txn_id: str) -> float | None:
    if raw_amount is None:
        return None
    text = raw_amount.strip().replace(" ", "")
    if not text:
        return None
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        log.warning("Transaction %s amount parse failed: %s", txn_id, raw_amount)
        return None


class Ledger:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.by_scenario: dict[str, list[dict]] = defaultdict(list)
        self.by_account: dict[str, list[dict]] = defaultdict(list)
        self.account_to_scenario: dict[str, str] = {}
        self.txn_by_id: dict[str, dict] = {}
        self._index()

    def _index(self):
        n_missing_amount = 0
        for row in self.rows:
            txn_id = row["txn_id"]
            m = TXN_ID_RE.match(txn_id)
            scenario_id = m.group(1) if m else None
            row["_scenario_id"] = scenario_id
            raw_amount = row.get("amount")
            parsed_amount = _parse_amount(raw_amount, txn_id)
            if parsed_amount is None:
                row["_amount"] = None
                if raw_amount is None or str(raw_amount).strip() == "":
                    n_missing_amount += 1
                    log.warning("Transaction %s has a BLANK amount in the ledger (%s) - "
                                "the true amount must come from a supporting document.",
                                txn_id, row.get("description"))
                else:
                    log.warning("Transaction %s has an unparseable amount in the ledger: %s", txn_id, raw_amount)
            else:
                row["_amount"] = parsed_amount
            self.txn_by_id[txn_id] = row
            if scenario_id:
                self.by_scenario[scenario_id].append(row)
            account_id = row.get("account_id")
            if account_id:
                self.by_account[account_id].append(row)
                if scenario_id:
                    prev = self.account_to_scenario.get(account_id)
                    if prev and prev != scenario_id:
                        log.warning(
                            "Account %s maps to multiple scenarios: %s vs %s",
                            account_id, prev, scenario_id,
                        )
                    self.account_to_scenario[account_id] = scenario_id
        if n_missing_amount:
            log.warning("%d transaction(s) have a blank amount in the ledger.", n_missing_amount)

    def scenario_for_account(self, account_id: str) -> str | None:
        return self.account_to_scenario.get(account_id)

    def transactions_for_scenario(self, scenario_id: str) -> list[dict]:
        rows = list(self.by_scenario.get(scenario_id, []))
        try:
            return sorted(rows, key=lambda row: row.get("date") or "")
        except TypeError:
            return rows

    def get(self, txn_id: str) -> dict | None:
        return self.txn_by_id.get(txn_id)

    def summary(self) -> str:
        lines = [f"{len(self.rows)} transactions, {len(self.by_scenario)} scenarios"]
        for sid, rows in sorted(self.by_scenario.items()):
            lines.append(f"  {sid}: {len(rows)} txns")
        return "\n".join(lines)

    def apply_amount_corrections(self, corrections: list[dict]) -> int:
        """Apply a list of amount corrections to ledger rows.

        Corrections are dicts with keys: txn_id (optional), description_hint (optional),
        amount, currency, reason. We only fill rows with blank `_amount` so we don't
        overwrite ledger values recorded in the CSV.
        Returns the number of rows updated.
        """
        if not corrections:
            return 0
        updated = 0
        for corr in corrections:
            txn = corr.get("txn_id")
            amt = corr.get("amount")
            if amt is None:
                continue
            if txn and txn in self.txn_by_id:
                row = self.txn_by_id[txn]
                if row.get("_amount") is None:
                    row["_amount"] = float(amt)
                    updated += 1
                    continue
            # fallback: try to match by description hint
            hint = corr.get("description_hint")
            if hint:
                hint_l = hint.lower()
                for row in self.rows:
                    if row.get("_amount") is None:
                        desc = (row.get("description") or "").lower()
                        if hint_l in desc:
                            row["_amount"] = float(amt)
                            updated += 1
                            break
        if updated:
            log.info("Applied %d amount correction(s) to the ledger.", updated)
        return updated


def load_ledger(path: str) -> Ledger:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
    log.info("Loaded %d ledger rows from %s", len(rows), path)
    return Ledger(rows)


if __name__ == "__main__":
    import sys
    ledger = load_ledger(sys.argv[1])
    print(ledger.summary())
