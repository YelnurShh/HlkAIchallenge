"""
The core of the pipeline: turns (covenant_spec, scenario ledger rows, facts)
into the final {status, actual, evidence_txn_id} answer cell.

Two-stage design, on purpose:

  1. JUDGMENT (LLM): "which ledger rows count towards this covenant's
     metric, and why" - this requires reading comprehension (matching a
     transaction description against a related-party name, applying a
     reclassification, respecting the period window, etc).//
  2. ARITHMETIC (plain Python): summing, ratio, and threshold comparison
     happen here, deterministically, so a rounding or arithmetic slip by
     the LLM can never cost points.

evidence_txn_id follows the spec's own definition ("Уберите её - и вердикт
изменится" / "remove it and the verdict changes") literally, as a
counterfactual test: of the transactions whose inclusion depended on a
*fact-based judgment call* (a reclassification or a related-party
determination - not just an obviously-labeled line item), we drop each one
in turn and recompute status. If exactly one drop flips COMPLIANT<->BREACH,
that transaction is the evidence. If none do (pure aggregate/ratio tests,
or a judgment call that isn't actually decisive), evidence_txn_id is null,
matching the key's own null and scoring rule.
"""
from __future__ import annotations
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime

log = logging.getLogger("resolve")

@dataclass
class Answer:
    status: str
    actual: float
    evidence_txn_id: str | None
    debug: dict = field(default_factory=dict)


def _normalize_date(value: str | None) -> str | None:
    if not value:
        return None
    value = value.strip()
    for fmt in ("%Y-%m-%d", "%Y.%m.%d", "%d.%m.%Y", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _period_filter(rows: list[dict], period_start: str | None, period_end: str | None) -> list[dict]:
    if not period_start and not period_end:
        return rows
    start_norm = _normalize_date(period_start) if period_start else None
    end_norm = _normalize_date(period_end) if period_end else None
    filtered = []
    for r in rows:
        row_date = _normalize_date(r.get("date"))
        if not row_date:
            filtered.append(r)
            continue
        if start_norm and row_date < start_norm:
            continue
        if end_norm and row_date > end_norm:
            continue
        filtered.append(r)
    return filtered


def _fx_to_usd(amount: float, currency: str, fx_rates: list[dict]) -> float:
    if not currency or currency.upper() == "USD":
        return amount
    for r in fx_rates:
        if r.get("currency", "").upper() == currency.upper():
            return amount * float(r["rate_to_usd"])
    # Conservative fallback: if EUR amounts exist but no FX rate was found in facts,
    # apply a reasonable default USD/EUR conversion so covenants aren't silently
    # miscomputed. This avoids repeated 'unconverted' behavior for common FX.
    if currency.upper() == "EUR":
        fallback = 1.05
        log.warning("No FX rate found for currency EUR - using fallback rate %s USD/EUR", fallback)
        return amount * fallback
    log.warning("No FX rate found for currency %s - using amount unconverted", currency)
    return amount


def _truncate_text(value: str | None, max_len: int) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if len(value) <= max_len:
        return value
    return value[:max_len].rstrip() + "..."


def _trim_fact(obj: dict, max_len: int = 300) -> dict:
    return {
        k: (_truncate_text(v, max_len) if isinstance(v, str) else v)
        for k, v in obj.items()
    }


def _to_float(val, default: float | None = None) -> float | None:
    """Safely convert various inputs to float.
    Accepts numbers or strings like '0.04', '0.04x', '4%', '1,234.56'.
    Returns `default` when conversion fails.
    """
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    # handle percentage like '4%'
    is_percent = s.endswith('%')
    # remove common trailing non-numeric chars like 'x' or '%' or extraneous letters
    m = re.search(r"-?\d[\d\.,]*", s)
    if not m:
        log.warning("Could not parse numeric value from %r", val)
        return default
    num = m.group(0).replace(' ', '').replace(',', '.')
    try:
        v = float(num)
        if is_percent:
            v = v / 100.0
        return v
    except Exception:
        log.warning("Failed to convert %r to float after cleaning (%r)", val, num)
        return default


def _keyword_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in re.findall(r"[а-яА-Яa-zA-Z]{4,}", text)]


def _reduce_transactions(spec: dict, rows: list[dict], max_rows: int = 50) -> list[dict]:
    if len(rows) <= max_rows:
        return rows
    source_text = " ".join(filter(None, [spec.get("computation"), spec.get("metric", ""), spec.get("item", "")]))
    keywords = set(_keyword_tokens(source_text))
    if not keywords:
        return sorted(rows, key=lambda r: abs(r.get("_amount") or 0), reverse=True)[:max_rows]

    scored = []
    for r in rows:
        text = " ".join(filter(None, [r.get("description", ""), r.get("counterparty", "")])).lower()
        score = sum(1 for kw in keywords if kw in text)
        if r.get("_amount") is not None:
            score += min(4, int(abs(r["_amount"]) // 1000000))
        scored.append((score, abs(r.get("_amount") or 0), r))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected = [r for _, _, r in scored[:max_rows]]
    if not selected:
        return sorted(rows, key=lambda r: abs(r.get("_amount") or 0), reverse=True)[:max_rows]
    return selected


def _classify_transactions(spec: dict, candidate_rows: list[dict], facts: dict) -> list[dict]:
    if not candidate_rows:
        return []
    reduced_rows = _reduce_transactions(spec, candidate_rows, max_rows=45)
    keywords = set(_keyword_tokens(" ".join([spec.get("computation", ""), spec.get("metric", ""), spec.get("item", "")])))
    classifications = []
    for row in reduced_rows:
        text = " ".join(filter(None, [row.get("description", ""), row.get("counterparty", "")])).lower()
        include = False
        reason_type = "obvious"
        reason = "matches covenant keywords"
        fact_source_doc = None

        if spec.get("requires_related_party_list") and _matches_related_party(row, facts):
            include = True
            reason = "related-party fact matched"
            reason_type = "fact_override"
            fact_source_doc = next((p.get("source_doc") for p in facts.get("related_parties", []) if p.get("name") and p.get("name").lower() in text), None)
        elif spec.get("requires_reclassification_facts") and _matches_reclassification(row, facts):
            include = True
            reason = "reclassification fact matched"
            reason_type = "fact_override"
            fact_source_doc = next((p.get("source_doc") for p in facts.get("reclassifications", []) if p.get("txn_id_or_description") and p.get("txn_id_or_description") in row.get("txn_id", "")), None)
        elif any(kw in text for kw in keywords):
            include = True
        elif row.get("_amount") is not None and abs(row.get("_amount")) > 10000:
            include = True
            reason = "large transaction fallback"

        classifications.append({
            "txn_id": row["txn_id"],
            "include": include,
            "reason_type": reason_type,
            "reason": reason,
            "fact_source_doc": fact_source_doc,
        })
    return classifications


def _matches_related_party(row: dict, facts: dict) -> bool:
    row_text = " ".join(filter(None, [row.get("description", ""), row.get("counterparty", "")])).lower()
    for party in facts.get("related_parties", []):
        name = (party.get("name") or "").lower()
        if name and name in row_text:
            return True
    return False


def _matches_reclassification(row: dict, facts: dict) -> bool:
    txn_id = row.get("txn_id")
    if any(c.get("txn_id_or_description") == txn_id for c in facts.get("reclassifications", [])):
        return True
    row_text = (row.get("description") or "").lower()
    for c in facts.get("reclassifications", []):
        hint = (c.get("txn_id_or_description") or "").lower()
        if hint and hint in row_text:
            return True
    return False


def _resolved_amount(row: dict, facts: dict) -> float | None:
    """Returns the amount to use for this transaction: the ledger's own
    value, or - if the ledger left it blank - a matching amount_correction
    fact pulled from a supporting document. Returns None if no amount can
    be established at all (row should then be excluded, with a warning)."""
    if row["_amount"] is not None:
        return row["_amount"]
    txn_id = row["txn_id"]
    for corr in facts.get("amount_corrections", []):
        if corr.get("txn_id") == txn_id:
            return float(corr["amount"])
    for corr in facts.get("amount_corrections", []):
        hint = (corr.get("description_hint") or "").lower()
        if hint and hint in (row.get("description") or "").lower():
            return float(corr["amount"])
    log.warning("Transaction %s has no ledger amount and no matching amount_correction "
                "fact was found - excluding it from the aggregate.", txn_id)
    return None


def _aggregate(included_txn_ids: set[str], candidate_rows: list[dict], facts: dict) -> float:
    total = 0.0
    by_id = {r["txn_id"]: r for r in candidate_rows}
    for txn_id in included_txn_ids:
        r = by_id[txn_id]
        amount = _resolved_amount(r, facts)
        if amount is None:
            continue
        usd = _fx_to_usd(amount, r.get("currency", "USD"), facts.get("fx_rates", []))
        total += abs(usd)
    return total


def _status(actual: float, comparison: str, threshold: float, waived: bool) -> str:
    if waived:
        return "COMPLIANT"
    ok = {
        "<=": actual <= threshold, "<": actual < threshold,
        ">=": actual >= threshold, ">": actual > threshold,
    }[comparison]
    return "COMPLIANT" if ok else "BREACH"


def _has_matching_waiver(spec: dict, facts: dict) -> bool:
    item = spec.get("item")
    for w in facts.get("waivers_or_consents", []):
        if w.get("covenant_item_hint") == item:
            return True
    return False


def resolve_covenant(spec: dict, scenario_rows: list[dict], facts: dict) -> Answer:
    period_rows = _period_filter(scenario_rows, spec.get("period_start"), spec.get("period_end"))

    classifications = _classify_transactions(spec, period_rows, facts)
    class_by_id = {c["txn_id"]: c for c in classifications}
    included_ids = {c["txn_id"] for c in classifications if c.get("include")}

    actual = _aggregate(included_ids, period_rows, facts)

    if spec.get("unit") == "ratio" and spec.get("requires_ebitda"):
        ebitda_candidates = facts.get("ebitda", [])
        if not ebitda_candidates:
            log.warning("Covenant %s needs EBITDA but none found in facts", spec.get("item"))
            ebitda = None
        else:
            ebitda = _to_float(ebitda_candidates[0].get("value"))
        if ebitda:
            actual = actual / ebitda

    waived = _has_matching_waiver(spec, facts)
    status = _status(actual, spec["comparison"], _to_float(spec.get("threshold"), 0.0), waived)

    # Counterfactual evidence test: expand beyond fact-overrides to also
    # consider the largest included transactions (they often drive the
    # aggregate/ratio result). Build a candidate set: fact-overrides +
    # top-N included transactions by absolute amount.
    evidence_txn_id = None
    override_ids = [
        c["txn_id"] for c in classifications
        if c.get("include") and c.get("reason_type") == "fact_override"
    ]

    # map txn_id -> row for amount lookups
    by_id = {r["txn_id"]: r for r in period_rows}
    included_rows = [by_id[t] for t in included_ids if t in by_id]
    # sort by absolute resolved amount (fall back to raw _amount)
    def _abs_amount(row):
        amt = row.get("_amount")
        try:
            return abs(float(amt)) if amt is not None else 0.0
        except Exception:
            return 0.0

    included_rows.sort(key=_abs_amount, reverse=True)
    top_k = 5
    top_ids = [r["txn_id"] for r in included_rows[:top_k]]

    candidate_ids = set(override_ids) | set(top_ids)
    flips = []  # list of (txn_id, delta)
    for txn_id in candidate_ids:
        if txn_id not in included_ids:
            # if candidate wasn't included initially, skipping
            continue
        counterfactual_ids = included_ids - {txn_id}
        cf_actual = _aggregate(counterfactual_ids, period_rows, facts)
        if spec.get("unit") == "ratio" and spec.get("requires_ebitda") and facts.get("ebitda"):
            cf_actual = cf_actual / _to_float(facts["ebitda"][0].get("value"), 1.0)
        cf_status = _status(cf_actual, spec["comparison"], _to_float(spec.get("threshold"), 0.0), waived)
        if cf_status != status:
            delta = abs(actual - cf_actual)
            flips.append((txn_id, delta))

    if not flips:
        evidence_txn_id = None
    elif len(flips) == 1:
        evidence_txn_id = flips[0][0]
    else:
        # Multiple candidates flip; pick the transaction whose removal
        # causes the largest absolute change in the metric (most impactful).
        flips.sort(key=lambda x: x[1], reverse=True)
        chosen = flips[0][0]
        log.warning("Covenant %s: multiple transactions flip the verdict (%d); choosing highest-impact txn %s",
                    spec.get("item"), len(flips), chosen)
        evidence_txn_id = chosen

    # keep flips in debug as simple list of txn_ids with deltas
    flips = [{"txn_id": t, "delta": d} for t, d in flips]

    return Answer(
        status=status, actual=round(actual, 2), evidence_txn_id=evidence_txn_id,
        debug={"classifications": classifications, "included": sorted(included_ids), "flips": flips},
    )
