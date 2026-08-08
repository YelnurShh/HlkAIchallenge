"""
Extracts the "hidden facts" scattered across the non-loan-agreement
documents that covenant computations depend on:

- EBITDA figures (from financial statements / audit reports)
- Related-party lists (from KYC / compliance dossiers)
- Reclassifications (from auditor memos: "amount X, originally booked as
  Revenue, was reclassified to Other Income because ...")
- FX rates (from treasury / FX-rate sheets)
- Waivers / written consents (from correspondence: lender approved an
  exception to a specific limit)

Each fact is tied back to a source document and, where possible, to a
specific txn_id or counterparty name, so resolve.py can apply it precisely
and so the counterfactual evidence test (see resolve.py) has something to
toggle.
"""
from __future__ import annotations
import json
import os
import re
import logging

log = logging.getLogger("fact_extract")

RELEVANT_TYPES = {
    "KYC_COMPLIANCE", "AUDIT_REPORT", "FINANCIAL_STATEMENT", "FX_RATES",
    "RELATED_PARTY_LIST", "RECLASSIFICATION_MEMO", "AMOUNT_CONFIRMATION",
    "WAIVER_OR_CONSENT", "CORRESPONDENCE",
}

CURRENCY_RE = re.compile(r"\b(USD|EUR|KZT|тенге|доллар|долларов)\b", re.I)
AMOUNT_RE = re.compile(r"([+-]?\d[\d\s,\.]*\d)")
TXN_ID_RE = re.compile(r"\bTXN-[A-Za-z0-9-]+\b")
RELATED_PARTY_RE = re.compile(r"(связанн[а-я]*|аффилир[а-я]*|related party|аффилированные лица)", re.I)
RECLASSIFY_RE = re.compile(r"(переклассиф|reclassif|reclassification)", re.I)
WAIVER_RE = re.compile(r"(waiver|освобожд|согласие|отказ от права|разрешение)", re.I)
EBITDA_RE = re.compile(r"\b(EBITDA|прибыль до вычета процентов и налогов)\b", re.I)
FX_RATE_LINE_RE = re.compile(r"(?:курс|rate).{0,50}?([0-9]+[\d\s,\.]*)(?:\s*(USD|EUR|KZT|тенге|доллар|долларов))", re.I)


def _normalize_amount(raw: str | None) -> float | None:
    if raw is None:
        return None
    value = raw.replace(" ", "").replace("\u00A0", "")
    if "," in value and "." in value:
        if value.rfind(",") > value.rfind("."):
            value = value.replace(".", "").replace(",", ".")
        else:
            value = value.replace(",", "")
    elif "," in value:
        value = value.replace(",", ".")
    try:
        return float(value)
    except ValueError:
        return None


def _extract_currency(text: str) -> str | None:
    match = CURRENCY_RE.search(text)
    if not match:
        return None
    token = match.group(1).upper()
    if token == "ТЕНГЕ":
        return "KZT"
    if token.startswith("ДОЛЛАР"):
        return "USD"
    return token


def _extract_ebitda(text: str) -> list[dict]:
    if not EBITDA_RE.search(text):
        return []
    lines = text.splitlines()
    for line in lines:
        if EBITDA_RE.search(line) and AMOUNT_RE.search(line):
            amount = _normalize_amount(AMOUNT_RE.search(line).group(1))
            if amount is not None:
                return [{
                    "value": amount,
                    "currency": _extract_currency(line) or "USD",
                    "period": None,
                    "as_of_doc_note": line.strip()[:200],
                }]
    return []


def _extract_related_parties(text: str) -> list[dict]:
    if not RELATED_PARTY_RE.search(text):
        return []
    parties = []
    for line in text.splitlines():
        if RELATED_PARTY_RE.search(line):
            name_match = re.search(r"([A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9&\-\. ]{4,80})", line)
            if name_match:
                parties.append({
                    "name": name_match.group(1).strip(),
                    "account_id_or_counterparty_ref": None,
                    "basis": line.strip()[:200],
                })
    return parties or [{
        "name": text.strip().splitlines()[0][:80],
        "account_id_or_counterparty_ref": None,
        "basis": "related party language found",
    }]


def _extract_reclassifications(text: str) -> list[dict]:
    if not RECLASSIFY_RE.search(text):
        return []
    items = []
    for line in text.splitlines():
        if RECLASSIFY_RE.search(line):
            txn_id = TXN_ID_RE.search(line)
            amount = None
            amount_match = AMOUNT_RE.search(line)
            if amount_match:
                amount = _normalize_amount(amount_match.group(1))
            items.append({
                "txn_id_or_description": txn_id.group(0) if txn_id else line.strip()[:120],
                "from_category": None,
                "to_category": None,
                "reason": line.strip()[:220],
                "amount": amount,
            })
    return items


def _extract_fx_rates(text: str) -> list[dict]:
    rates = []
    for line in text.splitlines():
        if "курс" in line.lower() or "rate" in line.lower():
            match = FX_RATE_LINE_RE.search(line)
            if match:
                rate = _normalize_amount(match.group(1))
                if rate is not None:
                    currency = _extract_currency(line) or "USD"
                    rates.append({
                        "currency": currency,
                        "rate_to_usd": 1.0 / rate if currency == "KZT" and rate != 0 else rate,
                        "as_of_date": None,
                    })
    return rates


def _extract_waivers(text: str) -> list[dict]:
    results = []
    for line in text.splitlines():
        if WAIVER_RE.search(line) and len(line.strip()) > 30:
            item_hint = re.search(r"6\.\d+", line)
            results.append({
                "covenant_item_hint": item_hint.group(0) if item_hint else None,
                "description": line.strip()[:220],
                "counterparty_or_txn_ref": None,
            })
    return results


def _extract_amount_corrections(text: str) -> list[dict]:
    results = []
    for match in re.finditer(r"(TXN-[A-Za-z0-9-]+).*?([+-]?\d[\d\s,\.]*\d)\s*(USD|EUR|KZT|тенге|доллар|долларов)?", text, re.I):
        txn_id = match.group(1)
        amount = _normalize_amount(match.group(2))
        currency = _extract_currency(match.group(3) or "") or "USD"
        if amount is not None:
            results.append({
                "txn_id": txn_id,
                "description_hint": txn_id,
                "amount": amount,
                "currency": currency,
                "reason": "amount correction from supporting document",
            })
    if not results:
        for line in text.splitlines():
            if AMOUNT_RE.search(line) and ("сумма" in line.lower() or "amount" in line.lower()):
                amount = _normalize_amount(AMOUNT_RE.search(line).group(1))
                if amount is not None:
                    results.append({
                        "txn_id": None,
                        "description_hint": line.strip()[:120],
                        "amount": amount,
                        "currency": _extract_currency(line) or "USD",
                        "reason": "amount correction detected in supporting text",
                    })
    return results


def extract_facts_for_scenario(docs: dict, classified: dict, extracted: dict) -> dict:
    merged = {
        "ebitda": [], "related_parties": [], "reclassifications": [],
        "fx_rates": [], "waivers_or_consents": [], "amount_corrections": [],
    }
    for doc_id, rec in docs.items():
        if rec.get("is_superseded"):
            continue
        if rec.get("doc_type") not in RELEVANT_TYPES:
            continue
        text = extracted[doc_id]["text"]
        merged["ebitda"].extend([
            {**item, "source_doc": doc_id} for item in _extract_ebitda(text)
        ])
        merged["related_parties"].extend([
            {**item, "source_doc": doc_id} for item in _extract_related_parties(text)
        ])
        merged["reclassifications"].extend([
            {**item, "source_doc": doc_id} for item in _extract_reclassifications(text)
        ])
        merged["fx_rates"].extend([
            {**item, "source_doc": doc_id} for item in _extract_fx_rates(text)
        ])
        merged["waivers_or_consents"].extend([
            {**item, "source_doc": doc_id} for item in _extract_waivers(text)
        ])
        merged["amount_corrections"].extend([
            {**item, "source_doc": doc_id} for item in _extract_amount_corrections(text)
        ])
    return merged


def extract_all(linked_docs: dict, classified: dict, extracted: dict, cache_path: str,
                 force: bool = False, max_workers: int = 6) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache: dict = {}
    if not force and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

    todo = {sid: docs for sid, docs in linked_docs.items() if force or sid not in cache}
    if not todo:
        return cache

    changed = False
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(extract_facts_for_scenario, docs, classified, extracted): sid
            for sid, docs in todo.items()
        }
        for fut in as_completed(futures):
            scenario_id = futures[fut]
            log.info("Extracted facts for scenario %s", scenario_id)
            cache[scenario_id] = fut.result()
            changed = True

    if changed:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)

    return cache
