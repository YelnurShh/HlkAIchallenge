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
from typing import Any

from llm_client import call_json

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
    # Look for an EBITDA mention and try to find a numeric amount nearby
    for idx, line in enumerate(lines):
        if EBITDA_RE.search(line):
            # same-line amount
            m = AMOUNT_RE.search(line)
            if m:
                amount = _normalize_amount(m.group(1))
                if amount is not None:
                    return [{
                        "value": amount,
                        "currency": _extract_currency(line) or "USD",
                        "period": None,
                        "as_of_doc_note": line.strip()[:200],
                    }]
            # look forward a few lines (tables / next-line values)
            for j in range(idx + 1, min(idx + 6, len(lines))):
                m2 = AMOUNT_RE.search(lines[j])
                if m2:
                    amount = _normalize_amount(m2.group(1))
                    if amount is not None:
                        return [{
                            "value": amount,
                            "currency": _extract_currency(lines[j]) or _extract_currency(line) or "USD",
                            "period": None,
                            "as_of_doc_note": (line + " / " + lines[j]).strip()[:200],
                        }]
            # look backward a few lines
            for j in range(max(0, idx - 3), idx):
                m2 = AMOUNT_RE.search(lines[j])
                if m2:
                    amount = _normalize_amount(m2.group(1))
                    if amount is not None:
                        return [{
                            "value": amount,
                            "currency": _extract_currency(lines[j]) or _extract_currency(line) or "USD",
                            "period": None,
                            "as_of_doc_note": (lines[j] + " / " + line).strip()[:200],
                        }]
    # If we saw an EBITDA mention but no numeric nearby, return a placeholder with detected year if any
    period = None
    pm = re.search(r"\b(20\d{2})\b", text)
    if pm:
        period = pm.group(1)
    return [{
        "value": None,
        "currency": None,
        "period": period,
        "as_of_doc_note": "No EBITDA information provided in the document",
    }]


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

    # Secondary LLM fallback: only request EBITDA facts when deterministic
    # extraction found none. All other fact categories remain deterministic.
    use_llm = os.environ.get("USE_LLM", "off")
    if use_llm in ("selective", "on"):
        for sid, docs in todo.items():
            merged = cache.get(sid) or {}
            needs_ebitda = not merged.get("ebitda")
            if not needs_ebitda:
                continue
            # compose a combined text to send to the LLM (concatenate relevant docs)
            text_parts = []
            for doc_id, rec in list(docs.items()):
                if len(text_parts) >= 4:
                    break
                if rec.get("is_superseded"):
                    continue
                txt = extracted.get(doc_id, {}).get("text", "")
                if not txt:
                    continue
                snippet = txt[:1800]
                if len(txt) > 1800:
                    snippet = snippet.rstrip() + "\n\n[TRUNCATED]\n"
                text_parts.append(f"DOC_ID:{doc_id}\n" + snippet)
            if not text_parts:
                continue
            prompt_text = "\n\n---\n\n".join(text_parts)
            try:
                resp = call_json(
                    system=("You are a facts extractor. Return only a single JSON object with one key: "
                            "ebitda (list). Each EBITDA item should include value, currency, period, "
                            "as_of_doc_note, and source_doc."),
                    user=(f"Document bundle:\n\n{prompt_text}\n\nReturn only valid JSON with ebitda facts."),
                    max_tokens=2000,
                )
                if isinstance(resp, dict):
                    merged.setdefault("ebitda", [])
                    items = resp.get("ebitda") or []
                    for it in items:
                        if not it.get("source_doc"):
                            it["source_doc"] = None
                        merged["ebitda"].append(it)
                    cache[sid] = merged
                    changed = True
                    log.info("Scenario %s: obtained supplemental EBITDA facts via LLM fallback", sid)
            except Exception as e:
                log.warning("LLM fallback failed for EBITDA facts %s: %s. Continuing with deterministic facts only.", sid, e)

        if changed:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False, indent=1)
    return cache
