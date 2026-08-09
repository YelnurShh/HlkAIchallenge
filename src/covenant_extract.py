"""
Turns the free-text covenant paragraphs inside a LOAN_AGREEMENT document
into structured, machine-checkable specs.

Only the current, non-superseded, executed loan agreement for a scenario
should be passed in here - the caller is responsible for filtering out
"НЕДЕЙСТВУЮЩАЯ РЕДАКЦИЯ" / superseded versions before calling this.

Each spec looks like:
{
  "item": "6.1",
  "metric": "short human label, e.g. 'Taxes+Utilities / EBITDA'",
  "comparison": "<=" | ">=" | "<" | ">",
  "threshold": 0.30,
  "unit": "ratio" | "usd",
  "period_start": "2025-01-01",
  "period_end": "2025-12-31",
  "computation": "<precise natural-language description of exactly which
                   ledger rows / other-document facts feed into 'actual',
                   including any category definition, inclusion/exclusion
                   rules, and named exceptions/carve-outs>",
  "requires_ebitda": true|false,
  "requires_related_party_list": true|false,
  "requires_reclassification_facts": true|false,
  "requires_fx_conversion": true|false,
  "exception_clause": "<verbatim-ish description of any carve-out that
                        allows the actual value to exceed the threshold
                        without breaching, e.g. lender's prior written
                        consent>, or null"
}

This step deliberately keeps the LLM's job to *reading comprehension and
structuring*, not arithmetic. All arithmetic happens later in resolve.py
against the ledger, in plain Python, so it is exact and auditable.
"""
from __future__ import annotations
import json
import os
import re
import logging
from typing import Any

from llm_client import call_json

log = logging.getLogger("covenant_extract")

COVENANT_RE = re.compile(
    r"((?:Пункт|Статья|Clause|Section)\s*6\.\d+|\b6\.\d+\b)\D{0,30}([\s\S]{0,700}?)(?=(?:Пункт\s*6\.\d+|\b6\.\d+\b|Статья\s*7|Пункт\s*7\.|Статья\s*7|Clause\s*7|Section\s*7|$))",
    re.I,
)

# More precise threshold matching: only accept explicit currency ($/USD/EUR/KZT), percent
# or multiplier ('x' or 'х') not bare years or date-like numbers.
THRESHOLD_PERCENT_RE = re.compile(r"(?:(<=|>=|<|>)\s*)?([0-9]+(?:[\.,][0-9]+)?)\s*%", re.I)
THRESHOLD_MULTIPLIER_RE = re.compile(r"(?:(<=|>=|<|>)\s*)?([0-9]+(?:[\.,][0-9]+)?)\s*[xх]", re.I)
THRESHOLD_CURRENCY_RE = re.compile(r"(?:(<=|>=|<|>)\s*)?(?:\$|USD|EUR|KZT)\s*([0-9]{1,3}(?:[,\s][0-9]{3})*(?:\.[0-9]+)?)", re.I)

PERIOD_RE = re.compile(r"(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4}|\d{2}/\d{2}/\d{4})")


def _extract_article_6(text: str) -> str:
    matches = [m.start() for m in re.finditer(r"Статья\s*6(?:\.|\b)[^\n]{0,80}[Кк]овенант", text)]
    if not matches:
        matches = [m.start() for m in re.finditer(r"Пункт\s*6\.\d+", text)]
    if not matches:
        return text[:30000]
    start = matches[-1]
    next_candidate = [idx for idx in (
        text.find("Статья 7", start),
        text.find("Пункт 7.", start),
        text.find("Статья 8", start),
    ) if idx != -1]
    end = min(next_candidate) if next_candidate else start + 10000
    return text[start:end]


def _parse_threshold(line: str) -> tuple[str, float] | tuple[None, float]:
    # 1) percent like '4%'
    m = THRESHOLD_PERCENT_RE.search(line)
    if m:
        comp = m.group(1)
        raw = m.group(2).replace(',', '.')
        try:
            val = float(raw) / 100.0
        except Exception:
            return comp, 0.0
        return comp, val

    # 2) multiplier like '2.00x' or '1.5х'
    m = THRESHOLD_MULTIPLIER_RE.search(line)
    if m:
        comp = m.group(1)
        raw = m.group(2).replace(',', '.')
        try:
            val = float(raw)
        except Exception:
            return comp, 0.0
        return comp, val

    # 3) explicit currency amount with symbol or currency code
    m = THRESHOLD_CURRENCY_RE.search(line)
    if m:
        comp = m.group(1)
        raw = m.group(2).replace(',', '')
        try:
            val = float(raw)
        except Exception:
            return comp, 0.0
        return comp, val

    # no explicit threshold found (avoid accidentally matching years/dates)
    return None, 0.0


def _normalize_date(value: str | None) -> str | None:
    if not value:
        return None
    value = value.replace('/', '.').strip()
    parts = value.split('.')
    if len(parts) != 3:
        return None
    if len(parts[0]) == 4:
        return value
    return f"{parts[2]}-{parts[1]}-{parts[0]}"


def _normalize_item(item: str) -> str:
    match = re.search(r"(\d+\.\d+)", item)
    return match.group(1) if match else item


def extract_covenants(loan_agreement_text: str, use_full_text: bool = False) -> list[dict]:
    # By default we narrow to Article 6 area to avoid false positives; when
    # `use_full_text` is True we scan the entire document for clause markers.
    article_text = loan_agreement_text if use_full_text else _extract_article_6(loan_agreement_text)
    specs: list[dict] = []
    for match in COVENANT_RE.finditer(article_text):
        item = _normalize_item(match.group(1).strip())
        clause_text = match.group(2).strip()
        comparison, threshold = _parse_threshold(clause_text)
        period_matches = PERIOD_RE.findall(clause_text)
        period_start = _normalize_date(period_matches[0]) if period_matches else None
        period_end = _normalize_date(period_matches[1]) if len(period_matches) > 1 else None
        specs.append({
            "item": item,
            "metric": clause_text[:60].replace('\n', ' '),
            "comparison": comparison or "<=",
            "threshold": threshold,
            "unit": "ratio" if "%" in clause_text or "EBITDA" in clause_text.upper() else "usd",
            "period_start": period_start,
            "period_end": period_end,
            "computation": clause_text.replace('\n', ' '),
            "requires_ebitda": "EBITDA" in clause_text.upper() or "прибыль" in clause_text.lower(),
            "requires_related_party_list": "связанн" in clause_text.lower() or "аффилир" in clause_text.lower(),
            "requires_reclassification_facts": "переклассиф" in clause_text.lower() or "reclassif" in clause_text.lower(),
            "requires_fx_conversion": "курс" in clause_text.lower() or "валют" in clause_text.lower(),
            "exception_clause": None,
        })
    return specs


def _extract_one_scenario(scenario_id: str, docs: dict, extracted: dict) -> tuple[str, list]:
    candidates = [
        doc_id for doc_id, rec in docs.items()
        if rec.get("doc_type") == "LOAN_AGREEMENT" and not rec.get("is_superseded")
    ]
    if not candidates:
        # Fallback: scan linked docs for covenant-like text (Clause/Пункт 6 or '6.x')
        fallback = []
        for doc_id, rec in docs.items():
            if rec.get("is_superseded"):
                continue
            text = extracted.get(doc_id, {}).get("text", "")
            if re.search(r"(Пункт\s*6\.|Статья\s*6\b|Clause\s*6\.|Section\s*6\b|\b6\.\d+\b)", text, re.I):
                fallback.append(doc_id)
        if fallback:
            log.warning("Scenario %s: no LOAN_AGREEMENT tag found; using fallback doc %s",
                        scenario_id, fallback[0])
            doc_id = fallback[0]
        else:
            log.warning("Scenario %s: no current LOAN_AGREEMENT found among linked docs %s",
                        scenario_id, list(docs.keys()))
            return scenario_id, []
    if len(candidates) > 1:
        log.warning("Scenario %s: multiple non-superseded loan agreements %s - using first",
                    scenario_id, candidates)
    doc_id = candidates[0]
    text = extracted[doc_id]["text"]
    log.info("Extracting covenants for scenario %s from doc %s", scenario_id, doc_id)
    specs = extract_covenants(text)
    # If no specs were found inside the article window, try scanning the full
    # document text as a fallback (some agreements have non-standard layout).
    if not specs:
        specs = extract_covenants(text, use_full_text=True)
    for s in specs:
        s["_source_doc"] = doc_id
    return scenario_id, specs


def extract_all(linked_docs: dict, classified: dict, extracted: dict, cache_path: str,
                 force: bool = False, max_workers: int = 6) -> dict:
    """linked_docs: {scenario_id: {doc_id: classification_record}}
    Returns {scenario_id: [covenant_spec, ...]}
    Scenarios are processed concurrently - with many borrowers in a large
    private dataset this is the difference between minutes and an hour."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache: dict = {}
    if not force and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)
        # Normalize any legacy item labels from older cache formats.
        normalized = False
        for specs in cache.values():
            for spec in specs:
                if spec.get("item"):
                    norm = _normalize_item(spec["item"])
                    if norm != spec["item"]:
                        spec["item"] = norm
                        normalized = True
        if normalized:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False, indent=1)

    # Re-process scenarios that are not cached or have an empty spec list
    todo = {
        sid: docs
        for sid, docs in linked_docs.items()
        if force or sid not in cache or not cache.get(sid)
    }
    if not todo:
        return cache

    changed = False
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_extract_one_scenario, sid, docs, extracted): sid
            for sid, docs in todo.items()
        }
        for fut in as_completed(futures):
            scenario_id, specs = fut.result()
            cache[scenario_id] = specs
            changed = True

    # Secondary pass: for scenarios where no specs were found in linked docs,
    # attempt to find a loan agreement elsewhere in `extracted` by scanning for
    # clause markers and matching company name or account identifiers.
    # This covers cases where the LOAN_AGREEMENT wasn't linked earlier.
    for sid, docs in todo.items():
        if cache.get(sid):
            continue
        # collect known company names and account ids from linked docs
        known_names = set()
        known_accs = set()
        for rec in docs.values():
            if rec.get('company_name'):
                n = re.sub(r"[\W_]+", " ", rec['company_name'].lower()).strip()
                if n:
                    known_names.add(n)
            for acc in rec.get('account_ids') or []:
                known_accs.add(str(acc).upper().replace(' ', ''))

        found = []
        clause_re = re.compile(r"(статья\s*6\b|пункт\s*6\.|\b6\.\d+\b|clause\s*6\b|section\s*6\b)", re.I)
        for doc_id, rec in classified.items():
            text = extracted.get(doc_id, {}).get('text','') or ''
            if not text or not clause_re.search(text):
                continue
            low = text.lower()
            matched = False
            for name in known_names:
                if name and name in low:
                    matched = True
                    break
            if not matched:
                for acc in known_accs:
                    if acc and acc in text.upper():
                        matched = True
                        break
            if matched:
                # extract covenants from this doc
                specs = extract_covenants(text, use_full_text=True)
                if specs:
                    for s in specs:
                        s['_source_doc'] = doc_id
                    cache[sid] = specs
                    changed = True
                    found.append(doc_id)
                    break
        if found:
            log.info("Scenario %s: found fallback loan agreement doc(s) %s during global scan", sid, found)

    if changed:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)

    # If still missing specs for some scenarios and LLM fallback is allowed,
    # call the LLM selectively to attempt structured extraction from the
    # linked document text. This avoids blanket API use but helps in hard cases.
    use_llm = os.environ.get("USE_LLM", "off")
    if use_llm in ("selective", "on"):
        for sid, docs in todo.items():
            if cache.get(sid):
                continue
            # Choose first non-superseded doc as source
            src_doc = None
            for doc_id, rec in docs.items():
                if not rec.get("is_superseded"):
                    src_doc = doc_id
                    break
            if not src_doc:
                continue
            text = extracted.get(src_doc, {}).get("text", "")
            if not text:
                continue
            try:
                resp = call_json(
                    system=("You are a parsing assistant. Return a JSON array of covenant specs "
                            "found in the provided loan agreement text. Each spec must be an object"
                            " with keys: item, metric, comparison, threshold, unit, period_start, "
                            "period_end, computation, requires_ebitda, requires_related_party_list, "
                            "requires_reclassification_facts, requires_fx_conversion, exception_clause."),
                    user=(f"Document text:\n\n{text[:20000]}\n\nReturn only JSON array."),
                    max_tokens=2000,
                )
                if isinstance(resp, list):
                    specs = resp
                    for s in specs:
                        s.setdefault("_source_doc", src_doc)
                    cache[sid] = specs
                    changed = True
                    log.info("Scenario %s: obtained %d covenant specs via LLM fallback", sid, len(specs))
            except Exception as e:
                log.warning("LLM fallback failed for covenants %s: %s. Continuing with deterministic covenant extraction.", sid, e)

        if changed:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False, indent=1)
    return cache
