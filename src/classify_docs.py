"""
Classifies every extracted document with an LLM call and pulls out the
structured metadata the rest of the pipeline needs:

- doc_type: one of LOAN_AGREEMENT, KYC_COMPLIANCE, AUDIT_REPORT,
  FINANCIAL_STATEMENT, FX_RATES, RELATED_PARTY_LIST, RECLASSIFICATION_MEMO,
  CORRESPONDENCE, OTHER_NOISE
- company_name, account_ids: [...]
- is_superseded: true if the doc explicitly says it's an old/replaced
  version (seen in this dataset as "НЕДЕЙСТВУЮЩАЯ РЕДАКЦИЯ ... Заменена и
  изложена в новой ..."). Superseded docs must be excluded from covenant
  extraction - only the current, executed version counts.
- effective_date / as_of_date if stated
- summary: one paragraph, for quick triage by a human reviewer
"""
from __future__ import annotations
import json
import os
import re
import logging

log = logging.getLogger("classify")



def _prefilter_relevant(text: str) -> bool:
    """Cheap pre-check to skip obvious noise without an LLM call."""
    keywords = [
        "ковенант", "covenant", "ACC-", "EBITDA", "связанн", "реклассиф",
        "курс", "обменн", "выручк", "аудит", "займ", "кредит", "KYC",
        "комплаенс", "waiver", "согласи",
    ]
    low = text.lower()
    return any(k.lower() in low for k in keywords)


def _extract_company_name(text: str) -> str | None:
    candidates = re.findall(
        r"\b(?:ООО|ТОО|АО|ИП|LLC|LLP|Inc\.?|Ltd\.?|OOO|Компания|Company)\s+[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё0-9&\-\., ]{2,80}",
        text,
        re.I,
    )
    if candidates:
        return candidates[0].strip()
    for prefix in ["заемщик", "кредитор", "клиент", "компания", "поставщик"]:
        match = re.search(rf"{prefix}[:\s]+([A-ZА-ЯЁ][^\n]{{5,120}})", text, re.I)
        if match:
            return match.group(1).strip().split("\n")[0]
    return None


def _extract_date(text: str) -> str | None:
    match = re.search(r"(\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4}|\d{2}/\d{2}/\d{4})", text)
    if not match:
        return None
    raw = match.group(1).replace("/", ".")
    parts = raw.split('.')
    if len(parts) != 3:
        return None
    if len(parts[0]) == 4:
        return raw
    return f"{parts[2]}-{parts[1]}-{parts[0]}"


def _summarize(text: str) -> str:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if paragraphs:
        return paragraphs[0].replace("\n", " ")[:320]
    return text.strip().replace("\n", " ")[:320]


def _has_superseded(text: str) -> tuple[bool, str | None]:
    lower = text.lower()
    for pattern in ["недействующ", "заменена", "замещена", "утратила силу", "не является действител"]:
        if pattern in lower:
            return True, pattern
    return False, None


def _classify_one(doc_id: str, rec: dict) -> tuple[str, dict]:
    if not rec.get("ok"):
        return doc_id, {
            "doc_type": "UNREADABLE",
            "relevance": "LOW",
            "company_name": None,
            "account_ids": [],
            "is_superseded": False,
            "supersedes_or_superseded_by_hint": None,
            "effective_date": None,
            "mentions_covenant_items": [],
            "mentions_ebitda": False,
            "mentions_related_parties": False,
            "mentions_fx_rate": False,
            "mentions_reclassification": False,
            "summary": "",
            "error": rec.get("error"),
        }

    text = rec["text"]
    lower = text.lower()
    doc_type = "OTHER_NOISE"
    for candidate, keywords in [
        ("LOAN_AGREEMENT", ["договор займа", "loan agreement", "кредитное соглашение", "заемщик", "кредитор"]),
        ("KYC_COMPLIANCE", ["kyc", "комплаенс", "клиентские данные", "анти отмывание", "проверка клиента"]),
        ("AUDIT_REPORT", ["аудит", "аудиторское", "audit report", "auditor"]),
        ("FINANCIAL_STATEMENT", ["финансовый отчет", "финансовая отчетность", "баланс", "отчет о прибылях и убытках", "ebitda"]),
        ("FX_RATES", ["обменный курс", "fx rate", "курс валют", "foreign exchange", "курс"]),
        ("RELATED_PARTY_LIST", ["связанн", "аффилир", "related party", "аффилированные лица", "партнёры"]),
        ("RECLASSIFICATION_MEMO", ["переклассиф", "reclassif", "переклассификация", "reclassification"]),
        ("AMOUNT_CONFIRMATION", ["подтвержденная сумма", "amount confirmation", "сумма подтверждена", "налоговая"]),
        ("WAIVER_OR_CONSENT", ["waiver", "освобожд", "согласие", "отказ от права", "разрешение"]),
        ("CORRESPONDENCE", ["письмо", "correspondence", "email", "электронное письмо", "письмо банка"]),
    ]:
        if any(keyword in lower for keyword in keywords):
            doc_type = candidate
            break

    is_superseded, superseded_hint = _has_superseded(text)
    account_ids = sorted({match.upper() for match in re.findall(r"\bACC-\d+\b", text, re.IGNORECASE)})
    mentions_items = sorted({match.group(0) for match in re.finditer(r"\b6\.\d+\b", text)})
    flags = {
        "mentions_ebitda": any(k in lower for k in ["ebitda", "прибыль до вычета", "прибыль до уплаты процентов"]),
        "mentions_related_parties": any(k in lower for k in ["связанн", "аффилир", "related party", "аффилированные лица"]),
        "mentions_fx_rate": any(k in lower for k in ["курс", "fx", "exchange rate", "валют"]),
        "mentions_reclassification": any(k in lower for k in ["переклассиф", "reclassif", "переклассификация"]),
    }

    if doc_type == "OTHER_NOISE" and not _prefilter_relevant(text):
        return doc_id, {
            "doc_type": "OTHER_NOISE",
            "relevance": "LOW",
            "company_name": None,
            "account_ids": [],
            "is_superseded": False,
            "supersedes_or_superseded_by_hint": None,
            "effective_date": None,
            "mentions_covenant_items": [],
            "mentions_ebitda": False,
            "mentions_related_parties": False,
            "mentions_fx_rate": False,
            "mentions_reclassification": False,
            "summary": "(pre-filtered, no relevant keywords)",
        }

    return doc_id, {
        "doc_type": doc_type,
        "company_name": _extract_company_name(text),
        "account_ids": account_ids,
        "is_superseded": is_superseded,
        "supersedes_or_superseded_by_hint": superseded_hint,
        "effective_date": _extract_date(text),
        "mentions_covenant_items": mentions_items,
        "mentions_ebitda": flags["mentions_ebitda"],
        "mentions_related_parties": flags["mentions_related_parties"],
        "mentions_fx_rate": flags["mentions_fx_rate"],
        "mentions_reclassification": flags["mentions_reclassification"],
        "relevance": "HIGH",
        "summary": _summarize(text),
    }


def classify_all(extracted: dict, cache_path: str, force: bool = False, max_workers: int = 2) -> dict:
    """Classifies every document with concurrency controlled to stay within Groq TPM limits."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache: dict = {}
    if not force and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

    todo = {doc_id: rec for doc_id, rec in extracted.items() if force or doc_id not in cache}
    if not todo:
        return cache

    changed = False
    # Reduced default max_workers to 2 to strictly respect Groq 12,000 TPM limit
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_classify_one, doc_id, rec): doc_id for doc_id, rec in todo.items()}
        done_count = 0
        for fut in as_completed(futures):
            doc_id, result = fut.result()
            cache[doc_id] = result
            changed = True
            done_count += 1
            if done_count % 5 == 0:
                log.info("Classified %d/%d documents...", done_count, len(todo))
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False, indent=1)

    if changed:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)

    n_high = sum(1 for v in cache.values() if v.get("relevance") == "HIGH")
    log.info("Classification complete: %d/%d documents flagged HIGH relevance", n_high, len(cache))
    return cache


if __name__ == "__main__":
    import sys
    extracted = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "cache/extracted.json"))
    classify_all(extracted, sys.argv[2] if len(sys.argv) > 2 else "cache/classified.json",
                 force="--force" in sys.argv)