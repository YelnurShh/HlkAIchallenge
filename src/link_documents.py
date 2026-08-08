"""
Links documents to scenario_id.

A document is linked to a scenario if it mentions an account_id that the
ledger maps to that scenario (see CASE.md: "документ, в котором указан
ACC-7801, относится к заёмщику, чьи ответы идут под ключом ...").

Some documents (KYC dossiers, audit reports, FX-rate sheets) may not
mention an account_id directly but instead reference the company name.
For those, we fall back to matching company_name against the set of
company names already resolved for each scenario via account-id-bearing
documents (e.g. the loan agreement itself always carries the account id).
"""
from __future__ import annotations
import logging
import re
from collections import defaultdict

log = logging.getLogger("link")


def _normalize_name(name: str | None) -> str | None:
    if not name:
        return None
    text = name.lower()
    text = re.sub(r"[\W_]+", " ", text)
    text = re.sub(r"\b(т\.о\.|т\.о|ооо|а\.о\.|а\.о|ип|llc|llp|inc|ltd|ooo)\b", "", text)
    text = " ".join(text.split())
    return text if text else None


def link_documents(classified: dict, ledger, extracted: dict | None = None) -> dict:
    """Returns {scenario_id: {doc_id: classification_record}}

    Accepts optional `extracted` mapping {doc_id: {"text": ...}} to allow
    fallback linking by scanning document text when metadata lacks account
    ids or company name.
    """
    by_scenario: dict[str, dict] = defaultdict(dict)
    unlinked: list[str] = []

    # Pass 1: link via account_id -> scenario (ledger is ground truth)
    company_to_scenario: dict[str, str] = {}
    for doc_id, rec in classified.items():
        if rec.get("relevance") != "HIGH":
            continue
        linked = False
        for acc in rec.get("account_ids") or []:
            sid = ledger.scenario_for_account(acc)
            if sid:
                by_scenario[sid][doc_id] = rec
                linked = True
                if rec.get("company_name"):
                    norm = _normalize_name(rec["company_name"])
                    if norm:
                        company_to_scenario[norm] = sid
        if not linked:
            unlinked.append(doc_id)

    # Pass 2: link remaining HIGH-relevance docs via company name
    still_unlinked = []
    for doc_id in unlinked:
        rec = classified[doc_id]
        name = rec.get("company_name")
        sid = _normalize_name(name) and company_to_scenario.get(_normalize_name(name))
        if sid:
            by_scenario[sid][doc_id] = rec
            continue

        # Fallback: try matching against extracted text company names and
        # detect loan agreement documents by scanning for clause markers or
        # known headings. If found, tag the classification record with
        # `doc_type: LOAN_AGREEMENT` so covenant extraction can pick it up.
        if extracted:
            text = extracted.get(doc_id, {}).get("text", "") or ""
            lowered = text.lower()
            # improved loan-agreement indicators and clause markers
            loan_indicators = re.search(r"loan agreement|credit agreement|кредитн|соглашен|договор\b|договор банка|договор займа|финансовые ковенант|график кредитных ковенантов", text, re.I)
            clause6 = re.search(r"(статья\s*6\b|пункт\s*6\.|\b6\.\d+\b|clause\s*6\b|section\s*6\b)", text, re.I)
            # If doc looks like a loan agreement, try to assign by company name
            if loan_indicators or clause6:
                # tag as LOAN_AGREEMENT for downstream extraction
                rec = dict(rec)
                rec.setdefault("doc_type", "LOAN_AGREEMENT")
                classified[doc_id] = rec
                # try company name match
                for comp_name, sid2 in company_to_scenario.items():
                    if comp_name and comp_name in lowered:
                        by_scenario[sid2][doc_id] = rec
                        sid = sid2
                        break
                # if company name not found, attempt to find an ACC-... string
                if not sid:
                    m = re.search(r"ACC[-–—]?\s*\d{3,}", text, re.I)
                    if m:
                        acc = m.group(0).upper().replace(' ', '').replace('—','-').replace('–','-')
                        sid2 = ledger.scenario_for_account(acc)
                        if sid2:
                            by_scenario[sid2][doc_id] = rec
                            sid = sid2
        if not sid:
            still_unlinked.append(doc_id)

    if still_unlinked:
        log.warning(
            "%d HIGH-relevance documents could not be linked to a scenario "
            "(no account_id and unknown company name): %s",
            len(still_unlinked), still_unlinked,
        )

    for sid, docs in by_scenario.items():
        log.info("Scenario %s: %d linked documents", sid, len(docs))

    return dict(by_scenario)
