"""
End-to-end pipeline entrypoint.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 src/main.py \
        --documents data/documents \
        --ledger data/master_ledger_2025.csv \
        --template data/submission_template.json \
        --out submission.json \
        --team "your-team-name" --email "you@example.com"

Every intermediate step is cached under cache/ so re-running after a crash
or a template fix doesn't re-spend API calls on document extraction /
classification / covenant parsing that already succeeded. Use --force to
bust a specific cache (see each module's own cache file).
"""
from __future__ import annotations
import argparse
import json
import logging
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(__file__))


def _load_dotenv() -> None:
    env_paths = [Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"]
    for env_path in env_paths:
        if env_path.exists():
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
            break


_load_dotenv()

from extract_docs import extract_all
from classify_docs import classify_all
from ledger import load_ledger
from link_documents import link_documents
from covenant_extract import extract_all as extract_covenants_all
from fact_extract import extract_all as extract_facts_all
from llm_client import _get_llm_provider, _get_llm_model
from resolve import resolve_covenant
from schemas import SubmissionModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("main")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--documents", default="data/documents")
    ap.add_argument("--ledger", default="data/master_ledger_2025.csv")
    ap.add_argument("--template", default="data/submission_template.json")
    ap.add_argument("--out", default="submission.json")
    ap.add_argument("--team", required=True)
    ap.add_argument("--email", required=True)
    ap.add_argument("--model", default=None,
                    help="Model label recorded in submission. Default is deterministic-python when LLM is off, otherwise gpt-4.")
    ap.add_argument("--llm-mode", choices=("off", "selective", "on"), default="off",
                    help="Enable LLM usage: 'off' disables LLM, 'selective' uses LLM only for missing facts, 'on' allows all LLM calls with deterministic fallback on failure.")
    ap.add_argument("--llm-provider", choices=("auto", "groq", "openai"), default="auto",
                    help="Select the LLM provider. 'auto' prefers Groq if GROQ_API_KEY is present, otherwise OpenAI.")
    ap.add_argument("--extract-workers", type=int, default=4)
    ap.add_argument("--classify-workers", type=int, default=4)
    ap.add_argument("--covenant-workers", type=int, default=6)
    ap.add_argument("--fact-workers", type=int, default=6)
    ap.add_argument("--resolve-workers", type=int, default=8)
    ap.add_argument("--cache-dir", default="cache")
    args = ap.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)

    # Configure LLM usage mode for selective API calls
    os.environ.pop("USE_LLM", None)
    if args.llm_mode and args.llm_mode != "off":
        os.environ["USE_LLM"] = args.llm_mode

    # Configure provider selection only when LLM is enabled
    provider = None
    provider_model = "deterministic-python"
    if args.llm_mode and args.llm_mode != "off":
        if args.llm_provider != "auto":
            os.environ["LLM_PROVIDER"] = args.llm_provider
        elif os.environ.get("GROQ_API_KEY"):
            os.environ["LLM_PROVIDER"] = "groq"
        provider = _get_llm_provider()
        provider_model = _get_llm_model(provider)
    final_model = args.model or provider_model
    log.info("analysis mode=deterministic provider=%s model=%s llm_mode=%s", provider, final_model, args.llm_mode)

    log.info("=== Step 1/6: extracting text from PDFs ===")

    log.info("=== Step 1/6: extracting text from PDFs ===")
    extracted = extract_all(args.documents, os.path.join(args.cache_dir, "extracted.json"), max_workers=args.extract_workers)

    log.info("=== Step 2/6: classifying documents ===")
    classified = classify_all(extracted, os.path.join(args.cache_dir, "classified.json"), max_workers=args.classify_workers)

    log.info("=== Step 3/6: loading ledger & linking documents to scenarios ===")
    ledger = load_ledger(args.ledger)
    linked = link_documents(classified, ledger, extracted)

    log.info("=== Step 4/6: extracting structured covenant specs ===")
    covenants = extract_covenants_all(
        linked, classified, extracted, os.path.join(args.cache_dir, "covenants.json"),
        max_workers=args.covenant_workers)

    log.info("=== Step 5/6: extracting supporting facts (EBITDA, related parties, "
             "reclassifications, FX, waivers) ===")
    facts = extract_facts_all(
        linked, classified, extracted, os.path.join(args.cache_dir, "facts.json"),
        max_workers=args.fact_workers)

    # Apply amount corrections discovered in supporting documents to the ledger
    # (fills blank `_amount` entries so resolve.py can reason about counterfactuals).
    for sid, fdict in facts.items():
        corrections = fdict.get("amount_corrections") if fdict else None
        if corrections:
            ledger.apply_amount_corrections(corrections)

    log.info("=== Step 6/6: resolving each covenant cell ===")
    with open(args.template, "r", encoding="utf-8") as f:
        template = json.load(f)

    from concurrent.futures import ThreadPoolExecutor, as_completed

    answers = {sid: {} for sid in template["answers"]}
    unresolved = []

    def _resolve_one(scenario_id, item_key, spec, scenario_rows, scenario_facts):
        if not spec:
            return scenario_id, item_key, None, "no covenant spec found"
        try:
            ans = resolve_covenant(spec, scenario_rows, scenario_facts)
            return scenario_id, item_key, {
                "status": ans.status, "actual": ans.actual, "evidence_txn_id": ans.evidence_txn_id,
            }, None
        except Exception as e:
            return scenario_id, item_key, None, str(e)

    jobs = []
    for scenario_id, items in template["answers"].items():
        scenario_rows = ledger.transactions_for_scenario(scenario_id)
        scenario_facts = facts.get(scenario_id, {})
        specs_by_item = {s["item"]: s for s in covenants.get(scenario_id, [])}
        for item_key in items:
            jobs.append((scenario_id, item_key, specs_by_item.get(item_key),
                        scenario_rows, scenario_facts, items[item_key]))

    with ThreadPoolExecutor(max_workers=args.resolve_workers) as pool:
        futures = {pool.submit(_resolve_one, sid, ik, spec, rows, facts_): (sid, ik, fallback)
                   for sid, ik, spec, rows, facts_, fallback in jobs}
        for fut in as_completed(futures):
            sid, ik, fallback = futures[fut]
            scenario_id, item_key, result, err = fut.result()
            if err:
                log.warning("Could not resolve %s/%s (%s) - leaving template cell as-is",
                           scenario_id, item_key, err)
                answers[scenario_id][item_key] = fallback
                unresolved.append(f"{scenario_id}/{item_key}")
            else:
                answers[scenario_id][item_key] = result

    submission = {
        "team": args.team,
        "contact_email": args.email,
        "model": final_model,
        "answers": answers,
    }

    validated = SubmissionModel.model_validate(submission)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(validated.model_dump(mode="json"), f, ensure_ascii=False, indent=2)

    log.info("Wrote %s", args.out)
    if unresolved:
        log.warning("%d cells could NOT be auto-resolved and need manual review before "
                    "submitting: %s", len(unresolved), unresolved)
    else:
        log.info("All template cells resolved.")


if __name__ == "__main__":
    main()
