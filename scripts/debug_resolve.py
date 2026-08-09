import importlib, json, os, sys
sys.path.insert(0, os.getcwd())
from src import ledger, link_documents, covenant_extract, resolve, fact_extract

classified = json.load(open('cache/classified.json','r',encoding='utf-8'))
extracted = json.load(open('cache/extracted.json','r',encoding='utf-8'))
cov = json.load(open('cache/covenants.json','r',encoding='utf-8'))
facts = json.load(open('cache/facts.json','r',encoding='utf-8'))
ld = ledger.load_ledger('data/master_ledger_2025.csv')
linked = link_documents.link_documents(classified, ld, extracted)

sid='P1'
item='6.1'
spec = next((s for s in cov.get(sid,[]) if s.get('item')==item), None)
rows = ld.transactions_for_scenario(sid)
print('spec found?', bool(spec))
if spec:
    ans = resolve.resolve_covenant(spec, rows, facts.get(sid,{}))
    print('status', ans.status)
    print('actual', ans.actual)
    print('evidence', ans.evidence_txn_id)
    print('debug keys', list(ans.debug.keys()))
    import pprint
    pprint.pprint(ans.debug)
