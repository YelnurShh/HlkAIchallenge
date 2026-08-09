import importlib, json, os, sys
sys.path.insert(0, os.getcwd())
from src import ledger, link_documents, covenant_extract, resolve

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
out={}
out['spec_found'] = bool(spec)
if spec:
    ans = resolve.resolve_covenant(spec, rows, facts.get(sid,{}))
    out['status']=ans.status
    out['actual']=ans.actual
    out['evidence']=ans.evidence_txn_id
    out['debug']=ans.debug

with open('cache/debug_resolve_P1_6_1.json','w',encoding='utf-8') as f:
    json.dump(out,f,ensure_ascii=False,indent=2)
print('wrote cache/debug_resolve_P1_6_1.json')
