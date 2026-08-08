import importlib, json, re, textwrap, sys

# ensure workspace root is on sys.path for package imports
sys.path.insert(0, '.')

ld = importlib.import_module('src.ledger')
linkmod = importlib.import_module('src.link_documents')
cemod = importlib.import_module('src.covenant_extract')
classified = json.load(open('cache/classified.json','r',encoding='utf-8'))
extracted = json.load(open('cache/extracted.json','r',encoding='utf-8'))
ledger = ld.load_ledger('data/master_ledger_2025.csv')
linked = linkmod.link_documents(classified, ledger, extracted)
scenarios = ['P7','P5','P1']
clause_re = re.compile(r"(Статья\s*6|Пункт\s*6|\b6\.\d+\b|Clause\s*6|Financial covenant|Финансовые ковенант)", re.I)

for sid in scenarios:
    docs = linked.get(sid, {})
    print('===', sid, '=>', len(docs), 'docs')
    for did, meta in list(docs.items()):
        txt = extracted.get(did, {}).get('text','')
        has_clause = bool(clause_re.search(txt))
        snippet = ' '.join(txt.split())[:500]
        specs_narrow = cemod.extract_covenants(txt)
        specs_full = cemod.extract_covenants(txt, use_full_text=True)
        print(did, 'type=', meta.get('doc_type'), 'has_clause=', has_clause, 'narrow=', len(specs_narrow), 'full=', len(specs_full))
        print(textwrap.fill(snippet[:400]))
        print()
