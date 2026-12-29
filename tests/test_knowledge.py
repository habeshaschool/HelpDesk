import json

from helpdesk.agent import Fact, KnowledgeStore
from helpdesk.agent import embed as _emb


def make_store(tmp_path):
    p = tmp_path / "knowledge.json"
    p.write_text("""[
      {"id":"a","category":"fees",
       "text_am":"ክፍያ በቴሌብር ይክፈሉ።",
       "text_en":"Fees are paid via Telebirr."},
      {"id":"b","category":"account",
       "text_am":"የይለፍ ቃል ይቀየራል።",
       "text_en":"Passwords can be reset via forgot password."}
    ]""", encoding="utf-8")
    rows = json.loads(p.read_text(encoding="utf-8"))
    # production rows always carry a vector — mirror that when the
    # embedder is available; without it the token path still holds
    for r in rows:
        vec = _emb.embed(f"{r['text_en']} {r['text_am']}")
        if vec:
            r["emb"] = _emb.pack(vec)
    return KnowledgeStore(rows)


def test_loads_and_searches(tmp_path):
    store = make_store(tmp_path)
    assert len(store.facts) == 2
    hits = store.search("how do I pay my fees with telebirr")
    assert hits and hits[0].id == "a"


def test_amharic_query_hits(tmp_path):
    store = make_store(tmp_path)
    hits = store.search("ክፍያ በቴሌብር")
    assert hits and hits[0].id == "a"


def test_no_match_returns_empty(tmp_path):
    store = make_store(tmp_path)
    assert store.search("xyzzy unrelated terms") == []
