import json

from helpdesk.knowledge import Faq, FaqStore


def make_store(tmp_path):
    p = tmp_path / "faq.json"
    p.write_text("""[
      {"id":"a","category":"fees","q_am":"ክፍያ እንዴት እከፍላለሁ?",
       "a_am":"በቴሌብር ይክፈሉ።","q_en":"How do I pay fees?",
       "a_en":"Pay via Telebirr."},
      {"id":"b","category":"account","q_am":"የይለፍ ቃል?",
       "a_am":"ይቀየራል።","q_en":"Password reset?",
       "a_en":"Use forgot password."}
    ]""", encoding="utf-8")
    return FaqStore(json.loads(p.read_text(encoding="utf-8")))


def test_loads_and_searches(tmp_path):
    store = make_store(tmp_path)
    assert len(store.faqs) == 2
    hits = store.search("how do I pay my fees with telebirr")
    assert hits and hits[0].id == "a"


def test_amharic_query_hits(tmp_path):
    store = make_store(tmp_path)
    hits = store.search("ክፍያ በቴሌብር")
    assert hits and hits[0].id == "a"


def test_no_match_returns_empty(tmp_path):
    store = make_store(tmp_path)
    assert store.search("xyzzy unrelated terms") == []
