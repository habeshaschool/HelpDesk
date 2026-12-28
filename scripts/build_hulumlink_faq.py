"""Build the hulumlink tenant knowledge base from the site's own i18n
files — re-run whenever hulumlink.com content changes:

    python scripts/build_hulumlink_faq.py

Fetches lang.js + assets/hl-names.js, merges with the service registry
(urls/keywords), emits helpdesk/data/biz/hulumlink.json.
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "helpdesk" / "data" / "biz" / "hulumlink.json"
BASE = "https://hulumlink.com"

ENTRY = re.compile(
    r'^\s*(\w+):\s*\{\s*en:\s*"((?:[^"\\]|\\.)*)",\s*am:\s*"((?:[^"\\]|\\.)*)"\s*\}',
    re.M)
NAME = re.compile(
    r'^\s*(\w+):\s*\{\s*en:\s*"((?:[^"\\]|\\.)*)",\s*am:\s*"((?:[^"\\]|\\.)*)"\s*\},?\s*$',
    re.M)

# service registry from the site's inline script (cat order is fixed there)
APPS = {
    "rentlink":    {"cat": "market",   "pub": True,  "url": "https://rentlink.hulumlink.com/",    "kw": "rent house home apartment condo shop office hall land lease broker"},
    "carlink":     {"cat": "market",   "pub": True,  "url": "https://carlink.hulumlink.com/",     "kw": "car cars vehicle auto sedan suv pickup truck motorcycle buy sell dealer"},
    "farmlink":    {"cat": "market",   "pub": True,  "url": "https://farmlink.hulumlink.com/",    "kw": "farm teff coffee produce crop vegetable farmer agriculture harvest"},
    "joblink":     {"cat": "work",     "pub": True,  "url": "https://joblink.hulumlink.com/",     "kw": "job work maid nanny guard cook cleaner domestic worker broker hire"},
    "daylink":     {"cat": "work",     "pub": True,  "url": "https://daylink.hulumlink.com/",     "kw": "day labor labour worker porter painter mover daily hire ken"},
    "logistics":   {"cat": "services", "pub": False, "url": "https://logistics.hulumlink.com/?signin=1", "kw": "logistics cargo truck freight shipper load transport delivery"},
    "mikirlink":   {"cat": "services", "pub": True,  "url": "https://mikirlink.hulumlink.com/",   "kw": "consultant lawyer tax accounting audit advisor study abroad visa engineer broker notary directory"},
    "appointment": {"cat": "services", "pub": False, "url": "https://appointment.hulumlink.com/?signin=1", "kw": "appointment book booking clinic schedule slot reservation calendar"},
    "tenalink":    {"cat": "health",   "pub": False, "url": "https://tenalink.hulumlink.com/?signin=1",  "kw": "health doctor patient pharmacy lab prescription medicine clinic medical"},
    "adera":       {"cat": "family",   "pub": False, "url": "https://adera.hulumlink.com/?signin=1",     "kw": "adera entrusted will video wishes vault secret beneficiary death claim paid release scheduled message"},
}


# Amharic synonyms users actually type — retrieval is token overlap,
# so these belong in the question text (the site only ships English kws)
KW_AM = {
    "rentlink":    "ቤት ኪራይ ተከራይ አከራይ ሱቅ ቤተከስ",
    "carlink":     "መኪና መኪናዎች ገዢ ሻጭ አውቶሞቢል",
    "farmlink":    "ግብርና ምርት ገበሬ እርሻ ጤፍ ቡና አትክልት",
    "joblink":     "ሥራ ሠራተኛ ሰራተኛ የቤት ሠራተኛ አብሳይ ጠባቂ ደላላ",
    "daylink":     "የቀን ሠራተኛ ጫኝ ቀለም ሠራተኛ ረዳት ሥራ",
    "logistics":   "ጭነት አጓጓዥ ላኪ መንገድ ጉዞ",
    "mikirlink":   "አማካሪ ጠበቃ ምካር ባለሙያ ምክር",
    "appointment": "ቀጠሮ ቀን ምዝገባ ድርጅት",
    "tenalink":    "ጤና ዶክተር ሐኪም ታካሚ መድሃኒት ፋርማሲ ላብ ሕክምና",
    "adera":       "አደራ ቪዲዮ መልእክት ቤተሰብ ሞት",
}


def fetch(path):
    req = urllib.request.Request(BASE + path,
                                 headers={"Referer": BASE + "/"})
    return urllib.request.urlopen(req, timeout=30).read().decode("utf-8")


def pairs(text, rx=ENTRY):
    return {k: (en, am) for k, en, am in rx.findall(text)}


def main():
    lang = pairs(fetch("/lang.js?v=33"))
    names = pairs(fetch("/assets/hl-names.js?v=4"), NAME)
    faqs = []

    def T(key):
        en, am = lang[key]
        return en, am

    for slug, app in APPS.items():
        n_en, n_am = names[slug]
        lst_en, lst_am = T(f"lst_{slug}")
        steps_en, steps_am = [], []
        i = 1
        while f"st_{slug}_{i}" in lang:
            e, a = T(f"st_{slug}_{i}")
            steps_en.append(e); steps_am.append(a)
            i += 1
        pv = lang.get(f"pv_{slug}")
        access_en = ("No account needed — browse free."
                     if app["pub"] else "Sign-in required.")
        access_am = ("መለያ አያስፈልግም — በነጻ ይመልከቱ።"
                     if app["pub"] else "መለያ ያስፈልጋል።")

        a_en = (f"{lst_en}. Steps: " + "; ".join(steps_en) + ". " +
                access_en + (f" Providers: {pv[0]}." if pv else "") +
                f" Open: {app['url']}")
        a_am = (f"{lst_am}። ደረጃዎች፦ " + "፣ ".join(steps_am) + "። " +
                access_am + (f" አቅራቢዎች፦ {pv[1]}።" if pv else "") +
                f" ሊንክ፦ {app['url']}")

        faqs.append({
            "id": f"svc-{slug}", "category": app["cat"],
            "q_am": f"{n_am} ምንድን ነው? እንዴት እጠቀምበታለሁ? {KW_AM[slug]}",
            "a_am": a_am,
            "q_en": f"What is {n_en}? How do I use it? {app['kw']}",
            "a_en": a_en,
        })

    faqs.append({
        "id": "hulumlink-about", "category": "general",
        "q_am": "ሁሉም ሊንክ ምንድን ነው? ምን አገልግሎቶች አሉ?",
        "a_am": "ሁሉም ሊንክ ከተረጋገጡ አቅራቢዎች ጥራት ያለው አገልግሎት የሚያገኙበት ድረገጽ ነው። አገልግሎቶች፦ ገበያ (ቤት ኪራይ፣ መኪናዎች፣ የግብርና ምርቶች)፣ ሥራ (የወርና የቀን ሠራተኞች)፣ አገልግሎቶች (አማካሪዎች፣ ጭነት፣ ቀጠሮ)፣ ጤና (የጤና መዝገብ) እና ቤተሰብ (አደራ)። ከ hulumlink.com ይጀምሩ።",
        "q_en": "What is Hulum Link? What services does it offer?",
        "a_en": "Hulum Link is a site where you get quality services from verified providers only. Services: Market (House Rent, Cars, Farm Products), Work (Monthly and Daily Workers), Services (Consultants, Logistics, Appointments), Health (records/care) and Family (Entrusted). Start at hulumlink.com.",
    })
    faqs.append({
        "id": "hulumlink-agents", "category": "general",
        "q_am": "የሽያጭ ወኪል እንዴት እሆናለሁ?",
        "a_am": "ሁሉም ሊንክ የሽያጭ ወኪሎችን ይቀጥራል — ከእኛ ጋር ይሥሩ እና በእያንዳንዱ ምዝገባ ኮሚሽን ያትርፉ። በ hulumlink.com/agents.html ላይ ይመዝገቡ።",
        "q_en": "How do I become a sales agent?",
        "a_en": "Hulum Link hires sales agents — work with us and earn commission on every registration. Sign up at hulumlink.com/agents.html.",
    })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(faqs, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"wrote {len(faqs)} faqs -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
