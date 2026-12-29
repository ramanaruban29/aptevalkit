"""Check every reference in paper_jnca.tex against Crossref (DOI lookup, or title search when there is no DOI) and arXiv.
Prints OK or CHECK per reference with the registry values beside yours. Needs internet; standard library only.
Usage: python3 verify_refs.py paper_jnca.tex  [--offline to only parse]"""
import re, sys, json, time, urllib.request, urllib.parse
tex = open(sys.argv[1], encoding="utf-8").read(); offline = "--offline" in sys.argv
def clean(x): return re.sub(r"\s+", " ", re.sub(r"\\[a-zA-Z]+\{?|[\{\}\\]|\$", "", x.replace("\\&", "&").replace("--", "-"))).strip()
bib = re.findall(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})", tex, re.S)
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "ref-check/1.0 (mailto:ramanaruban.r@iit.ac.lk)"})
    with urllib.request.urlopen(req, timeout=30) as r: return r.read().decode("utf-8", "replace")
def words(x): return set(re.findall(r"[a-z0-9]{4,}", x.lower()))
def sim(a, b): a, b = words(a), words(b); return len(a & b) / max(1, len(a | b))
n_ok = n_chk = 0
for i, (key, raw) in enumerate(bib, 1):
    raw_c = clean(raw); doi = re.search(r"doi\.org/(10\.[^\s]+?)(?:[\s,;]|$)", raw.replace("\n", " ")); doi = doi.group(1).rstrip(".") if doi else None
    arx = re.search(r"arXiv:(\d{4}\.\d{4,5})", raw)
    year = re.findall(r"\((\d{4})\)", raw_c); year = year[-1] if year else ""
    vol = re.search(r"\b(\d{1,4})\((\d+(?:-\d+)?)\)|\b(\d{1,4}),\s*(\d+)(?:-(\d+))?\s*\(", raw_c)
    pages = re.search(r"(?:pp\. ?|\), ?|\d, ?)(\d{1,6})-(\d{1,6})", re.sub(r"https?://\S+", "", raw_c))
    title = raw_c.split(":", 1)[1] if ":" in raw_c else raw_c
    head = "[%d] %s: %s" % (i, key, raw_c[:95])
    if offline: print(head, "| DOI:", doi, "| arXiv:", arx.group(1) if arx else None, "| year:", year, "| pages:", pages.group(0) if pages else None); continue
    note = []
    try:
        if doi:
            m = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(doi)))["message"]
        elif not arx:
            q = urllib.parse.quote(raw_c[:230]); m = json.loads(get("https://api.crossref.org/works?rows=1&query.bibliographic=" + q))["message"]["items"][0]
            note.append("NO DOI in your entry; best registry match below (DOI %s)" % m.get("DOI"))
        else: m = None
        if arx:
            a = get("http://export.arxiv.org/api/query?id_list=" + arx.group(1)); t = re.search(r"<title>(.*?)</title>", a.split("<entry>")[-1], re.S)
            at = re.sub(r"\s+", " ", t.group(1)).strip() if t else ""; ok = sim(title, at) > .5
            print(("OK   " if ok else "CHECK"), head, "\n        arXiv title:", at); n_ok += ok; n_chk += (not ok)
            if m is None: continue
        rt = (m.get("title") or [""])[0]; ry = str((m.get("issued", {}).get("date-parts") or [[None]])[0][0] or ""); rv = m.get("volume", ""); rp = m.get("page", ""); rc = (m.get("container-title") or [""])[0]
        probs = []
        if sim(title, rt) < .5: probs.append("title differs")
        if year and ry and year != ry: probs.append("year %s vs registry %s" % (year, ry))
        if rp and pages and pages.group(1) not in rp.replace("–", "-"): probs.append("pages %s vs registry %s" % (pages.group(0), rp))
        if rv and vol and rv not in raw_c: probs.append("volume (registry %s)" % rv)
        auth = (m.get("author") or [{}])[0].get("family", "")
        if auth and auth.lower() not in raw_c.lower(): probs.append("first author %s not in your entry" % auth)
        if note: probs += note
        print(("OK   " if not probs else "CHECK"), head)
        print("        registry: %s | %s | vol %s | pages %s | %s | DOI %s" % (rt[:90], rc[:50], rv, rp, ry, m.get("DOI")))
        for p in probs: print("        ->", p)
        n_ok += (not probs); n_chk += bool(probs)
    except Exception as e:
        print("ERROR", head, "|", repr(e)[:120]); n_chk += 1
    time.sleep(.3)
if not offline: print("\n%d OK, %d to check" % (n_ok, n_chk))
