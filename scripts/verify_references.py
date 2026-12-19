#!/usr/bin/env python
"""Check every entry of paper/references.bib against Crossref (DOIs) or the arXiv API (eprint ids).
Prints OK / MISMATCH / NOT FOUND per entry and writes paper/reference_check.csv.   Usage: python scripts/verify_references.py [bib]"""
import re, sys, json, time, difflib, urllib.request, urllib.parse, csv, os
bib = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "paper", "references.bib")
norm = lambda s: re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()
def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "halu-shortcuts-reference-check/1.0 (mailto:none@example.com)"})
    return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
entries = []
for m in re.finditer(r"@\w+\{([^,]+),(.*?)\}\s*(?=\n@|\Z)", open(bib, encoding="utf-8").read(), re.S):
    f = dict(re.findall(r"(\w+)\s*=\s*\{(.*?)\}\s*(?:,|$)", m.group(2), re.S)); f["key"] = m.group(1); entries.append(f)
rows, bad = [], 0
for e in entries:
    title = re.sub(r"[{}]", "", e.get("title", "")); status, found = "SKIPPED (no doi/eprint: open url manually)", ""
    try:
        if e.get("doi"):
            j = json.loads(get("https://api.crossref.org/works/" + urllib.parse.quote(e["doi"])))["message"]; found = (j.get("title") or [""])[0]
        elif e.get("eprint"):
            x = get("http://export.arxiv.org/api/query?id_list=" + e["eprint"]); t = re.search(r"<entry>.*?<title>(.*?)</title>", x, re.S); found = re.sub(r"\s+", " ", t.group(1)) if t else ""
        if found: r = difflib.SequenceMatcher(None, norm(title), norm(found)).ratio(); status = "OK" if r >= .85 else f"MISMATCH (similarity {r:.2f})"
        elif e.get("doi") or e.get("eprint"): status = "NOT FOUND"
    except Exception as ex: status = "NOT FOUND (" + str(ex)[:60] + ")"
    bad += status.startswith(("MISMATCH", "NOT FOUND"))
    rows.append([e["key"], e.get("doi") or e.get("eprint") or e.get("url", ""), status, found]); time.sleep(.4)
    if not status.startswith("OK"): print(f"{status:28s} {e['key']:28s} {found[:70]}")
csv.writer(open(os.path.join(os.path.dirname(bib), "reference_check.csv"), "w", newline="")).writerows([["key", "id", "status", "title_found"]] + rows)
print(f"\n{len(entries)} entries checked, {sum(r[2]=='OK' for r in rows)} OK, {bad} need attention (only problems are listed above; full list in reference_check.csv)")
