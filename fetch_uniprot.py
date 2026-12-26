import urllib.request, urllib.parse, time, os, json

base = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base, "data")
os.makedirs(data_dir, exist_ok=True)
outp = os.path.join(data_dir, "uniprot_kw0929.tsv")
logp = os.path.join(base, "download.log")

def log(s):
    with open(logp, "a", encoding="utf-8") as f:
        f.write(str(s) + "\n")

open(logp, "w", encoding="utf-8").write("")
fields = "accession,protein_name,organism_name,organism_id,lineage,length,sequence,reviewed"
query = "keyword:KW-0929"
url = "https://rest.uniprot.org/uniprotkb/search?" + urllib.parse.urlencode(
    {"query": query, "format": "tsv", "size": 500, "fields": fields})
n_rows = 0
pages = 0
t0 = time.time()
with open(outp, "w", encoding="utf-8", newline="") as fout:
    while url:
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                r = urllib.request.urlopen(req, timeout=120)
                txt = r.read().decode("utf-8", "replace")
                link = r.headers.get("Link", "")
                total = r.headers.get("X-Total-Results", "?")
                break
            except Exception as e:
                log(f"retry {attempt} {e}")
                time.sleep(3)
        else:
            log("FAILED page")
            break
        lines = txt.splitlines()
        if pages == 0:
            fout.write("\n".join(lines) + "\n")
            n_rows += max(0, len(lines) - 1)
        else:
            if lines and lines[0].startswith("Entry\t"):
                lines = lines[1:]
            fout.write("\n".join(lines) + "\n")
            n_rows += len(lines)
        pages += 1
        # next link
        url = None
        if 'rel="next"' in link:
            url = link.split("<")[1].split(">")[0]
        if pages % 10 == 0:
            log(f"pages={pages} rows={n_rows} total={total} elapsed={time.time()-t0:.0f}s")
log(f"DONE pages={pages} rows={n_rows} elapsed={time.time()-t0:.0f}s size={os.path.getsize(outp)/1e6:.1f}MB")
