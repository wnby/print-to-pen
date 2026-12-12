"""Check each manuscript pointer and optionally check the exact cited editions.

No network use by default. --fetch with --documents downloads only public
sources that are missing. Read program text as data, never import or execute
it. A missing file or changed digest calls for inspecting the edition.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from citations import PAPER, contexts


DOMAINS = set("""aclanthology.org artowen.su.domains arxiv.org cvl.tuwien.ac.at
data.caltech.edu data.mlr.press distill.pub homepages.cwi.nl huggingface.co
openaccess.thecvf.com people.csail.mit.edu proceedings.iclr.cc proceedings.mlr.press
proceedings.neurips.cc raw.githubusercontent.com www.cambridge.org www.ecva.net""".split())

# The first two variants are in the proceedings metadata. The next two
# and the title variant come from font encodings. See CITATION_AUDIT.md.
NAMES = {
    ("dcp","alexanderjratner"):"alexanderratner",
    ("xuiclr","xiaoqingtan"):"xiaoqingellentan",
    ("mater","joannamaterzynska"):"joannamaterzyanska",
    ("vilu","juliosilvarodriguez"):"juliosilvarodrguez",
}


def norm(s):
    return re.sub("[^a-z0-9]","",unicodedata.normalize("NFKD",s.casefold()))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def check_manifest(data,bib,calls):
    docs=data["sources"]
    entries=data["uses"]
    need(len(docs)==40 and sum(s["format"]=="pdf" for s in docs.values())==29,"Document count")
    need(len(calls)==43 and len(bib)==33,"Citation count")
    for name,d in docs.items():
        address=urlsplit(d["url"])
        need(address.scheme=="https" and address.netloc in DOMAINS and not address.fragment,name)
        need(re.fullmatch("[a-z0-9-]+",name) and name.split("-")[0]==d["work"] and d["work"] in bib,name)
        need(re.fullmatch("[a-f0-9]{64}",d["sha256"]) and 0<d["bytes"]<40*2**20,name)
        need(d["format"] in {"pdf","py","md","html","js","json"},name)
    expected=Counter((t["key"],t["file"],t["line"],sha256(t["context"].encode()).hexdigest()) for t in calls)
    actual=Counter((t["key"],t["file"],t["line"],t["context_sha256"]) for t in entries)
    need(expected==actual,"Source links refer to an earlier manuscript")
    anchors=defaultdict(list)
    for e in entries:
        need(e["locations"],"Missing source location for "+e["key"])
        for r in e["locations"]:
            key=r["doc"]
            doc=docs[key]
            need(doc["work"]==e["key"] and r["terms"] and all(norm(x) for x in r["terms"]),key)
            if doc["format"]=="pdf":
                need(1<=r["page"]<=doc["pages"] and "lines" not in r,key)
            else:
                need("page" not in r,key)
                if "lines" in r:
                    lo,hi=r["lines"]
                    need(doc["format"] in ("py","md") and 1<=lo<=hi,key)
            anchors[key].append(r)
    need(anchors.keys()==docs.keys() and sum(map(len,anchors.values()))==52,"Locator count")
    return anchors


def title_page(key,entry,text):
    """Match the title and the complete author list in order on the first page."""
    first=norm(text)
    title=norm(re.search(r"  title = \{(.*)\},",entry)[1])
    if key=="buhrman" and title not in first:
        title=title.replace("decisiontree","deisiontree")
    need(title in first,"Title on first page: "+key)
    authors=re.search(r"  author = \{(.*)\},",entry)[1].split(" and ")
    cursor=0
    for raw in authors:
        surname,given=raw.split(",",1)
        name=norm(given+surname)
        pos=first.find(name,cursor)
        if pos<0 and (key,name) in NAMES:
            name=NAMES[key,name]
            pos=first.find(name,cursor)
        need(pos>=0,"Author or order on first page: "+key+" / "+raw)
        cursor=pos+len(name)
    return len(authors)


def read_source(doc,name,directory,fetch):
    suffix="pdf" if doc["format"]=="pdf" else "txt"
    f=directory/(name+"."+suffix)
    if f.is_file():
        content=f.read_bytes()
    else:
        if not fetch:
            raise FileNotFoundError(f)
        req=Request(doc["url"],headers={"User-Agent":"Print-to-Pen/1.0 (source verification)", "Accept":"*/*"})
        for attempt in range(3):
            try:
                with urlopen(req,timeout=90) as response:
                    need(response.status==200 and urlsplit(response.url).scheme=="https","Request failed for "+name)
                    content=response.read(doc["bytes"]+1)
                break
            except (OSError, URLError) as exc:
                if attempt==2 or (isinstance(exc,HTTPError) and exc.code not in (408,500,502,503,504)):
                    raise
                sleep(2**(attempt+1))
    need(len(content)==doc["bytes"] and sha256(content).hexdigest()==doc["sha256"],
         "Different edition or web response at "+doc["url"])
    if not f.exists():
        with f.open("xb") as output:
            output.write(content)
    return content


def check_text(text, pointer):
    if "lines" in pointer:
        low,high=pointer["lines"]
        lines=text.splitlines()
        need(len(lines)>=high,pointer["doc"])
        text="\n".join(lines[low-1:high])
    v=norm(text)
    for term in pointer["terms"]:
        need(norm(term) in v,"Locator mismatch for "+pointer["doc"]+" / "+term)


def documents(sources,anchors,bib,directory,fetch):
    import fitz
    errors=[]
    count=0
    for key,d in sources.items():
        try:
            if fetch:
                print("Reading",key,flush=True)
            data=read_source(d,key,directory,fetch)
            if d["format"]=="pdf":
                with fitz.open(stream=data,filetype="pdf") as doc:
                    need(len(doc)==d["pages"],"Page count for "+key)
                    count+=title_page(key,bib[key],doc[0].get_text())
                    for ptr in anchors[key]:
                        check_text(doc[ptr["page"]-1].get_text(),ptr)
            else:
                for ptr in anchors[key]:
                    check_text(data.decode("utf8"),ptr)
        except Exception as exc:
            errors.append(key+": "+str(exc))
    need(not errors,"\n".join(errors))
    need(count==219,"Author count")
    print("Matched 40 source digests, 29 PDF title pages with 219 author entries, and all 52 text locations.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--documents",type=Path,help="Check the public documents in this cache using PyMuPDF")
    p.add_argument("--fetch",action="store_true",help="Download missing documents for a local check")
    args=p.parse_args()
    if args.fetch and not args.documents:
        p.error("--fetch requires --documents")
    data=json.loads((PAPER/"source_locations.json").read_bytes())
    bib,calls=contexts()
    anchors=check_manifest(data,bib,calls)
    print("33 works, 43 uses and 52 source locations match the manuscript.")
    if args.documents:
        if args.fetch:
            args.documents.mkdir(parents=True,exist_ok=True)
        documents(data["sources"],anchors,bib,args.documents,args.fetch)
    print("Terms locate passages. Judging the support for a claim requires reading the passage.")


if __name__=="__main__":
    main()
