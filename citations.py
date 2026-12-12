"""List every citation use and check its key against the bibliography.

This parser targets this project's one-entry-per-block BibTeX and single-line
citation commands. It does not evaluate whether the papers support the text.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

PAPER = Path(__file__).resolve().parent / "paper"


def contexts():
    source = (PAPER / "references.bib").read_text(encoding="utf8")
    bib = {}
    for block in re.split(r"(?m)(?=^@\w+\{)", source):
        if not block.strip():
            continue
        key = re.match(r"@\w+\{([^,]+),",block).group(1).strip()
        if key in bib:
            raise ValueError("Duplicate BibTeX key " + key)
        if not re.search(r"\burl\s*=\s*\{https://",block):
            raise ValueError("Missing URL for " + key)
        bib[key] = block.strip()
    out = []
    for file in sorted(PAPER.rglob("*.tex")):
        if ".aris" in file.parts:
            continue
        for no,line in enumerate(file.read_text(encoding="utf8").splitlines(), 1):
            line = re.split(r"(?<!\\)%",line,maxsplit=1)[0].strip()
            for call in re.finditer(r"\\cite\w*\*?(?:\[[^]]*\])*\{([^}]*)\}",line):
                for key in call.group(1).split(","):
                    out.append(dict(key=key.strip(),file=file.relative_to(PAPER).as_posix(),
                                    line=no,context=line))
    used = Counter(c["key"] for c in out)
    if set(used)!=set(bib):
        raise ValueError(f"Missing {set(used)-set(bib)}, uncited {set(bib)-set(used)}")
    return bib, out


def links(bib):
    """Make the reference numbers clickable without changing the CVPR style files."""
    rows = ["% Generated from references.bib by citations.py --links."]
    for key, entry in sorted(bib.items()):
        url = re.search(r"\burl\s*=\s*\{(https://[^}]+)\}", entry).group(1)
        if re.search(r"[\\#%{}]", url):
            raise ValueError("Escape the URL before typesetting " + key)
        rows.append(r"\sourceitem{" + key + "}{" + url + "}")
    return ("\n".join(rows) + "\n").encode("utf8")


def review_input(key,entry,calls):
    lines=[f"{c['file']}:{c['line']}  {c['context']}" for c in calls if c["key"]==key]
    return (entry+"\n\n"+"\n\n".join(lines)+"\n").encode("utf8")


def digest(data):
    return "sha256:"+sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",type=Path,help="Directory to write contexts and one source file per key")
    p.add_argument("--check-report",action="store_true")
    p.add_argument("--links",action="store_true",help="Generate clickable reference numbers in the PDF")
    args=p.parse_args()
    bib, calls = contexts()
    dest=PAPER/"reference_links.tex"
    if args.links:
        dest.write_bytes(links(bib))
    if dest.read_bytes().replace(b"\r\n", b"\n")!=links(bib):
        raise ValueError("PDF source URLs differ from the bibliography. Run citations.py --links.")
    if args.export:
        path=args.export
        path.mkdir(exist_ok=True,parents=True)
        flat="".join(json.dumps(c,ensure_ascii=False)+"\n" for c in calls)
        (path/"contexts.txt").write_bytes(flat.encode("utf8"))
        for key,entry in bib.items():
            (path/(key+".txt")).write_bytes(review_input(key,entry,calls))
    if args.check_report:
        audit=json.loads((PAPER/"CITATION_AUDIT.json").read_text(encoding="utf8"))
        per=audit["details"]["per_entry"]
        expected=Counter((r["key"],r["file"],r["line"],r["context"]) for r in calls)
        got=Counter((r["key"],u["file"],u["line"],u["context"]) for r in per for u in r["uses"])
        if len(per)!=len(bib) or expected!=got:
            raise ValueError("Citation report differs from LaTeX")
        files={"main.tex","references.bib"} | {r["file"] for r in calls}
        if audit["audited_input_hashes"]!={s:digest((PAPER/s).read_bytes()) for s in files}:
            raise ValueError("The source files have changed since the checks")
        for record in per:
            key=record["key"]
            if digest(review_input(key,bib[key],calls))!=record["input_sha256"]:
                raise ValueError("Changed audit input for "+key)
            if record["bibliography_url"]!=re.search(r"url = \{(.*?)\}",bib[key])[1]:
                raise ValueError("Changed destination for "+key)
            if record["verdict"]!="KEEP" or any(u["verdict"]!="SUPPORTS" for u in record["uses"]):
                raise ValueError("Unresolved review issue for "+key)
        print("Citation contexts, locations, source URLs and hashes match the audit.")
    print(f"{len(bib)} distinct references, {len(calls)} citation occurrences, no missing or unused keys.")


if __name__=="__main__":
    main()
