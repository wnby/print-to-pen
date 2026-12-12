"""Optional structural checks for the released PDFs. Tested with PyMuPDF 1.26.5."""
from collections import Counter
import hashlib
import re
import unicodedata

import pymupdf as pdf

from citations import contexts, links, PAPER

KIT = {
    "cvpr.sty": "2602473285d1a7df2a445ac89b76e1afa0acab78e056f0369d19770245190153",
    "ieeenat_fullname.bst": "e38e6166bd7b1e6d23a1b79dcdb55c656e4fcdbe91bdf6b50d827e6b5d1aacfc",
}
REPO = "https://github.com/wnby/print-to-pen"


def check_kit():
    for name, expected in KIT.items():
        assert hashlib.sha256((PAPER / name).read_bytes()).hexdigest() == expected, name
    print("Both CVPR 2026 kit files match the recorded release.")


def check_fonts(doc):
    fonts = {info[0]: info for page in doc for info in page.get_fonts()}
    assert fonts
    for xref, info in fonts.items():
        assert info[2] != "Type3" and doc.extract_font(xref)[3], info
    return len(fonts)


def check(doc, bib, occurrences, appendix):
    assert not doc.needs_pass and doc.metadata["author"] == "wu hao yang"
    ref_end=len(doc)-appendix
    assert ref_end == 10, (len(doc),appendix)
    assert "Where Does Handwriting Fool" in doc.metadata["title"]
    assert REPO in {l.get("uri") for l in doc[0].get_links()}
    assert doc[8].get_text().lstrip().startswith("References")
    if appendix:
        assert "Supplementary Material" in doc[ref_end].get_text()
    names = doc.resolve_names()
    citations = Counter()
    labels = {}
    fonts = check_fonts(doc)
    numbers = Counter()
    uris = internal = 0
    for i, page in enumerate(doc):
        assert (page.rect.width, page.rect.height) == (612, 792)
        words = page.get_text("words")
        assert len(words) > (10 if 8<=i<ref_end else 120) and "??" not in page.get_text(), (i,len(words))
        assert words[-1][4] == (str(i+1) if i < ref_end else f"S{i+1-ref_end}"), (i, words[-1])
        # Bounding boxes allow for small glyph protrusions from microtype.
        for x0,y0,x1,y1,word,*_ in words:
            assert x0 >= 54 and x1 <= 559 and y0 >= 66 and y1 <= 747, (i+1,word,x0,y0,x1,y1)
        # Caption labels begin a line. A sentence can also end in "Table 1."
        for kind, prefix, number in re.findall(r"(?m)^(Figure|Table) (S?)(\d+)\.", page.get_text()):
            assert prefix == ("S" if i >= ref_end else "")
            assert numbers[kind,prefix] + 1 == int(number), (i, kind, prefix, number)
            numbers[kind,prefix] += 1
        for link in page.get_links():
            if link["kind"] == pdf.LINK_URI:
                uris += 1
                assert link["uri"].startswith("https://")
                label = page.get_textbox(link["from"]).strip()
                if 8<=i<ref_end and re.fullmatch(r"\[\d+\]",label):
                    idx = int(label[1:-1])
                    assert idx not in labels
                    labels[idx] = link["uri"], link["from"], i
                continue
            internal += 1
            assert link["kind"] in (pdf.LINK_GOTO, pdf.LINK_NAMED)
            assert 0 <= link["page"] < len(doc)
            dest = link.get("nameddest","")
            if dest.startswith("cite."):
                citations[dest[5:]] += 1
                assert 8<=link["page"]<ref_end and names[dest]["page"]==link["page"]
    assert numbers["Figure",""] == 7 and numbers["Table",""] == 5
    if appendix:
        assert numbers["Figure","S"] == 24 and numbers["Table","S"] == 75
    assert sum(v for (k,_),v in numbers.items() if k=="Figure") == sum(n.startswith("figure.") for n in names)
    assert sum(v for (k,_),v in numbers.items() if k=="Table") == sum(n.startswith("table.") for n in names)
    expected = Counter(row["key"] for row in occurrences if appendix or not row["file"].startswith("supp/"))
    assert expected == citations, (expected-citations,citations-expected)
    assert sorted(labels) == list(range(1,len(bib)+1))
    # Resolve every clickable reference number by its position relative to
    # the BibTeX key's destination. No auxiliary LaTeX files are needed.
    for key, block in bib.items():
        dest = names["cite."+key]
        x,y = dest["to"]
        url = re.search(r"\burl\s*=\s*\{(https://[^}]+)\}",block).group(1)
        matches = [rect for href,rect,i in labels.values() if href==url and i==dest["page"]]
        assert len(matches)==1 and 8<=dest["page"]<ref_end, key
        rect, = matches
        assert abs(rect.x0-x) < 3 and abs(rect.y0-(792-y)) < 10, (key,rect,x,792-y)
    print(len(doc), "letter pages,", fonts, "embedded fonts,", internal, "internal links,",
          uris, "URL regions,", len(labels), "reference destinations,", sum(citations.values()), "uses")
    print("Caption counts (main, supplement):", sorted(numbers.items()))


def restatement(doc):
    """Guard the exact-selection proposition and printed cross-edition pointers."""
    pages=(PAPER/"supplement.tex").read_text(encoding="utf8")
    order=re.findall(r"(?m)^\\input\{supp/([^}]+)\}",pages)
    assert order.index("exact")==10
    labels=[]
    for stem in order:
        text=(PAPER/("supp/"+stem+".tex")).read_text(encoding="utf8")
        labels.extend(re.findall(r"\\stable\{([^}]+)\}",text))
    assert labels[14:17]==["tworounds","adjacent","verified"],labels
    g=(PAPER/"sections/guarantee.tex").read_text(encoding="utf8").strip()
    assert g.startswith(r"\paragraph{Proposition 1.}")
    for name in ("sections/exact-filter","supp/exact"):
        file=(PAPER/(name+".tex")).read_text(encoding="utf8")
        assert file.count(r"\input{sections/guarantee}")==1
    statements=[]
    for page in doc:
        s=unicodedata.normalize("NFKC",page.get_text()).replace("-\n","")
        if "Proposition 1." in s:
            start=s.index("Proposition 1.")
            m=re.search(r"Proposition 1\..*?the pilot,\s*Qf\s*≤\s*Q\s*\+\s*Pa\s*\+\s*V\s*\.",s[start:],re.S)
            assert m,(page.number+1,s[start:start+330])
            statements.append((page.number+1,re.sub(r"\s+","",m[0])))
    assert len(statements)==2 and statements[0][0]<=8 and statements[1][0]==len(doc)-len(order)+11
    assert statements[0][1]==statements[1][1],statements
    print("Rendered proposition matches in the article and Supplement K. Checked Tables S15-S17.")


def navigation(main, full):
    """Compare clickable supplement pointers in print-first and full editions."""
    sources = (PAPER / "supplement.tex").read_text(encoding="utf8")
    order = re.findall(r"(?m)^\\input\{supp/([^}]+)\}", sources)
    pos = len(main)
    assert full.get_toc()[:len(main.get_toc())] == main.get_toc()
    assert main.get_toc()[-1] == [1, "References", 9]
    tail = full.get_toc()[len(main.get_toc()):]
    assert tail[0] == [1, "Supplementary Material", pos+1]
    assert len(tail) == len(order)+1
    locations = {}
    labels = list("ABCDEFGHIJKLMN") + ["N.1","N.2","N.3"] + ["O","O.1","O.2","O.3","O.4","O.5"] + list("PQRSTUVWXYZ") + ["Z.1","Z.2","Z.3","AA","AB","AC"]
    assert len(labels) == len(order) == 40
    assert order[14:23]==["clock", "review", "allowance", "confirmation", "writer-list", "writer-change", "reuse", "fit", "weighting"]
    for i, (level, title, pg) in enumerate(tail[1:]):
        letter = labels[i]
        assert level == (3 if "." in letter else 2) and title.startswith(letter+" ") and pg == pos+i+1
        locations[letter] = pg-1
        for num in re.findall(r"(?m)^Table S(\d+)\. ", full[pg-1].get_text()):
            locations["S"+num] = pg-1
    stub = REPO + "/blob/main/paper/supp/"
    def pointers(doc, short):
        rows = Counter()
        for page in doc:
            for link in page.get_links():
                if short:
                    source = link.get("uri", "")
                    if not source.startswith(stub):
                        continue
                elif not link.get("nameddest", "").startswith(("appendix.", "table.supp.", "subsection.Z.", "subsection.N.", "subsection.O.")):
                    continue
                text = page.get_textbox(link["from"]).strip(" \n.,()\u2013")
                target = locations[text]
                if short:
                    assert source == stub + order[target-pos] + ".tex", (text, source)
                else:
                    assert link["page"] == target, (text, page.number+1, link["page"]+1)
                if page.number < 8:
                    rows[page.number, text] += 1
        return rows
    external, internal = pointers(main, True), pointers(full, False)
    assert external == internal and sum(internal.values()) >= 15
    print(len(order), "supplement bookmarks and", sum(internal.values()),
          "article pointers checked against the source files and printed page numbers.")


def main():
    check_kit()
    bib, occurrences = contexts()
    assert (PAPER/"reference_links.tex").read_bytes().replace(b"\r\n",b"\n") == links(bib)
    appendix = len(re.findall(r"(?m)^\\input\{supp/", (PAPER/"supplement.tex").read_text(encoding="utf8")))
    with pdf.open(PAPER/"main.pdf") as main, pdf.open(PAPER/"full.pdf") as full:
        assert len(bib)==33 and len(occurrences)==43
        assert len(main)==10 and len(full)==50
        assert REPO+"/releases/tag/writer-lists-v1" in {v.get("uri") for v in full[28].get_links()}
        assert REPO+"/releases/tag/second-lists-v1" in {v.get("uri") for v in full[48].get_links()}
        check(main, bib, occurrences, 0)
        check(full, bib, occurrences, appendix)
        navigation(main, full)
        restatement(full)
        for i in range(8):
            assert main[i].get_text() == full[i].get_text(), i+1
            assert main[i].get_pixmap().digest == full[i].get_pixmap().digest, i+1
        print("The first eight pages of both PDFs match in text and rendering.")
    with pdf.open(PAPER/"proof_audit_report.pdf") as note:
        assert len(note) == 2 and check_fonts(note)
        print("Two-page proof note and embedded fonts checked.")


if __name__ == "__main__":
    main()
