"""Fill the interim-report template with the real results.

    python scripts/build_report.py --repo https://github.com/<user>/<repo>

Reads runs/results.json (made by `python -m src.results`) and the figures in runs/,
and writes report/Milestone2_Interim_Report.docx. Anything that could not be filled
stays highlighted in yellow and is listed at the end, so nothing is missed.
"""
import argparse, json, os, re, sys

from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Cm

TOKEN = re.compile(r"\{\{([^}]+)\}\}")


def paragraphs(doc):
    yield from doc.paragraphs
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                yield from cell.paragraphs


def fill(doc, values, missing):
    for p in paragraphs(doc):
        if "{{" not in p.text:
            continue
        # figure placeholder: the paragraph holds only {{FIG:path|width_cm}}
        m = re.fullmatch(r"\{\{FIG:(.+)\|([\d.]+)\}\}", p.text.strip())
        if m:
            path = m.group(1)
            if os.path.exists(path):
                for r in p.runs[1:]:
                    r._element.getparent().remove(r._element)
                p.runs[0].text = ""; p.runs[0].font.highlight_color = None
                p.runs[0].add_picture(path, width=Cm(float(m.group(2))))
            else:
                missing.append(f"figure {path}")
            continue
        for r in p.runs:
            if "{{" in r.text:
                new = TOKEN.sub(lambda t: values.get(t.group(1), t.group(0)), r.text)
                if new != r.text:
                    r.text = new
                if "{{" not in r.text:
                    r.font.highlight_color = None
                else:
                    missing += TOKEN.findall(r.text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="URL of the code repository")
    ap.add_argument("--template", default="report/Milestone2_Interim_Report_TEMPLATE.docx")
    ap.add_argument("--out", default="report/Milestone2_Interim_Report.docx")
    a = ap.parse_args()
    values = json.load(open("runs/results.json"))
    values["REPO_URL"] = a.repo
    # The figure paths contain {{BEST_RUN}}; resolve it inside the FIG token first.
    doc = Document(a.template)
    for p in paragraphs(doc):
        if "{{FIG:" in p.text and "{{BEST_RUN}}" in p.text:
            txt = p.text.replace("{{BEST_RUN}}", values["BEST_RUN"])
            for r in p.runs[1:]:
                r._element.getparent().remove(r._element)
            p.runs[0].text = txt
    missing = []
    fill(doc, values, missing)
    for t in doc.tables:  # keep every table (and its header) on one page
        for row in t.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    doc.save(a.out)
    print("saved", a.out)
    if missing:
        print("\nNOT READY - these items could not be filled (yellow in the document):")
        for m in dict.fromkeys(missing):
            print("  -", m)
        sys.exit(1)
    print("All values and figures filled.")


if __name__ == "__main__":
    main()
