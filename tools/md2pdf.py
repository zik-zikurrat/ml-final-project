"""Convert a Markdown report (with $...$ / $$...$$ LaTeX math and local images) to PDF.

Usage: python tools/md2pdf.py report.md [out.pdf]
Math is rendered by KaTeX inside headless Google Chrome, which then prints the page to PDF.
"""
import pathlib
import re
import subprocess
import sys

import markdown

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
@page {{ size: A4; margin: 18mm 16mm; }}
body {{ font-family: "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111; }}
h1 {{ font-size: 20pt; margin: 0 0 4pt; }}
h2 {{ font-size: 14.5pt; border-bottom: 1px solid #bbb; padding-bottom: 2pt; margin-top: 18pt; }}
h3 {{ font-size: 12pt; margin-top: 12pt; }}
h1, h2, h3 {{ break-after: avoid; page-break-after: avoid; }}
img {{ max-width: 100%; display: block; margin: 8pt auto; page-break-inside: avoid; }}
table {{ border-collapse: collapse; margin: 8pt 0; font-size: 9.5pt; page-break-inside: avoid; }}
th, td {{ border: 1px solid #999; padding: 3pt 7pt; text-align: center; }}
th {{ background: #eee; }}
pre {{ background: #f5f5f5; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; border-radius: 3px; }}
code {{ font-family: Menlo, monospace; font-size: 9pt; }}
.titlebox {{ border: 1px solid #333; padding: 8pt 12pt; margin-bottom: 14pt; }}
.titlebox p {{ margin: 2pt 0; }}
blockquote {{ border-left: 3px solid #888; margin: 6pt 0; padding: 2pt 10pt; color: #333; background:#fafafa; }}
.katex-display {{ margin: 6pt 0; }}
</style></head>
<body>
{body}
<script>
renderMathInElement(document.body, {{
  delimiters: [{{left: "$$", right: "$$", display: true}}, {{left: "$", right: "$", display: false}}],
  throwOnError: false
}});
</script>
</body></html>
"""


def convert(md_path: pathlib.Path, pdf_path: pathlib.Path) -> None:
    text = md_path.read_text(encoding="utf-8")
    # Protect math from the Markdown parser (underscores, asterisks, backslashes).
    stash = []

    def keep(m):
        stash.append(m.group(0))
        return f"@@MATH{len(stash) - 1}@@"

    text = re.sub(r"\$\$.+?\$\$", keep, text, flags=re.DOTALL)
    text = re.sub(r"(?<!\\)\$[^$\n]+?\$", keep, text)
    html = markdown.markdown(text, extensions=["tables", "fenced_code", "md_in_html"])
    html = re.sub(r"@@MATH(\d+)@@", lambda m: stash[int(m.group(1))].replace("&", "&amp;")
                  .replace("<", "&lt;").replace(">", "&gt;"), html)
    html_path = md_path.with_suffix(".html")
    html_path.write_text(TEMPLATE.format(body=html), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", "--virtual-time-budget=15000",
                    f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
                   check=True, capture_output=True)
    html_path.unlink()
    print("wrote", pdf_path)


if __name__ == "__main__":
    src = pathlib.Path(sys.argv[1])
    dst = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".pdf")
    convert(src, dst)
