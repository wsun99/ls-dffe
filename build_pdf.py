"""
Builds LS_DFFE_Manuscript.pdf from LS_DFFE_Manuscript.md.

Markdown -> HTML (markdown-it-py, with $...$ / $$...$$ math kept intact), math typeset by KaTeX in the
browser, then printed to PDF by headless Chrome. Figures are referenced relative to the manuscript
(figures/*.svg) and stay vector graphics in the PDF.

Usage:
  python build_pdf.py                      # -> LS_DFFE_Manuscript.pdf (and a .html next to it, for inspection)
  python build_pdf.py --chrome chromium    # another Chrome/Chromium binary

Needs: markdown-it-py, mdit-py-plugins, a Chrome/Chromium binary, and network access to cdn.jsdelivr.net
(KaTeX).
"""
import argparse
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"

CSS = """
@page { size: A4; margin: 20mm 20mm 22mm 20mm;
        @bottom-center { content: counter(page); font: 9pt "Liberation Serif", serif; color: #666; } }
html { font-size: 10.5pt; }
body { font-family: "Liberation Serif", "Times New Roman", serif; line-height: 1.55; color: #111; margin: 0; }
h1 { font-size: 1.6em; text-align: center; line-height: 1.25; margin: 0.4em 0 0.6em; }
h2 { font-size: 1.4em; border-bottom: 1px solid #999; padding-bottom: 0.15em; margin: 1.3em 0 0.6em;
     break-after: avoid; }
h3 { font-size: 1.2em; margin: 1.1em 0 0.4em; break-after: avoid; }
h4 { font-size: 1.05em; margin: 1em 0 0.3em; break-after: avoid; }
p { margin: 0.45em 0 0.7em; text-align: left; orphans: 3; widows: 3; }
hr { border: none; border-top: 1px solid #bbb; margin: 1.4em 0; }
code { font-family: "Liberation Mono", monospace; font-size: 0.85em; background: #f2f2f2; padding: 0.05em 0.3em;
       border-radius: 3px; }
blockquote { margin: 0.8em 0 0.8em 1.2em; padding: 0.5em 1em; border-left: 4px solid #999; background: #f4f4f4; }
blockquote p { margin: 0.2em 0; }
ul, ol { margin: 0.4em 0 0.7em; padding-left: 1.8em; }
li { margin: 0.25em 0; }
table { border-collapse: collapse; width: 100%; margin: 0.6em 0 1.1em; font-family: "Liberation Sans", Arial,
        sans-serif; font-size: 7.2pt; line-height: 1.3; border-top: 1.2px solid #222; border-bottom: 1.2px solid #222;
        break-inside: auto; }
thead th { border-bottom: 1px solid #222; background: #f3f3f3; font-weight: bold; }
th, td { padding: 0.35em 0.4em; vertical-align: middle; }
td:nth-child(n+3) { white-space: nowrap; }  /* numbers (mean ± sd) stay on one line */
tbody tr { border-top: 1px solid #ddd; break-inside: avoid; }
tbody tr:first-child { border-top: none; }
img { display: block; max-width: 100%; margin: 0.8em auto 0.3em; break-inside: avoid; }
p:has(> img) { break-inside: avoid; break-after: avoid; margin-bottom: 0; }
.katex { font-size: 1.05em; }
.katex-display { margin: 0.8em 0; overflow: hidden; }
table .katex { font-size: 1em; }
"""

RENDER_JS = """
document.querySelectorAll(".math").forEach(function (el) {
  var display = el.classList.contains("block");
  try {
    katex.render(el.textContent, el, {displayMode: display, throwOnError: true, strict: "ignore"});
  } catch (e) {
    el.style.color = "red";
    document.body.setAttribute("data-math-errors", (+document.body.getAttribute("data-math-errors") || 0) + 1);
    console.error("KaTeX: " + e.message + " in: " + el.textContent);
  }
});
document.body.setAttribute("data-math-done", "1");
"""


def render_html(md_text: str, title: str) -> str:
    md = MarkdownIt("commonmark", {"html": False, "typographer": False}).enable("table")
    md.use(dollarmath_plugin, allow_space=True, double_inline=True)

    def math_inline(self, tokens, idx, options, env):
        return f'<span class="math inline">{html.escape(tokens[idx].content)}</span>'

    def math_block(self, tokens, idx, options, env):
        return f'<div class="math block">{html.escape(tokens[idx].content)}</div>\n'

    md.add_render_rule("math_inline", math_inline)
    md.add_render_rule("math_inline_double", math_block)
    md.add_render_rule("math_block", math_block)
    md.add_render_rule("math_block_label", math_block)
    body = md.render(md_text)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<link rel="stylesheet" href="{KATEX}/katex.min.css">
<style>{CSS}</style></head>
<body>
{body}
<script src="{KATEX}/katex.min.js"></script>
<script>{RENDER_JS}</script>
</body></html>
"""


def find_chrome(preferred=None):
    for name in [preferred] if preferred else ["google-chrome", "chromium", "chromium-browser", "chrome"]:
        if name and shutil.which(name):
            return shutil.which(name)
    raise SystemExit("no Chrome/Chromium found; pass --chrome")


def main():
    ap = argparse.ArgumentParser(description="Build the manuscript PDF.")
    ap.add_argument("--src", default="LS_DFFE_Manuscript.md")
    ap.add_argument("--out", default=None, help="default: <src>.pdf")
    ap.add_argument("--chrome", default=None)
    args = ap.parse_args()

    src = Path(args.src).resolve()
    out = Path(args.out).resolve() if args.out else src.with_suffix(".pdf")
    text = src.read_text(encoding="utf-8")
    title = next((l[2:].strip() for l in text.splitlines() if l.startswith("# ")), src.stem)
    # The HTML sits next to the manuscript so relative figure paths resolve.
    html_path = src.with_suffix(".html")
    html_path.write_text(render_html(text, title), encoding="utf-8")

    with tempfile.TemporaryDirectory() as profile:
        cmd = [find_chrome(args.chrome), "--headless=new", "--disable-gpu", "--no-sandbox",
               f"--user-data-dir={profile}", "--no-pdf-header-footer", "--virtual-time-budget=20000",
               "--run-all-compositor-stages-before-draw", f"--print-to-pdf={out}", html_path.as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
        # Report KaTeX failures (red formulas) by dumping the rendered DOM.
        dom = subprocess.run(cmd[:-2] + ["--dump-dom", html_path.as_uri()], check=True, capture_output=True,
                             text=True, timeout=180).stdout
    body_tag = re.search(r"<body[^>]*>", dom)
    body_tag = body_tag.group(0) if body_tag else ""
    if 'data-math-done="1"' not in body_tag:
        raise SystemExit("KaTeX did not run (offline?); the PDF would show raw TeX")
    if "data-math-errors" in body_tag:
        raise SystemExit("some formulas failed to typeset (shown in red); see the console of " + str(html_path))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
