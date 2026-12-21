"""Build the public GitHub Pages copy of the results page: site/ (on the daily branch) -> docs/.

The daily scorecard run commits the newest page and data to site/ on the `results-draft` branch.
GitHub Pages serves main's docs/ folder, so this script copies that site/ into docs/ and makes two
changes to index.html:
  - the masthead links point at the four public contest pages (not the private claude.ai copies),
    the footer links this repository, and the tab title matches the other contest pages;
  - the page's data files (scorecard.json, map_2026.json, borders.json) are fetched live from
    site/ on `results-draft`, so the public page shows each day's forecasts without a rebuild.
    The copies in docs/ are a fallback if that fetch fails.
Nothing in the daily run changes. Rerun this only when the page itself (not its data) changes:

    python src/build_public_page.py            # copies from origin/results-draft
    python src/build_public_page.py --ref main # or any other git ref
"""
import argparse, re, subprocess
from pathlib import Path

REPO = "WeBuildDatabases/will_it_snow_for_the_holidays_2026-"
PAGES = [("White Christmas", "https://webuilddatabases.github.io/will_it_snow_for_the_holidays_2026-/"),
         ("Snow Showdown", "https://webuilddatabases.github.io/autofit-snow-fall/"),
         ("Thinking Budget", "https://webuilddatabases.github.io/tabpfn-advent-thinking-budget/"),
         ("Sprig", "https://webuilddatabases.github.io/tabpfn-advent-sprig-agent/")]
FOOTER = 'Winter Almanac &nbsp; / &nbsp; Advent of TabPFN · December 2026'


def nav(current):
    cur = ' aria-current="page"'
    links = "".join(f'<a href="{u}"{cur if n == current else ""}>{n}</a>' for n, u in PAGES)
    return f'<nav class="links" aria-label="Winter Almanac pages">{links}</nav>'


def live_fetch(branch):
    base = f"https://raw.githubusercontent.com/{REPO}/{branch}/site/"
    return ("<script>/* Data files load live from the daily branch; the copies next to this page are the fallback. */\n"
            f"(function(){{var LIVE={base!r},f0=window.fetch.bind(window);window.fetch=function(u,o){{"
            "if(typeof u==='string'&&/^[\\w.-]+\\.json$/.test(u)){return f0(LIVE+u,{cache:'no-cache'})"
            ".then(function(r){return r.ok?r:f0(u,o);}).catch(function(){return f0(u,o);});}return f0(u,o);};})();</script>\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="origin/results-draft")
    ap.add_argument("--branch", default="results-draft", help="branch the live page data is read from")
    a = ap.parse_args()
    out = Path("docs"); out.mkdir(exist_ok=True)
    files = subprocess.run(["git", "ls-tree", "--name-only", f"{a.ref}:site"], capture_output=True, text=True, check=True).stdout.split()
    for name in files:
        data = subprocess.run(["git", "show", f"{a.ref}:site/{name}"], capture_output=True, check=True).stdout
        (out / name).write_bytes(data)
    html = (out / "index.html").read_text()
    html, n = re.subn(r'<nav class="links"[^>]*>.*?</nav>', nav("White Christmas"), html, count=1, flags=re.S)
    assert n == 1, "masthead links not found"
    assert FOOTER in html, "footer not found"
    html, n = re.subn(r"<title>[^<]*</title>", "<title>White Christmas | Winter Almanac</title>", html, count=1)
    assert n == 1, "title not found"
    html = html.replace(FOOTER, FOOTER + f' &nbsp; / &nbsp; <a href="https://github.com/{REPO}" style="color:inherit">Code and data on GitHub</a>', 1)
    head = html.lower().find("<head>")
    i = head + len("<head>") if head >= 0 else 0
    html = html[:i] + "\n" + live_fetch(a.branch) + html[i:]
    (out / "index.html").write_text(html)
    (out / ".nojekyll").write_text("")
    print(f"wrote docs/ ({len(files)} files from {a.ref}:site)")


if __name__ == "__main__":
    main()
