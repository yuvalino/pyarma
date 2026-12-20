"""Build a web page from the output of ``tools/mcp_gallery.py``.

    python tools/gallery_page.py out/gallery [--site out/gallery/site]

Writes ``index.html`` plus one JPEG per image into the site folder.  Needs Pillow.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

SECTIONS = {
    "inspect": ("Look before rendering",
                "Four calls that return text only. pyarma's format readers answer them from the files on disk in "
                "milliseconds, so an agent can decide what is worth a picture."),
    "fast": ("pyarma's own renderer",
             "A headless GPU renderer inside the server process. No window opens. It draws terrain, roads and "
             "objects from the same parsed data, and answers in about a second once the world is loaded."),
    "object": ("The real engine, one model at a time",
               "The server starts the game executable in its editor-viewer mode and talks to it the way the "
               "model editor does: numbered window messages, with the model bytes passed in shared memory. "
               "Screenshots are taken from the viewer's window."),
    "terrain": ("The real engine, a piece of terrain",
                "A second viewer is connected the way the terrain editor connects: two pipes carrying small "
                "binary records. pyarma streams heights and objects for a square of the map, then edits the "
                "scene with single records."),
    "multi": ("Several viewers in one session",
              "Each viewer is an instance with an id. One session can hold several and address them separately "
              "or together."),
}

CSS = """
:root{
  /* layout: one reading column, each call is a two-part row (what was asked / what came back) */
  --paper:#f2f4f1; --panel:#ffffff; --ink:#18201c; --muted:#5b6660; --line:#d5dbd6;
  --accent:#1c6e7d; --accent-ink:#ffffff; --time:#9a5b12; --code:#eef1ee;
  --display:"IBM Plex Sans Condensed","Arial Narrow",sans-serif;
  --body:"IBM Plex Sans",system-ui,sans-serif; --mono:"IBM Plex Mono",ui-monospace,Consolas,monospace;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --paper:#121715; --panel:#1a211e; --ink:#e4eae6; --muted:#98a49d; --line:#2c3632;
  --accent:#5fb6c4; --accent-ink:#08181b; --time:#e0a85a; --code:#141a18; color-scheme:dark; } }
:root[data-theme="dark"]{
  --paper:#121715; --panel:#1a211e; --ink:#e4eae6; --muted:#98a49d; --line:#2c3632;
  --accent:#5fb6c4; --accent-ink:#08181b; --time:#e0a85a; --code:#141a18; color-scheme:dark; }
*{box-sizing:border-box}
html{background:var(--paper)}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 var(--body)}
main{max-width:1180px;margin:0 auto;padding:40px 20px 80px;display:flex;flex-direction:column;gap:56px}
h1,h2,h3{font-family:var(--display);text-wrap:balance;margin:0;line-height:1.15}
h1{font-size:2.5rem;font-weight:600;letter-spacing:-.01em}
h2{font-size:1.7rem;font-weight:600}
h3{font-size:1.2rem;font-weight:600}
p{margin:0;max-width:68ch}
.lede{color:var(--muted);font-size:1.1rem;margin-top:12px}
header .facts{display:flex;flex-wrap:wrap;gap:10px 28px;margin-top:22px;font-family:var(--mono);font-size:.85rem;color:var(--muted)}
header .facts b{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
nav{display:flex;flex-wrap:wrap;gap:8px;margin-top:22px}
nav a{font-family:var(--mono);font-size:.8rem;text-decoration:none;color:var(--accent);border:1px solid var(--line);
  padding:5px 10px;border-radius:3px;background:var(--panel)}
nav a:hover,nav a:focus-visible{border-color:var(--accent);outline:none}
.flow{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:20px}
.flow div{background:var(--panel);border:1px solid var(--line);border-top:3px solid var(--accent);padding:14px;
  font-size:.9rem;color:var(--muted)}
.flow b{display:block;color:var(--ink);font-family:var(--display);font-size:1.05rem;margin-bottom:4px}
.flow code{font-family:var(--mono);font-size:.78rem;color:var(--accent)}
section{display:flex;flex-direction:column;gap:22px}
section>p{color:var(--muted)}
.call{background:var(--panel);border:1px solid var(--line);display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr)}
.call.text{grid-template-columns:minmax(0,1fr)}
.ask{padding:18px 20px;display:flex;flex-direction:column;gap:12px;min-width:0}
.ask p{font-size:.93rem;color:var(--muted)}
.meta{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline;font-family:var(--mono);font-size:.78rem}
.tool{background:var(--accent);color:var(--accent-ink);padding:2px 8px;border-radius:3px}
.secs{color:var(--time);font-variant-numeric:tabular-nums}
.n{color:var(--muted)}
pre{margin:0;background:var(--code);border:1px solid var(--line);padding:10px 12px;font:12px/1.5 var(--mono);
  overflow-x:auto;white-space:pre-wrap;word-break:break-word;max-height:260px;overflow-y:auto}
.lbl{font-family:var(--mono);font-size:.7rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.shot{min-width:0;background:var(--code);border-left:1px solid var(--line);display:flex;align-items:center}
.shot a{display:block;width:100%}
.shot img{display:block;width:100%;height:auto;max-width:100%}
.err pre{border-color:#b3261e}
table{border-collapse:collapse;width:100%;font-size:.88rem}
.tablewrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line)}
th,td{text-align:left;padding:7px 12px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-family:var(--mono);font-size:.72rem;letter-spacing:.05em;text-transform:uppercase;color:var(--muted)}
td:first-child{font-family:var(--mono);font-size:.8rem;color:var(--accent);white-space:nowrap}
.notes{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.notes div{background:var(--panel);border:1px solid var(--line);padding:14px 16px;font-size:.92rem;color:var(--muted)}
.notes b{color:var(--ink);display:block;margin-bottom:4px}
@media (max-width:820px){
  h1{font-size:1.9rem} .flow{grid-template-columns:repeat(2,minmax(0,1fr))}
  .call{grid-template-columns:minmax(0,1fr)} .shot{border-left:0;border-top:1px solid var(--line)}
  .notes{grid-template-columns:minmax(0,1fr)} }
@media (max-width:460px){ .flow{grid-template-columns:minmax(0,1fr)} }
"""


def esc(s) -> str:
    return html.escape(str(s))


def short_json(obj, limit: int = 900) -> str:
    def trim(v, depth=0):
        if isinstance(v, dict):
            return {k: trim(x, depth + 1) for k, x in v.items()}
        if isinstance(v, list):
            keep = 3 if depth else 4
            out = [trim(x, depth + 1) for x in v[:keep]]
            if len(v) > keep:
                out.append(f"... {len(v) - keep} more")
            return out
        if isinstance(v, float):
            return round(v, 3)
        return v
    s = json.dumps(trim(obj), indent=1)
    return s if len(s) <= limit else s[:limit].rstrip() + "\n ..."


def build(src: Path, site: Path, notes_file: Path | None) -> Path:
    from PIL import Image
    m = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    site.mkdir(parents=True, exist_ok=True)
    entries = m["entries"]
    notes = json.loads(notes_file.read_text(encoding="utf-8")) if notes_file and notes_file.exists() else {}
    total = sum(e["seconds"] for e in entries)
    n_img = sum(len(e["images"]) for e in entries)

    parts = []
    order = [s for s in SECTIONS if any(e["section"] == s for e in entries)]
    for sec in order:
        title, intro = SECTIONS[sec]
        intro = notes.get("sections", {}).get(sec, intro)
        rows = []
        for e in (x for x in entries if x["section"] == sec):
            imgs = []
            for name in e["images"]:
                jpg = Path(name).with_suffix(".jpg").name
                im = Image.open(src / name).convert("RGB")
                im.save(site / jpg, quality=86, optimize=True)
                imgs.append(f'<a href="{esc(jpg)}"><img src="{esc(jpg)}" width="{im.width}" height="{im.height}" '
                            f'loading="lazy" alt="{esc(e["title"])}"></a>')
            err = "error" in e["reply"]
            reply = {k: v for k, v in e["reply"].items() if k != "files"}
            rows.append(
                f'<article class="call{"" if imgs else " text"}{" err" if err else ""}">'
                f'<div class="ask"><div class="meta"><span class="n">{e["n"]:02d}</span>'
                f'<span class="tool">{esc(e["tool"])}</span><span class="secs">{e["seconds"]:.2f} s</span></div>'
                f'<h3>{esc(e["title"])}</h3><p>{esc(e["note"])}</p>'
                f'<span class="lbl">Arguments</span><pre>{esc(short_json(e["arguments"], 500))}</pre>'
                f'<span class="lbl">Reply</span><pre>{esc(short_json(reply))}</pre></div>'
                + (f'<div class="shot">{"".join(imgs)}</div>' if imgs else "") + "</article>")
        parts.append(f'<section id="{sec}"><div><h2>{esc(title)}</h2></div><p>{esc(intro)}</p>{"".join(rows)}</section>')

    tools_rows = "".join(f"<tr><td>{esc(t['name'])}</td><td>{esc((t['description'] or '').split(chr(10))[0])}</td></tr>"
                         for t in m["tools"])
    extra = "".join(f"<div><b>{esc(k)}</b>{esc(v)}</div>" for k, v in notes.get("findings", {}).items())
    nav = "".join(f'<a href="#{s}">{esc(SECTIONS[s][0])}</a>' for s in order) + '<a href="#tools">All tools</a>'
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>pyarma MCP gallery</title>
<meta name="claude:search" content="A gallery of real requests and replies from the pyarma MCP server on vanilla DayZ data. Each entry shows the tool call, the JSON reply and the image returned: model views, Chernarus terrain renders, and screenshots from the engine viewer (Buldozer) including door animation sweeps and live terrain edits. A technical walkthrough with a tool reference table.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans+Condensed:wght@600&family=IBM+Plex+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>{CSS}</style></head>
<body><main>
<header>
<h1>pyarma MCP gallery</h1>
<p class="lede">{esc(notes.get("lede", "Every entry below is a real call to the pyarma MCP server and the reply it returned, on vanilla DayZ data."))}</p>
<div class="facts"><span><b>{len(entries)}</b> calls</span><span><b>{n_img}</b> images</span>
<span><b>{total:.0f} s</b> total</span><span><b>{len(m['tools'])}</b> tools</span>
<span>world <b>ChernarusPlus</b></span></div>
<nav>{nav}</nav>
<div class="flow">
<div><b>AI client</b>Sends a tool call over stdio. One server process per session.</div>
<div><b>pyarma.mcp</b>Checks arguments, holds the session's renderer and viewers, shrinks images. <code>tools.py</code></div>
<div><b>pyarma.core + render</b>Format readers and a headless GPU renderer. Stills in about a second. <code>render_*</code></div>
<div><b>pyarma.buldozer</b>Starts the engine viewer and drives it over pipes or window messages. <code>buldozer_*</code></div>
</div>
</header>
{"".join(parts)}
{f'<section id="findings"><div><h2>What testing showed</h2></div><div class="notes">{extra}</div></section>' if extra else ''}
<section id="tools"><div><h2>All tools</h2></div>
<p>Each reply is one compact JSON block, followed by an image when there is one. Images are reduced for inline use and the full-size file path is in the reply.</p>
<div class="tablewrap"><table><thead><tr><th>Tool</th><th>What it does</th></tr></thead><tbody>{tools_rows}</tbody></table></div>
</section>
</main></body></html>"""
    out = site / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src")
    ap.add_argument("--site", default=None)
    ap.add_argument("--notes", default=None, help="JSON with optional lede, sections{}, findings{}")
    a = ap.parse_args(argv)
    src = Path(a.src)
    print(build(src, Path(a.site) if a.site else src / "site", Path(a.notes) if a.notes else src / "notes.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
