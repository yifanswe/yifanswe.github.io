#!/usr/bin/env python3
"""Build the 「大模型原理与基础设施」(llm-fundamentals) section.

Source:  tools/llm_fundamentals/src/NN-slug.md   (front matter + Markdown + $math$)
Output:  llm-fundamentals/<slug>/index.html and zh/llm-fundamentals/<slug>/index.html
         llm-fundamentals/index.html and zh/llm-fundamentals/index.html (section landing)

Front matter (first lines, until a line '---'):
    title: 文章标题
    desc: 一句话描述
    date: 2026/12/26

Math: $inline$ and $$display$$ are protected from Markdown and rendered client side by
vendored KaTeX (/vendor/katex). Fenced code and inline `code` are never treated as math.
Links between articles: write [text](04-inference.md) - rewritten to the live URL.
Interactive figures: raw HTML <div class="viz" id="..."></div> plus
<script src="/llm-fundamentals/assets/xxx.js"></script> inside the Markdown.

Usage:  python tools/llm_fundamentals/build.py      (needs python-markdown)
"""
import html
import textwrap
import re
from pathlib import Path

import markdown

REPO = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parent / "src"
SLUG = "llm-fundamentals"
SECTION_TITLE = "大模型原理与基础设施"
SECTION_DESC = ("给多年没碰线性代数的资深工程师：两周（每天约 6 小时）从注意力机制学到训练与推理基础设施，"
                "再到 2026 年生产模型实际使用的长上下文架构。")

HEAD = """<!DOCTYPE html>
<html lang="zh">
<head>
<script>
(function(){{var K='siteLang',p=location.pathname,z=(p==='/zh/'||p.lastIndexOf('/zh/',0)===0),s=null;try{{s=sessionStorage.getItem(K);}}catch(e){{}}if(s==='zh'&&!z){{location.replace('/zh'+(p==='/'?'/':p)+location.hash);return;}}if(s==='en'&&z){{location.replace((p.replace(/^\\/zh/,'')||'/')+location.hash);return;}}if(s===null&&z){{try{{sessionStorage.setItem(K,'zh');}}catch(e){{}}}}}})();function switchLang(t){{try{{sessionStorage.setItem('siteLang',t);}}catch(e){{}}var p=location.pathname,z=(p==='/zh/'||p.lastIndexOf('/zh/',0)===0);if(t==='zh'&&!z)location.href='/zh'+(p==='/'?'/':p);else if(t==='en'&&z)location.href=(p.replace(/^\\/zh/,'')||'/');else location.reload();}}
</script>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} — Yifan Li</title>
    <link rel="stylesheet" href="/css/style.css">
    <link rel="shortcut icon" type="image/x-icon" href="/images/favicon.ico" />
    <link rel="stylesheet" href="/css/style/monokai-sublime.min.css">
    <link rel="stylesheet" href="https://use.fontawesome.com/releases/v5.6.3/css/all.css" crossorigin="anonymous">
    <link rel="stylesheet" href="/vendor/katex/katex.min.css">
    <link rel="stylesheet" href="/llm-fundamentals/assets/llm.css">
    <script src="/js/jquery.min.js"></script>
    <script src="/js/highlight.min.js"></script>
    <script src="/js/highlight-init.js"></script>
    <script defer src="/vendor/katex/katex.min.js"></script>
    <script defer src="/vendor/katex/auto-render.min.js"></script>
    <script defer src="/llm-fundamentals/assets/math-init.js"></script>
<style>
@media (max-width: 640px) {{
  .article-content figure {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
  .article-content figure > svg {{ min-width: 560px; height: auto; }}
  .article-content .viz {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
  .article-content .viz svg {{ min-width: 560px; }}
}}
</style>
</head>
<body>
<div class="container">
    <div class="topbar">
        <div class="topbar-brand"><a href="{home}">Yifan Li</a></div>
        <nav class="topbar-nav">
            <a href="{home}">Home</a>
            <a href="{sec}">{section_title}</a>
            <a target="_blank" rel="noopener" href="https://github.com/Folobe26">GitHub</a>
            <a href="javascript:void(0)" class="lang-toggle" onclick="switchLang('{other}')">{other_label}</a>
            </nav>
    </div>
"""

FOOT = """    <div class="footer">
        <a href="#">© 2018–2026 Yifan Li</a>
    </div>
</div>
<button class="totop" onclick="window.scrollTo({top:0,behavior:'smooth'})">↑ Top</button>
<script src="/js/totop.js"></script>
<script src="/js/toc.js"></script>
</body>
</html>
"""


def parse(path):
    text = path.read_text(encoding="utf-8")
    meta, body = {}, text
    if text.startswith("---\n"):
        fm, body = text[4:].split("\n---\n", 1)
        for line in fm.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    slug = re.sub(r"^\d+[a-z]?-", "", path.stem)
    return {"file": path.name, "slug": slug, "order": path.stem.split("-")[0],
            "title": meta.get("title", slug), "desc": meta.get("desc", ""),
            "date": meta.get("date", "2026/12/26"), "body": body}


def render_md(body, docs, prefix):
    stash = []

    def keep(s):
        stash.append(s)
        return f"\x00{len(stash) - 1}\x00"

    # 1) fenced code: leave for markdown, but shield its contents from math detection
    codes = []

    def keep_code(m):
        codes.append(m.group(0))
        return f"\x01{len(codes) - 1}\x01"

    body = re.sub(r"```.*?```", keep_code, body, flags=re.S)
    body = re.sub(r"`[^`\n]+`", keep_code, body)
    # 2) math
    body = re.sub(r"\$\$(.+?)\$\$", lambda m: keep("$$" + html.escape(m.group(1), quote=False) + "$$"), body, flags=re.S)
    body = re.sub(r"(?<![\\$])\$([^\$\n]+?)\$", lambda m: keep("\\(" + html.escape(m.group(1), quote=False) + "\\)"), body)
    body = re.sub(r"\x01(\d+)\x01", lambda m: codes[int(m.group(1))], body)
    # 3) cross links
    by_file = {d["file"]: d for d in docs}

    def link(m):
        f, anchor = m.group(1), m.group(2) or ""
        d = by_file.get(f)
        if not d:
            raise SystemExit(f"broken cross link to {f}")
        return f"]({prefix}/{SLUG}/{d['slug']}/{anchor})"

    body = re.sub(r"\]\(([0-9]{2}[a-z]?-[\w-]+\.md)(#[^)]*)?\)", link, body)
    # 4) <details> blocks (often indented inside list items): render their inner Markdown
    #    separately so code blocks / bold / links inside collapsed solutions work everywhere.
    def details(m):
        indent, attrs, summary, inner = m.group(1), m.group(2), m.group(3), m.group(4)
        inner = textwrap.dedent(inner.strip("\n").expandtabs()) if inner.strip() else ""
        lines = inner.split("\n")
        if lines and lines[0].strip() and not lines[0].startswith(" "):
            inner = lines[0] + "\n" + textwrap.dedent("\n".join(lines[1:]))
        attrs = re.sub(r'\s*markdown="1"', "", attrs)
        rendered = markdown.markdown(inner, extensions=["extra", "sane_lists"])
        if prefix:
            rendered = re.sub(r'href="/(?!zh/)(?=llm-fundamentals/(?!code/|assets/))', 'href="/zh/', rendered)
        return indent + keep(f"<details{attrs}><summary>{summary}</summary>\n{rendered}\n</details>")

    _dre = re.compile(r"^([ \t]*)<details([^>]*)>\s*<summary>(.*?)</summary>(.*?)</details>[ \t]*$", re.S | re.M)
    _parts, _pos = [], 0
    for _m in list(_dre.finditer(body)):
        _parts.append(body[_pos:_m.start()])
        _parts.append(details(_m))
        _pos = _m.end()
    body = "".join(_parts) + body[_pos:]
    out = markdown.markdown(body, extensions=["extra", "toc", "sane_lists"])
    out = re.sub(r"<p>(\x00\d+\x00)</p>", r"\1", out)
    if prefix:
        out = re.sub(r'href="/(?!zh/)(?=llm-fundamentals/(?!code/|assets/))', 'href="/zh/', out)
    while "\x00" in out:
        out = re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], out)
    return out


def page(doc, docs, zh):
    prefix = "/zh" if zh else ""
    i = docs.index(doc)
    nav = []
    if i > 0:
        p = docs[i - 1]
        nav.append(f'<a href="{prefix}/{SLUG}/{p["slug"]}/">← 上一篇：{html.escape(p["title"])}</a>')
    if i + 1 < len(docs):
        n = docs[i + 1]
        nav.append(f'<a href="{prefix}/{SLUG}/{n["slug"]}/">下一篇：{html.escape(n["title"])} →</a>')
    navhtml = '<div class="llm-pager">' + "".join(nav) + "</div>"
    head = HEAD.format(title=html.escape(doc["title"]), home=prefix + "/", sec=f"{prefix}/{SLUG}/",
                       section_title=SECTION_TITLE, other="en" if zh else "zh",
                       other_label="English" if zh else "中文")
    return head + f"""    <div class="article">
        <a class="article-back" href="{prefix}/{SLUG}/">← 返回 {SECTION_TITLE}</a>
        <h1 class="article-title">{html.escape(doc["title"])}</h1>
        <div class="article-meta">
            <i class="fas fa-edit"></i> {doc["date"]} &nbsp;·&nbsp; {SECTION_TITLE} · 第 {doc["order"]} 篇
        </div>
        <details class="toc-inline toc" open>
            <summary>目录</summary>
            <nav id="toc-nav-inline"></nav>
        </details>
        <aside class="toc-sticky toc">
            <div class="toc-title">目录</div>
            <nav id="toc-nav"></nav>
        </aside>
        <div class="article-content">
{render_md(doc["body"], docs, prefix)}
{navhtml}
        </div>
    </div>
""" + FOOT


def landing(docs, zh):
    prefix = "/zh" if zh else ""
    items = "\n".join(
        f'            <a href="{prefix}/{SLUG}/{d["slug"]}/" class="post-item"><span class="post-title">{d["order"]} · {html.escape(d["title"])}<br>'
        f'<span style="color:var(--text-muted);font-weight:400;font-size:13px;font-family:var(--font-sans)">{html.escape(d["desc"])}</span></span>'
        f'<span class="post-date">{d["date"]}</span></a>' for d in docs)
    head = HEAD.format(title=SECTION_TITLE, home=prefix + "/", sec=f"{prefix}/{SLUG}/", section_title=SECTION_TITLE,
                       other="en" if zh else "zh", other_label="English" if zh else "中文")
    return head + f"""    <div class="article">
        <a class="article-back" href="{prefix}/">← Back to Home</a>
        <h1 class="article-title">{SECTION_TITLE}</h1>
        <div class="article-meta"><i class="fas fa-edit"></i> {max(d["date"] for d in docs)}</div>
        <div class="article-content">
            <p>{SECTION_DESC}</p>
            <p>建议按编号顺序阅读。每篇末尾有动手练习；配套代码在 <a href="https://github.com/Folobe26/yifanswe.github.io/tree/master/llm-fundamentals/code">llm-fundamentals/code</a>，在 Mac（Apple Silicon）上可运行。需要 NVIDIA GPU 的部分标注为 TODO。</p>
        </div>
        <div class="posts">
{items}
        </div>
    </div>
""" + FOOT


def main():
    docs = sorted((parse(p) for p in SRC.glob("[0-9][0-9]*-*.md")), key=lambda d: d["order"])
    for zh in (False, True):
        root = REPO / ("zh" if zh else "") / SLUG
        for d in docs:
            out = root / d["slug"] / "index.html"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(page(d, docs, zh), encoding="utf-8")
        (root / "index.html").write_text(landing(docs, zh), encoding="utf-8")
    print(f"built {len(docs)} articles x 2 languages")


if __name__ == "__main__":
    main()
