"""Turn the writer's draft into a paper: numbered IEEE-style citations and references, figures
and tables placed where the writer marked them, and a self-contained HTML rendering.

The writer cites sources by ID ([Sxxxxxxxxxx]) so every citation can be checked against the
retrieved sources; numbering happens only after that check."""
import base64
import datetime as dt
from html import escape
import mimetypes
from pathlib import Path
import re
from urllib.parse import urlsplit

# One source ID, or several in one bracket: [S1a2b3c4d5e] or [S1a2b3c4d5e, S6f7a8b9c0d].
CITATION = re.compile(r"\[(S[A-Za-z0-9]+(?:\s*[,;]\s*S[A-Za-z0-9]+)*)\]")
MARKER = re.compile(r"\[\[([FT]\d+)\]\]")
MONTHS = ("Jan.", "Feb.", "Mar.", "Apr.", "May", "Jun.", "Jul.", "Aug.", "Sep.", "Oct.", "Nov.", "Dec.")
PARTICLES = frozenset(("van", "von", "der", "den", "de", "del", "della", "da", "di", "du", "la", "le", "ter", "ten", "bin", "al"))
ROMAN = ((50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))
IMAGE_TYPES = frozenset((".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"))


def cited_ids(text):
    """Every source ID the text cites, single or grouped."""
    return [sid for group in CITATION.findall(text) for sid in re.split(r"\s*[,;]\s*", group)]


# What a source ID looks like (S and ten hex digits); "[Section 2]" is not one.
SOURCE_ID = re.compile(r"^S[0-9a-f]{10}$")


def drop_unknown_citations(text, known):
    """Remove citations of source IDs that were never retrieved, keeping the known ones of a
    group. Returns (text, removed IDs). One invented ID no longer costs the whole draft."""
    removed = []

    def keep(match):
        ids = re.split(r"\s*[,;]\s*", match[1])
        unknown = [sid for sid in ids if sid not in known and SOURCE_ID.match(sid)]
        if not unknown:
            return match[0]
        removed.extend(unknown)
        kept = [sid for sid in ids if sid not in unknown]
        return f"[{', '.join(kept)}]" if kept else ""
    text = CITATION.sub(keep, text)
    # A removed citation leaves a space before the full stop: "found [S...]." -> "found ."
    return re.sub(r"[ \t]+([.,;:])", r"\1", text) if removed else text, removed


def roman(number):
    out = ""
    for value, letters in ROMAN:
        while number >= value:
            out, number = out + letters, number - value
    return out


def ieee_date(value=None):
    """'Dec. 4, 2026' from an ISO timestamp (today when missing or unreadable)."""
    try:
        day = dt.datetime.fromisoformat(str(value)).date() if value else dt.date.today()
    except ValueError:
        day = dt.date.today()
    return f"{MONTHS[day.month - 1]} {day.day}, {day.year}"


def initials(name):
    """'Yukang Chen' -> 'Y. Chen'; 'Jian-Guang Lou' -> 'J.-G. Lou'; 'Chen, Yukang' -> 'Y. Chen'."""
    name = " ".join(str(name).split())
    if "," in name:
        last, _, first = name.partition(",")
        name = f"{first.strip()} {last.strip()}"
    words = name.split()
    if len(words) < 2:
        return name
    cut = len(words) - 1
    while cut > 1 and words[cut - 1].lower() in PARTICLES:
        cut -= 1
    given, surname = words[:cut], " ".join(words[cut:])
    # Hyphenated given names keep the hyphen: Jian-Guang -> J.-G.
    short = " ".join("-".join(part[0] + "." for part in word.split("-") if part) for word in given)
    return f"{short} {surname}"


def ieee_authors(names):
    names = [initials(n) for n in names or [] if str(n).strip()]
    if not names:
        return ""
    if len(names) > 6:
        return f"{names[0]} et al."
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + ", and " + names[-1]


def quoted_title(title):
    """IEEE puts the comma inside the quotes, unless the title ends in its own punctuation."""
    title = " ".join(str(title).split()).rstrip(".")
    return f"“{title}”" if title[-1:] in "?!" else f"“{title},”"


def ieee_reference(source):
    """One reference in IEEE style, from whatever metadata the source has."""
    title = source.get("title") or "Untitled"
    url = source.get("url") or ""
    if source.get("provider") == "user":
        role = str(source.get("material_role") or "material").replace("_", " ")
        return f"{quoted_title(title)} user-supplied {role}, unverified."
    authors = ieee_authors(source.get("authors"))
    venue, year = (source.get("venue") or "").strip(), source.get("year")
    ids = source.get("external_ids") or {}
    doi = source.get("doi") or ids.get("DOI") or ""
    arxiv = source.get("arxiv_id") or ids.get("ArXiv") or ""
    scholarly = bool(authors or venue or year or doi or arxiv) and source.get("provider") not in ("brave", "web")
    if not scholarly:
        site = urlsplit(url).hostname or "Online"
        site = site[4:] if site.startswith("www.") else site
        head = f"{quoted_title(title)} " if title != url else ""
        return f"{head}{site}. Accessed: {ieee_date(source.get('retrieved'))}. [Online]. Available: {url}"
    parts = []
    if venue and venue.lower() not in ("arxiv", "arxiv.org", "arxiv (cornell university)"):
        parts.append(f"*{venue}*")
        for key, label in (("volume", "vol."), ("issue", "no.")):
            if source.get(key):
                parts.append(f"{label} {source[key]}")
        if pages := str(source.get("pages") or "").strip():
            parts.append(("pp. " if re.search(r"\d\s*[-–]\s*\d", pages) else "p. ") + re.sub(r"\s*[-–]+\s*", "–", pages))
    elif arxiv:
        parts.append(f"arXiv:{arxiv}")
    if year:
        parts.append(str(year))
    if doi:
        parts.append("doi: " + re.sub(r"^https?://(dx\.)?doi\.org/", "", doi))
    reference = (f"{authors}, " if authors else "") + quoted_title(title) + (" " + ", ".join(parts) if parts else "")
    reference = reference.rstrip(",") + "."
    if not doi and url:
        reference += f" [Online]. Available: {url}"
    return reference


def number_citations(text, known):
    """Replace source IDs with [1], [2], ... in order of first citation. Returns (text, order)."""
    order = {}

    def number(match):
        ids = [sid for sid in re.split(r"\s*[,;]\s*", match[1]) if sid in known]
        if not ids:
            return match[0]
        for sid in ids:
            order.setdefault(sid, len(order) + 1)
        return ", ".join(f"[{order[sid]}]" for sid in dict.fromkeys(ids))
    text = CITATION.sub(number, text)
    # IEEE separates adjacent citations: [1][2] -> [1], [2].
    text = re.sub(r"\](?=\[\d+\])", "], ", text)
    return text, order


def references(order, sources):
    """The reference list, in citation order. Each keeps its source ID in an HTML comment, so a
    reader can trace it to sources.json; Markdown viewers do not show the comment."""
    lines = ["## References", ""]
    for sid, number in sorted(order.items(), key=lambda item: item[1]):
        lines += [f"[{number}] {ieee_reference(sources[sid])} <!-- {sid} -->", ""]
    return "\n".join(lines)


def figure_block(label, caption, file):
    # Citations stay in the visible caption: brackets would end the image's alternative text early.
    alt = " ".join(re.sub(r"\[[^\]]*\]", "", caption).split())
    return f"![{label}. {alt}]({file})\n\n*{label}. {caption}*"


def table_block(label, caption, table):
    return f"**{label}.** *{caption}*\n\n{table.strip()}"


def place_artifacts(text, blocks, labels):
    """Put each figure or table where the writer wrote its marker on a line of its own. A marker
    inside a sentence becomes the label ("Fig. 1"), and its figure follows that paragraph unless it is
    placed elsewhere. Figures and tables the writer never mentions go before the Discussion (or at
    the end), so none is lost."""
    placed = set()

    def own_line(match):
        aid = match[1]
        if aid in blocks and aid not in placed:
            placed.add(aid)
            return blocks[aid]
        return ""
    text = re.sub(r"(?m)^[ \t]*\[\[([FT]\d+)\]\][ \t.]*$", own_line, text)
    paragraphs = []
    for paragraph in re.split(r"\n[ \t]*\n", text):
        paragraphs.append(paragraph)
        for aid in dict.fromkeys(match[1] for match in MARKER.finditer(paragraph)):
            if aid in blocks and aid not in placed:
                placed.add(aid)
                paragraphs.append(blocks[aid])
    text = MARKER.sub(lambda match: labels.get(match[1], ""), "\n\n".join(paragraphs))
    # Writers add the label to the marker that becomes it: "[[F1]] Fig. 1 shows".
    text = re.sub(r"\b((?:Fig\.|Table) [\dIVXLC]+)[ \t]+\1\b", r"\1", text)
    missing = [blocks[aid] for aid in blocks if aid not in placed]
    if missing:
        extra = "\n\n".join(missing)
        heading = re.search(r"(?mi)^#{1,3} .*(discussion|limitations|conclusion)", text)
        text = (text[:heading.start()] + extra + "\n\n" + text[heading.start():]) if heading else text.rstrip() + "\n\n" + extra + "\n"
    return re.sub(r"\n{3,}", "\n\n", text)


def markdown_table(rows, header):
    """A Markdown table; cells are flattened to one line and pipes escaped."""
    def cell(value):
        return " ".join(str("—" if value is None or value == "" else value).split()).replace("|", "\\|")
    lines = ["| " + " | ".join(cell(h) for h in header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


# --- HTML rendering -------------------------------------------------------------------------

STYLE = """
body{margin:0;background:#f4f4f2;color:#191919}
main{max-width:820px;margin:32px auto;padding:56px 64px;background:#fff;box-shadow:0 1px 4px rgba(0,0,0,.08);
 font:17px/1.6 "Times New Roman",Times,Georgia,serif;text-align:justify;hyphens:auto}
h1{font-size:28px;line-height:1.25;text-align:center;margin:0 0 8px}
h1+p{text-align:center;color:#555;font-style:italic;margin-top:0}
h2{font-size:19px;margin:32px 0 8px;font-variant:small-caps;letter-spacing:.02em}
h3{font-size:17px;margin:22px 0 6px;font-style:italic}
h4{font-size:16px;margin:18px 0 6px}
p,li{margin:8px 0}
figure{margin:24px 0;text-align:center}
figure img{max-width:100%;height:auto}
p.caption{text-align:center;font-size:15px;color:#333}
table{border-collapse:collapse;margin:12px auto 24px;font-size:14px;line-height:1.35;text-align:left;hyphens:manual}
th,td{padding:5px 10px;vertical-align:top}
thead th{border-top:1.5px solid #191919;border-bottom:1px solid #191919}
tbody tr:last-child td{border-bottom:1.5px solid #191919}
code{font:13px/1.4 Menlo,Consolas,monospace;background:#f4f4f2;padding:1px 4px;border-radius:3px}
pre{background:#f4f4f2;padding:12px;overflow-x:auto;text-align:left}
pre code{background:none;padding:0}
blockquote{margin:12px 0;padding:4px 16px;border-left:3px solid #ccc;color:#444}
.references p{padding-left:2.6em;text-indent:-2.6em;font-size:15px;text-align:left;margin:4px 0}
@media print{body{background:#fff}main{box-shadow:none;margin:0;padding:0;max-width:none}}
"""


def inline(text, run_dir):
    """Inline Markdown to HTML. Escapes everything first, so model-written text cannot inject markup."""
    codes = []

    def keep_code(match):
        codes.append(f"<code>{match[1]}</code>")
        return f"\x00{len(codes) - 1}\x00"
    text = escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", keep_code, text)
    text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", lambda m: image(m[2], m[1], run_dir), text)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: link(m[1], m[2]), text)
    text = re.sub(r"(?<![\w\"=/>])(https?://[^\s<]+[^\s<.,;:)\]])", lambda m: link(m[1], m[1]), text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", text)
    text = re.sub(r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])", r"<em>\1</em>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m[1])], text)


def link(label, href):
    href = href.replace("&amp;", "&")
    if not re.match(r"(https?://|#|[\w./-]+$)", href) or href.lower().startswith("javascript"):
        return label
    return f'<a href="{escape(href)}">{label}</a>'


def image(path, alt, run_dir):
    """Images inside the run directory are embedded, so the HTML file stands alone."""
    target = (Path(run_dir) / path.replace("&amp;", "&")).resolve()
    if not target.is_relative_to(Path(run_dir).resolve()) or target.suffix.lower() not in IMAGE_TYPES or not target.is_file():
        return f"[{alt}]"
    kind = "image/svg+xml" if target.suffix.lower() == ".svg" else (mimetypes.guess_type(target.name)[0] or "image/png")
    data = base64.b64encode(target.read_bytes()).decode("ascii")
    return f'<img src="data:{kind};base64,{data}" alt="{escape(alt)}">'


def to_html(markdown, run_dir, title="Research paper"):
    """Render the paper's Markdown (the subset agen1 and the writer produce) as one HTML file."""
    markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.S)
    lines, out, i = markdown.splitlines(), [], 0
    in_references = False
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            out.append(f"<pre><code>{escape(chr(10).join(block))}</code></pre>")
            i += 1
            continue
        if heading := re.match(r"(#{1,4})\s+(.*)", stripped):
            level = len(heading[1])
            if in_references:
                out.append("</div>")
            in_references = level == 2 and heading[2].strip().lower() == "references"
            out.append(f"<h{level}>{inline(heading[2], run_dir)}</h{level}>")
            if in_references:
                out.append('<div class="references">')
            i += 1
            continue
        if re.fullmatch(r"!\[[^\]]*\]\([^)\s]+\)", stripped):
            out.append(f"<figure>{inline(stripped, run_dir)}</figure>")
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and re.fullmatch(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?", lines[i + 1].strip()):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            cells = lambda row: [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", row.strip("|"))]
            head = "".join(f"<th>{inline(c, run_dir)}</th>" for c in cells(rows[0]))
            body = "".join("<tr>" + "".join(f"<td>{inline(c, run_dir)}</td>" for c in cells(row)) + "</tr>" for row in rows[2:])
            out.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
            continue
        if re.match(r"([-*+]|\d+[.)])\s+", stripped):
            ordered = bool(re.match(r"\d", stripped))
            items = []
            while i < len(lines) and re.match(r"\s*([-*+]|\d+[.)])\s+", lines[i]):
                item = re.sub(r"^\s*([-*+]|\d+[.)])\s+", "", lines[i])
                i += 1
                while i < len(lines) and lines[i].strip() and lines[i].startswith(("  ", "\t")) and not re.match(r"\s*([-*+]|\d+[.)])\s+", lines[i]):
                    item += " " + lines[i].strip()
                    i += 1
                items.append(f"<li>{inline(item, run_dir)}</li>")
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue
        if stripped.startswith(">"):
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(f"<blockquote><p>{inline(' '.join(quote), run_dir)}</p></blockquote>")
            continue
        paragraph = []
        while i < len(lines) and lines[i].strip() and not re.match(r"\s*(#{1,4}\s|```|\||>|([-*+]|\d+[.)])\s+|!\[)", lines[i]):
            paragraph.append(lines[i].strip())
            i += 1
        if not paragraph:
            paragraph.append(stripped)
            i += 1
        text = " ".join(paragraph)
        caption = re.fullmatch(r"\*Fig\. \d+\..*\*", text) or re.match(r"\*\*Table [IVXL]+\.\*\*", text)
        out.append(f'<p class="caption">{inline(text, run_dir)}</p>' if caption else f"<p>{inline(text, run_dir)}</p>")
    if in_references:
        out.append("</div>")
    return (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n<main>\n" + "\n".join(out) + "\n</main>\n</body>\n</html>\n")
