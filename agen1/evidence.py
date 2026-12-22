"""What the results rest on: faults in the data itself that no reading of the numbers shows.

All four come from the December 21 run on memory retrieval. Its paper printed a main table made five hours before
the data it summarized was replaced; reported n = 50 for a test set of 8 questions, each repeated about six times;
searched long conversations with an encoder that read the first tenth of them; and compared a method with a baseline
that had been redefined under the same name, which moved the difference from -0.44 to -0.01.

- outdated: a registered figure or table whose data has changed since it was made.
- repeated: test items that are copies of a few, so that n is far smaller than it looks.
- drifted: one condition, on the same items, with different outcomes in two result files.
- cut_inputs: a text encoder that silently drops the end of long inputs, and nothing that says how much.

The engine computes them from the files. Engineers, the lead, the skeptic, and the writer are told; none of them is asked."""
import hashlib
import os
from pathlib import Path
import re

from .integrity import AGEN1_FILES, AMOUNT, CODE, HIDDEN, NUMBER, RESULTS, TRIAL_COLUMN, result_tables, text_of
from .skeptic import brief


# Fewest items from which a pattern among them means something.
ITEMS = 20
DATA_NAME = re.compile(r"[\w./-]+\.(?:csv|tsv|jsonl?|npz|npy|parquet|pkl|feather)\b")
WRITES = re.compile(r"savefig|\bsave\w*\(|to_(csv|json|markdown|latex|parquet|pickle)|write|\bdump\(|open\([^)]*,\s*(mode\s*=\s*)?['\"][wax]b?\+?t?['\"]")
READS = re.compile(r"read_\w+\(|\bload\w*\(|open\(|DictReader|\breader\(|read_text")
IMPORTS = re.compile(r"(?m)^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w., ]+))")
# A script saves its files one after another: data written this soon after a figure belongs to the same run of it.
SAME_RUN = 120 * 10**9
# Columns that name the test item a row is about.
ITEM_COLUMN = re.compile(r"(?i)^(question|query|item|example|sample|prompt|doc(ument)?|article|pair|task|instance|problem|case|subject|passage|sentence|image|user|session)s?"
                         r"(_?(id|idx|index|key|no|num|name))?$|(^|_)(id|uid|uuid)$")
LOADS_ENCODER = re.compile(r"\b(SentenceTransformer|CrossEncoder|SparseEncoder|HuggingFaceEmbeddings|TextEmbedding|FlagModel|BGEM3FlagModel)\s*\(|\btruncation\s*=\s*(True|['\"])")
CUT_NAME = r"[^\"\n]{0,60}(?:trunc|clipped|too_?long|over_?(?:length|long|limit)|exceed)[^\"\n]{0,60}"
CUT_KEY, CUT_COLUMN = re.compile(rf'(?i)"{CUT_NAME}"\s*:'), re.compile(rf"(?i){CUT_NAME}")


def modified(path):
    try:
        return Path(path).stat().st_mtime_ns
    except OSError:
        return 0


DIGESTS = {}


def digest(path):
    """A file's hash, read again only when its size or time changed."""
    try:
        stat = Path(path).stat()
        key = (stat.st_mtime_ns, stat.st_size)
        if DIGESTS.get(str(path), (None,))[0] != key:
            DIGESTS[str(path)] = (key, hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16])
        return DIGESTS[str(path)][1]
    except OSError:
        return ""


# --- Figures and tables older than their data -------------------------------------------------


def scripts(project, commands=()):
    """[(name, text)] of the project's code, the last changed first, then of the commands that ran code written out in them, the latest first."""
    project, found = Path(project), []
    for directory, dirs, names in os.walk(project):
        dirs[:] = sorted(d for d in dirs if d not in HIDDEN)
        found += [Path(directory) / name for name in names if Path(name).suffix.lower() in CODE and name not in AGEN1_FILES]
    found.sort(key=modified, reverse=True)
    return [(str(path.relative_to(project)), text_of(path)) for path in found] + [("", c) for c in reversed(commands) if "python" in c and "\n" in c]


def maker(texts, source):
    """(name, text) of the code that last made a file: the first that names it other than to read it. None when nothing does."""
    name = re.compile(rf"(?<![\w-]){re.escape(Path(source).name)}(?!\w)")
    for script, text in texts:
        lines = [line for line in text.splitlines() if name.search(line.split("#")[0])]
        if any(WRITES.search(line) for line in lines) or WRITES.search(text) and any(not READS.search(line) for line in lines):
            return script, text
    return None


def data_read(project, text, source):
    """The files under results/ that code names and does not itself save, apart from the one it makes."""
    project, found, saved = Path(project), {}, set()
    for line in text.splitlines():
        for name in DATA_NAME.findall(line.split("#")[0]):
            for path in (project / name, project / RESULTS / Path(name).name):
                if path.is_file() and path.resolve().is_relative_to((project / RESULTS).resolve()):
                    relative = str(path.resolve().relative_to(project.resolve()))
                    found[relative] = True
                    if WRITES.search(line):
                        saved.add(relative)
                    break
    return [name for name in found if name not in saved and name != source]


def code_behind(project, script, texts):
    """A script and the project's own modules that it imports, directly or through others."""
    by_module, by_name = {Path(name).stem: name for name, _ in reversed(texts) if name.endswith(".py")}, dict(texts)
    found, queue = [], [script]
    while queue:
        name = queue.pop()
        if name in found or name not in by_name:
            continue
        found.append(name)
        for whole, several in IMPORTS.findall(by_name[name]):
            queue += [by_module[stem] for part in (whole or several).split(",") if part.strip() and (stem := part.split()[0].split(".")[-1]) in by_module]
    return found


def outdated(project, artifacts, commands=()):
    """The registered figures and tables whose data has changed since they were made: [{"id", "kind", "source", "script", "changed"}].
    Each artifact keeps the hashes of its data in "made_from", so an experiment that ran again and saved the same rows changes nothing."""
    project, found = Path(project), []
    texts = scripts(project, commands) if artifacts else []
    for entry in artifacts:
        source = entry.get("source")
        if not source or not (stamp := modified(project / source)) or not (made_by := maker(texts, source)):
            continue
        made = entry.get("made_from") or {}
        if made.get("stamp") != stamp:
            made = entry["made_from"] = {"stamp": stamp, "data": {}}
        changed = []
        for name in data_read(project, made_by[1], source):
            if name in made["data"]:
                if made["data"][name] != digest(project / name):
                    changed.append(name)
            elif modified(project / name) > stamp + SAME_RUN:
                changed.append(name)
            else:
                made["data"][name] = digest(project / name)
        if changed:
            found.append({"id": entry["id"], "kind": entry["kind"], "source": source, "script": made_by[0], "changed": changed})
    return found


def outdated_line(item):
    return (f"{item['id']} ({item['source']}) was made before {', '.join(item['changed'][:4])} changed, so it may show old numbers; "
            + (f"run {item['script']} again" if item["script"] else "make it again from the current data"))


def outdated_lines(items):
    """The same for many, one line for each script to run."""
    groups = {}
    for item in items:
        groups.setdefault((item["script"], tuple(item["changed"])), []).append(f"{item['id']} ({item['source']})")
    return [(f"Run {script} again" if script else "Make again from the current data") + f": {', '.join(names)} {'were' if len(names) > 1 else 'was'} made before {', '.join(changed[:4])} changed"
            for (script, changed), names in groups.items()]


def up_to_date(project, source, commands=()):
    """Whether a file is newer than the data and the code it is made from. False when nothing in the project says how it was made."""
    project, texts = Path(project), scripts(project, commands)
    stamp, made_by = modified(project / source), maker(texts, source)
    if not stamp or not made_by:
        return False
    behind = data_read(project, made_by[1], source) + (code_behind(project, made_by[0], texts) if made_by[0] else [])
    return all(modified(project / name) <= stamp for name in behind)


# --- What the rows of the saved results are about ---------------------------------------------


def item_tables(project):
    """The saved tables with a row for each test item and condition: (file, header, {item: rows}, item column, condition columns, outcome
    columns). A condition is text that varies within an item; an outcome is a number that varies within items and from one item to
    the next, unlike a setting (the same values for every item) or a property of the item (one value for each)."""
    for file, header, body in result_tables(project, least=ITEMS):
        best, item = ITEMS - 1, None
        for i, column in enumerate(header):
            values = {row[i].strip() for row in body}
            named = ITEM_COLUMN.search(column.strip()) or TRIAL_COLUMN.match(column.strip())
            if len(values) > best and (named or not any(NUMBER.fullmatch(v) for v in values)):
                best, item = len(values), i
        if item is None:
            continue
        rows = {}
        for row in body:
            rows.setdefault(row[item].strip(), []).append(row)
        groups, conditions, outcomes = list(rows.values()), [], []
        for i, column in enumerate(header):
            cells = [cell for row in body if (cell := row[i].strip())]
            if i == item or TRIAL_COLUMN.match(column.strip()) or AMOUNT.search(column) or not any(len({row[i] for row in group}) > 1 for group in groups):
                continue
            if not all(NUMBER.fullmatch(cell) for cell in cells):
                if len(set(cells)) <= 20:
                    conditions.append(i)
            elif len({tuple(sorted(row[i] for row in group)) for group in groups}) > 1:
                outcomes.append(i)
        yield file, header, rows, item, conditions, outcomes


def repeated(project, limit=4):
    """Tables whose test items are copies of a few: no item has outcomes of its own over the conditions, although the outcomes take
    more values than there are kinds of item. Returns [{"file", "column", "items", "distinct", "copies"}]."""
    found = []
    for file, header, rows, item, _, outcomes in item_tables(project):
        if not outcomes:
            continue
        # Other names and timings differ between copies; everything else would be the same.
        kept = [i for i in range(len(header)) if i != item and not AMOUNT.search(header[i])
                and (i in outcomes or len({row[i] for group in rows.values() for row in group}) < ITEMS)]
        patterns = {}
        for name, group in rows.items():
            patterns.setdefault(tuple(sorted(tuple(row[i].strip() for i in kept) for row in group)), []).append(name)
        copies, most = min(map(len, patterns.values())), max(len({row[i] for group in rows.values() for row in group}) for i in outcomes)
        # Independent items with few possible outcomes share patterns too, but then there are at least as many patterns as values.
        if copies >= 2 and 3 * len(patterns) <= len(rows) and most >= 6 and most > len(patterns):
            found.append({"file": file, "column": header[item], "items": len(rows), "distinct": len(patterns), "copies": copies})
    return found[:limit]


def repeated_line(item):
    return (f"{item['file']}: its {item['items']} {item['column']} values give only {item['distinct']} different sets of outcomes, each at least {item['copies']} times. "
            f"The test items look like copies of {item['distinct']}, so n is {item['distinct']}, not {item['items']}, and the confidence intervals and p-values from them are too narrow")


def difference(first, second):
    """How the outcomes of one condition differ between two files: (share of equal outcomes, relative size of the mean difference, whether
    it is more than other seeds would explain), on the items both have. None when they share too few."""
    pairs = [(first[name], value) for name, value in second.items() if name in first]
    if len(pairs) < ITEMS:
        return None
    gaps = [b - a for a, b in pairs]
    mean = sum(gaps) / len(gaps)
    error = (sum((g - mean) ** 2 for g in gaps) / (len(gaps) - 1) / len(gaps)) ** .5
    size = abs(mean) / (max(abs(sum(side) / len(pairs)) for side in zip(*pairs)) or 1)
    return sum(a == b for a, b in pairs) / len(pairs), size, abs(mean) > 3 * error and size >= .01


def drifted(project, conditions=(), limit=6):
    """Conditions with one name and several behaviours: on the same items, result files give clearly different outcomes. The baseline was
    redefined, or some files are from older code. Returns [{"condition", "outcome", "items", "versions": [{"value", "files"}]}], those the
    hypotheses name first, then the largest differences."""
    seen = {}
    for file, header, rows, _, factors, outcomes in item_tables(project):
        for factor in factors:
            for level in {row[factor].strip() for group in rows.values() for row in group} - {""}:
                chosen = {name: match for name, group in rows.items() if (match := [row for row in group if row[factor].strip() == level])}
                if len(chosen) < ITEMS or any(len(match) > 1 for match in chosen.values()):
                    continue
                for i in outcomes:
                    values = {name: float(match[0][i]) for name, match in chosen.items() if NUMBER.fullmatch(match[0][i].strip())}
                    if len(values) >= ITEMS:
                        seen.setdefault((level, re.sub(r"_at_|[^a-z0-9]", "", header[i].lower())), {})[file] = (header[i], values)
    # A table may name one condition in two columns: the name found in more files is enough.
    for key in [key for key, files in seen.items() if any(other != key and other[1] == key[1] and (len(more), other[0]) > (len(files), key[0])
                                                          and all(file in more and more[file][1] == values for file, (_, values) in files.items()) for other, more in seen.items())]:
        del seen[key]
    # Two files in which one condition has the same outcomes item for item come from an experiment without
    # chance: there, another condition that differs has run on other code, however little its mean moved.
    steady = set()
    for (_, outcome), files in seen.items():
        for file in files:
            for other in files:
                if file < other and len(set(files[file][1].values())) > 2 and (result := difference(files[file][1], files[other][1])) and result[0] >= .99:
                    steady.add((outcome, file, other))
    found = {}
    for (level, outcome), files in seen.items():
        versions, size = [], 0
        for file in sorted(files, key=lambda f: (len(files[f][1]), modified(Path(project) / f)), reverse=True):
            values, alike, apart = files[file][1], [], []
            for version in versions:
                if result := difference(files[version[0]][1], values):
                    same, gap, clear = result
                    differs = clear or same < .9 and (outcome, *sorted((version[0], file))) in steady
                    apart.append(gap) if differs else alike.append((same, version))
            if alike:
                # A file belongs to the version it has the most outcomes in common with.
                max(alike, key=lambda pair: pair[0])[1].append(file)
            elif apart or not versions:
                versions.append([file])
                size = max([size, *apart])
        if len(versions) < 2 or level in found and size <= found[level][0]:
            continue
        shared = set.intersection(*(set(files[version[0]][1]) for version in versions))
        if len(shared) >= ITEMS:
            found[level] = (size, {"condition": level, "outcome": files[versions[0][0]][0], "items": len(shared), "versions": [
                {"value": sum(files[version[0]][1][name] for name in shared) / len(shared), "files": sorted(version)} for version in versions]})
    named = " | ".join(conditions).lower()
    return [item for _, item in sorted(found.values(), key=lambda pair: (pair[1]["condition"].lower() not in named, -pair[0]))][:limit]


def drifted_line(item):
    versions = "; ".join(f"{brief(v['value'])} in {', '.join(v['files'][:5])}" + (f" and {len(v['files']) - 5} more" if len(v["files"]) > 5 else "") for v in item["versions"][:4])
    return f"'{item['condition']}' does not give the same outcomes in every file: on the same {item['items']} items its mean {item['outcome']} is {versions}"


# --- Inputs the model never read --------------------------------------------------------------


def cut_inputs(project):
    """Where the code loads a text encoder that silently cuts long inputs, while nothing saved says how much was cut: [{"file", "line", "code"}]."""
    found = []
    for name, text in scripts(project):
        for number, line in enumerate(text.splitlines(), 1):
            if LOADS_ENCODER.search(line.split("#")[0]):
                found.append({"file": name, "line": number, "code": " ".join(line.split())[:120]})
                break
    if not found:
        return []
    root = Path(project) / RESULTS
    for path in sorted(root.rglob("*")) if root.is_dir() else []:
        kind = path.suffix.lower()
        if kind in (".json", ".jsonl") and CUT_KEY.search(text_of(path)) or kind in (".csv", ".tsv") and CUT_COLUMN.search(text_of(path).split("\n", 1)[0]):
            return []
    return found[:3]


def cut_line(items):
    where = ", ".join(f"{i['file']}:{i['line']}" for i in items)
    return (f"{where} (`{items[0]['code']}`): the model reads only the start of a long input, up to its limit (256 tokens with all-MiniLM-L6-v2, 512 with many others), and drops the rest "
            "without a warning. Nothing under results/ says how much was dropped")


ADVICE = {
    "repeated": "Make items that differ in content, or analyse one of each kind.",
    "drifted": "If what it does was changed, give each version its own name and compare with the registered one. If some files are from older code, run them again or move them out of "
               "results/, and use no number, figure, or table made from them.",
    "cut": "Count the tokens of the inputs, save truncated_share (the share of inputs that were cut) and tokens_read_share, and split long inputs into parts."}


def faults(project, hypotheses=()):
    """Every fault in the data: [{"kind", "fact"}]. The facts go to the skeptic and into the paper; the engineers get the advice with them."""
    conditions = [c for h in hypotheses for c in h.get("conditions") or []]
    return ([{"kind": "repeated", "fact": repeated_line(i)} for i in repeated(project)] + [{"kind": "drifted", "fact": drifted_line(i)} for i in drifted(project, conditions)]
            + ([{"kind": "cut", "fact": cut_line(cut)}] if (cut := cut_inputs(project)) else []))


def advice(found):
    """The faults as lines for the lead and the engineers, with what to do about each kind."""
    return "\n".join(line for kind, what in ADVICE.items() if (facts := [f["fact"] for f in found if f["kind"] == kind]) for line in [*(f"- {fact}." for fact in facts), f"  {what}"])
