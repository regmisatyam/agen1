"""What kind of source something is, and how much a finding may lean on it.

A question about software brings up forum answers and blogs first, and without a difference between
them and a paper a run cited them for its numbers. The kind is shown to the researchers with every
search result, decides whether a finding still needs a primary source, and is counted in the paper."""
from collections import Counter
import re
from urllib.parse import urlsplit

PREPRINT_DOI = re.compile(r"10\.(48550|1101|64898|31234|31219|31235|2139|21203|20944|26434|36227)/", re.I)
DOI = re.compile(r"\b10\.\d{4,9}/\S+", re.I)
PREPRINT = ("arxiv.org", "biorxiv.org", "medrxiv.org", "psyarxiv.com", "osf.io", "ssrn.com", "techrxiv.org", "preprints.org", "researchsquare.com", "chemrxiv.org")
PUBLISHED = ("doi.org", "semanticscholar.org", "openalex.org", "pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov", "europepmc.org", "researchgate.net", "openreview.net", "aclanthology.org",
             "proceedings.mlr.press", "proceedings.neurips.cc", "papers.nips.cc", "jmlr.org", "ijcai.org", "aaai.org", "usenix.org", "vldb.org", "springer.com", "springeropen.com", "sciencedirect.com",
             "wiley.com", "tandfonline.com", "nature.com", "science.org", "plos.org", "frontiersin.org", "mdpi.com", "ieee.org", "acm.org", "jstor.org", "cell.com", "oup.com", "cambridge.org",
             "sagepub.com", "apa.org", "biomedcentral.com", "pnas.org", "royalsocietypublishing.org", "mitpress.mit.edu", "direct.mit.edu", "ucpress.edu", "elifesciences.org", "bmj.com",
             "thelancet.com", "nejm.org", "jamanetwork.com", "aps.org", "iop.org", "annualreviews.org", "thecvf.com", "distill.pub", "ceur-ws.org", "hal.science", "intechopen.com", "academia.edu", "adsabs.harvard.edu", "core.ac.uk")
REFERENCE = ("wikipedia.org", "grokipedia.com", "britannica.com", "wiktionary.org", "wikibooks.org", "libretexts.org", "scholarpedia.org")
FORUM = ("stackoverflow.com", "stackexchange.com", "serverfault.com", "superuser.com", "reddit.com", "quora.com", "news.ycombinator.com", "codeforces.com", "lobste.rs", "x.com", "twitter.com",
         "facebook.com", "linkedin.com", "youtube.com", "discord.com")
CODE = ("github.com", "gitlab.com", "bitbucket.org", "raw.githubusercontent.com", "huggingface.co", "sourceforge.net", "codeberg.org", "pypi.org", "npmjs.com", "kaggle.com")
OFFICIAL = ("python.org", "readthedocs.io", "readthedocs.org", "rfc-editor.org", "ietf.org", "w3.org", "whatwg.org", "iso.org", "kernel.org", "pytorch.org", "tensorflow.org", "numpy.org",
            "scipy.org", "pandas.pydata.org", "scikit-learn.org", "postgresql.org", "sqlite.org", "mysql.com", "redis.io", "llvm.org", "gnu.org", "rust-lang.org", "go.dev", "nodejs.org",
            "oracle.com", "microsoft.com", "apple.com", "nvidia.com", "intel.com", "amd.com", "arm.com", "openjdk.org", "apache.org", "duckdb.org", "cppreference.com")
OPEN_DISCUSSION = re.compile(r"^(discuss|forums?|community|answers|groups|lists)\.")
BLOG = re.compile(r"(^|\.)(blogs?|medium|substack|wordpress|blogspot|hashnode|news|towardsdatascience)\.|(^|\.)dev\.to$|\.github\.io$")
INSTITUTION = re.compile(r"\.(gov|edu|int|mil)$|\.(gov|ac|edu|gouv|govt)\.[a-z]{2}$|(^|\.)(europa\.eu|who\.int|worldbank\.org|oecd\.org|un\.org)$")

STRONG = ("published paper", "preprint", "official documentation", "public institution", "source code or model page", "supplied material")
# One and several of each kind, strongest first.
PLURAL = {"published paper": ("published paper", "published papers"), "preprint": ("preprint", "preprints"),
          "official documentation": ("page of official documentation", "pages of official documentation"),
          "public institution": ("page of a public institution", "pages of public institutions"),
          "source code or model page": ("code repository or model page", "code repositories or model pages"), "supplied material": ("supplied material", "supplied materials"),
          "encyclopedia": ("encyclopedia article", "encyclopedia articles"), "forum": ("forum post", "forum posts"), "website": ("other website", "other websites")}


def on(host, names):
    return any(host == name or host.endswith("." + name) for name in names)


def kind(source):
    """The kind of a saved source, from its provider and address."""
    if source.get("provider") == "user":
        return "supplied material"
    url = str(source.get("url") or "")
    parts = urlsplit(url if "://" in url else "https://" + url)
    host = (parts.hostname or "").lower().removeprefix("www.")
    identity = f"{url} {source.get('paper_id') or ''}"
    if on(host, PREPRINT) or PREPRINT_DOI.search(identity) or source.get("provider") == "arxiv":
        return "preprint"
    if source.get("provider") in ("openalex", "semantic_scholar") or on(host, PUBLISHED) or DOI.search(identity):
        return "published paper"
    if on(host, REFERENCE):
        return "encyclopedia"
    if on(host, FORUM) or OPEN_DISCUSSION.search(host):
        return "forum"
    if BLOG.search(host):
        return "website"
    if on(host, OFFICIAL) or re.match(r"^(docs?|developers?|documentation|manual|spec)\.", host):
        return "official documentation"
    if on(host, CODE):
        return "source code or model page"
    return "public institution" if INSTITUTION.search(host) else "website"


def weak_kinds(citations, sources):
    """The kinds of the cited sources when none of them is a primary or reviewed one, else []."""
    kinds = {kind(sources[sid]) for sid in citations if sid in sources}
    return sorted(kinds) if kinds and not kinds & set(STRONG) else []


def advice(weak):
    """What to tell a researcher whose finding rests only on such sources."""
    return (f"This finding rests only on a {' and a '.join(weak)}. Use it as a lead: look for the paper, official documentation, specification, source code, or original "
            "measurement behind it, and note what that says. Keep this one only if nothing stronger exists.")


def counted(sources):
    """A line such as "12 published papers, 3 preprints, and 2 forum posts", strongest first."""
    found = Counter(kind(s) for s in sources)
    parts = [f"{found[k]} {PLURAL[k][found[k] > 1]}" for k in PLURAL if found[k]]
    return " and ".join([", ".join(parts[:-1]), parts[-1]]) if len(parts) > 1 else "".join(parts)
