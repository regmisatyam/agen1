"""Ways of working: how a study goes about its question, and what its aims are.

Every study used to state hypotheses and test them, whatever it was asked. "How much more do tokenizers charge for
Nepali?" asks for a number, "design a framework" for a thing that works, "what did the model learn?" for a look before
any guess. Forced into hypotheses, such questions were answered beside the point: the framework became three guesses
about other people's methods. Here are the ways a study can go, what each is for, and what the scientist, the
engineers, and the writer do differently in it. agen1 chooses one from the question (strategy.py, mind.py), and may
change it when what it finds calls for another.

An aim is one thing the study settles by running something: a hypothesis, or another of the KINDS below. All of them
are kept as hypotheses.json always kept hypotheses, so a run from before there were ways goes on as it was."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Kind:
    """One sort of aim. letter: what its IDs begin with. words: what its verdicts are called."""
    name: str
    letter: str
    many: str
    words: dict
    # Answered by a number or a description rather than by yes or no: there is no target, and nothing to prove.
    open: bool = False
    # What a statement of this kind says, for whoever writes one.
    says: str = ""


KINDS = {kind.name: kind for kind in (
    Kind("hypothesis", "H", "hypotheses", {"supported": "supported", "refuted": "refuted", "inconclusive": "inconclusive"},
         says="a statement that an experiment can show to be true or false"),
    Kind("measurement", "M", "measurements", {"answered": "answered", "inconclusive": "inconclusive"}, open=True,
         says="a quantity, what it is measured on, and what is compared; it predicts nothing"),
    Kind("exploration", "E", "explorations", {"answered": "explored", "inconclusive": "inconclusive"}, open=True,
         says="what is looked at, and over which range, before anything is believed about it"),
    Kind("requirement", "R", "requirements", {"supported": "met", "refuted": "not met", "inconclusive": "inconclusive"},
         says="what the thing that is built must do, so that a program can check it"),
    Kind("derivation", "D", "derivations", {"supported": "holds", "refuted": "fails", "inconclusive": "inconclusive"},
         says="a formula, bound, or property that follows from stated assumptions"),
    Kind("replication", "P", "published results", {"supported": "reproduced", "refuted": "not reproduced", "inconclusive": "inconclusive"},
         says="a published result with its number and its source, to be repeated"))}
LETTERS = {kind.letter: kind for kind in KINDS.values()}
AIM_ID = rf"[{''.join(LETTERS)}]\d+"
VERDICTS = ("supported", "refuted", "answered", "inconclusive")
# Verdicts that decide something, and those that count as a success of the study.
SETTLED, GOOD = ("supported", "refuted", "answered"), ("supported", "answered")


def kind_of(aim):
    return KINDS.get((aim or {}).get("kind") or "", KINDS["hypothesis"])


def is_open(aim):
    return kind_of(aim).open


def number_of(aim_id):
    """The number in an aim's ID: one count runs across all kinds, so M1 and H2 may stand side by side."""
    return int(str(aim_id)[1:]) if re.fullmatch(AIM_ID, str(aim_id or "")) else 0


def called(aims, count=None):
    """What to call these: "hypotheses" when they all are, "aims" when they differ. count: how many the word is for."""
    kinds, count = {kind_of(aim).name for aim in aims}, len(aims) if count is None else count
    kind = KINDS[kinds.pop()] if len(kinds) == 1 else KINDS["hypothesis"] if not kinds else None
    if kind is None:
        return "aim" if count == 1 else "aims"
    return kind.many.removesuffix("s") if count == 1 and kind.name == "replication" else kind.name if count == 1 else kind.many


def plain(aims):
    """Whether these are all hypotheses, as every aim was before there were ways."""
    return all(kind_of(aim).name == "hypothesis" for aim in aims)


def progress(done, aims):
    """"2/3 hypotheses tested", "1/2 measurements settled"."""
    return f"{done}/{len(aims)} {called(aims, 2)} {'tested' if plain(aims) else 'settled'}"


def a_kind(aim):
    """"a measurement", "an exploration"."""
    name = called([aim])
    return f"{'an' if name[0] in 'aeiou' else 'a'} {name}"


def word(aim, verdict):
    """A verdict in the words of its kind: a requirement is met, not supported."""
    return kind_of(aim).words.get(verdict, verdict)


def verdict_words(aim):
    return ", ".join(list(kind_of(aim).words.values())[:-1]) + " or inconclusive"


def read_verdict(aim, text):
    """The verdict somebody recorded, whether in the words of its kind or in those the engine keeps. Raises ValueError."""
    said = " ".join(str(text or "").lower().replace("_", " ").replace("-", " ").split())
    for verdict, shown in kind_of(aim).words.items():
        if said in (verdict, shown):
            return verdict
    raise ValueError(f"verdict must be {verdict_words(aim)}" + (f": {aim['id']} is {a_kind(aim)}" if aim.get("kind") else ""))


def same_id(ids, wanted):
    """The one of these IDs that is meant, or "", also when only its letter is wrong: models write H1 for whatever comes first."""
    wanted = str(wanted or "").strip().upper()
    if wanted in ids or not (match := re.fullmatch(rf"[{''.join(LETTERS)}]?(\d+)", wanted)):
        return wanted if wanted in ids else ""
    same = [aim_id for aim_id in ids if number_of(aim_id) == int(match[1])]
    return same[0] if len(same) == 1 else ""


def find(aims, wanted):
    """The aim meant by an ID (same_id), or None."""
    by_id = {aim["id"]: aim for aim in aims}
    return by_id.get(same_id(list(by_id), wanted))


@dataclass(frozen=True)
class Way:
    """One way of working. brief: what it is for, to people; fits: when to choose it, to a model. kind: that of its first aims; "" for reading, which has none."""
    id: str
    title: str
    brief: str
    fits: str
    done: str
    kind: str = ""
    # For the scientist, who sets the aims up; for the lead and the engineers; and for what follows the first results.
    design: str = ""
    team: str = ""
    then: str = ""

    @property
    def code(self):
        return bool(self.kind)


WAYS = {way.id: way for way in (
    Way("read", "Read and compare", "What do published sources say? Nothing is run",
        "the answer lies in published evidence (history, policy, medicine, what a field knows or disagrees about, which option others found best), or the data, hardware, people, or time "
        "to find out here are missing",
        "every part of the question has an answer that rests on independent primary sources, or is reported as open"),
    Way("measure", "Measure and compare", "How much, how fast, or which is best? The answer is a number measured here",
        "the question asks how much, how often, how fast, how large, or which of several is best: the answer is a number, a curve, or a ranking that can be measured here, and nothing has to "
        "be predicted first",
        "every quantity the question asks about has its value and its uncertainty, measured in the same way for everything compared, and checked against a published value where there is one",
        "measurement",
        "Its statement names the quantity, what it is measured on, and everything that is compared, such as 'Time per query of four public search indexes on the same 10,000 queries, "
        "at three sizes of the collection'. It predicts nothing and has no target: the answer is the number, the curve, or the ranking, with its uncertainty. Measure what the question asks about, on "
        "material that stands for it, and with the same procedure for everything compared. Include one case whose value is known or published, so that the procedure itself is checked.",
        "The aims of this study are measurements (M1, ...). There is nothing to prove and no target to reach. Check the procedure first on a case whose value is known. An aim is done when every "
        "condition has its value, with n and a 95% confidence interval, and the raw values are saved: record it with the verdict answered and a summary that answers the question in numbers, "
        "also when they are not what anybody expected. The verdict is inconclusive only when the numbers cannot be trusted; say why. Its benchmark reports the metric without a target.",
        "Ask what the numbers leave unexplained: why the largest difference is there, or whether the ranking holds on other data. What can be predicted now is a hypothesis; another quantity the "
        "answer needs is a measurement."),
    Way("test", "Test hypotheses", "Is it so, and why? A claim that can turn out wrong is put to the test",
        "the question asks whether or why something is so: there is a claim, an effect, or an explanation that can be true or false, and enough is known to predict what an experiment would show",
        "every hypothesis has a result against its baseline, supported or refuted, and the main effect is explained",
        "hypothesis"),
    Way("explore", "Explore, then test", "What happens here? A wide look first, then a test of what stands out",
        "too little is known to predict anything: the question asks what happens, what something has learned, or what controls it. The system is looked at widely first, and what stands out "
        "is stated as a hypothesis and tested on fresh data",
        "the settings that matter are known, and what stood out was tested again on seeds or data that were not used to find it",
        "exploration",
        "Its statement says what is looked at and over which range, such as 'Which of six training settings change how long the network takes to generalize, each from none to strong'. It predicts "
        "nothing and has no target. Sweep several settings widely and cheaply rather than one of them finely, record more than one quantity, and look at single cases as well as averages. Name "
        "in experiment the seeds or data that are kept aside: what stands out will be stated as a hypothesis and tested on them.",
        "The first aims of this study are explorations (E1, ...). Look before you believe: a wide and cheap sweep first, then a closer look where something changes. Look at single cases, not only "
        "at averages, and write down what nobody expected. Record an exploration with the verdict explored and a summary that says what changes what, by how much, and what stood out; inconclusive "
        "only when nothing that was seen can be trusted. Never use the seeds or data that the design keeps aside: what stood out is tested on them afterwards.",
        "The exploration found where to look, and nothing it shows is confirmed yet, because the same data suggested it. State what stood out as hypotheses, and design their tests on fresh seeds "
        "or on the data that was kept aside."),
    Way("build", "Build and check", "Can it be made? Something that works is built, and checked against what it must do",
        "the question asks for something that works: a design, a tool, a framework, a method, or a prototype. What it must do is written down first and then checked, beside the best simple "
        "alternative",
        "the thing exists, runs, and meets its requirements on cases that were not used while it was built, or it is said which it misses and why",
        "requirement",
        "Its statement says what the thing must do, so that a program can check it, such as 'Every one of 1,000 nested documents survives a round trip unchanged' or 'It needs at most 70% of the "
        "tokens of compact JSON on the same documents'. Take the requirements from the question, the most important first: that the thing works at all, then how well it does beside the best simple "
        "alternative that exists. Say in experiment what has to be built for it, and how it is checked on cases that were not used while building.",
        "The aims of this study are requirements (R1, ...) on one thing that it builds. Get the smallest version working from end to end first, with automated tests beside it, and then improve what "
        "misses its requirement. The verdict is met, not met, or inconclusive, judged on cases that were not used while building. When a requirement is not met, the next step improves the thing "
        "and measures again; record not met only when nothing left to try is worth the time. The requirement itself is never changed. Say in project/README.md how the thing is used.",
        "Ask what would make the thing more useful or show where it breaks: a requirement it should also meet, or a hypothesis about which part of it makes the difference (take that part out)."),
    Way("derive", "Derive and check", "What follows? The answer is worked out by reasoning, and checked by computing",
        "the answer follows by reasoning: a formula, a bound, a proof, or a property of a model, which a program can check by counting cases and searching for a counterexample",
        "every derivation is written out with its assumptions, agrees with an independent computation, and survived a search for a counterexample",
        "derivation",
        "Its statement gives the formula, bound, or property and where it holds, such as 'After n insertions into m bits with k hash functions the false-positive rate is (1 - e^(-kn/m))^k, within "
        "1% for m above 1,000'. Write the derivation step by step in rationale, with every assumption. Say in experiment how a program checks it: exact counting where the case is small enough, "
        "simulation where it is not, and a search for a counterexample where an assumption is weakest. The metric is the largest gap between what was derived and what was computed.",
        "The aims of this study are derivations (D1, ...), checked by computation. Compute the derived value and the true one with separate code, count exactly where the case is small enough, and "
        "simulate otherwise. Then search for a counterexample at extreme and at random settings. The verdict is holds, fails (give the counterexample), or inconclusive.",
        "Ask where the derivation stops holding, what follows from it, or what changes when its strongest assumption is dropped."),
    Way("replicate", "Repeat a published result", "Does it hold? A published result is repeated, then one thing is changed at a time",
        "the question is whether a published result holds, or everything else would rest on one: it is repeated as it was described, and then one thing is changed at a time",
        "the result was repeated under the source's own settings as far as they can be had here, and it is known whether it holds and what it depends on",
        "replication",
        "Its statement gives the published result with its number and its source, such as '[S0123456789] reports that method A needs 1.8 times fewer steps than method B on task T'. Follow the "
        "source's settings as closely as this computer allows, use the authors' code where it is public, and name every difference in experiment. if_true is the published value, if_false the value "
        "if there were no such effect. Once the result is repeated as it was described, another aim may change the one setting it most likely depends on.",
        "The aims of this study are published results to repeat (P1, ...). Use the authors' code and settings where they are public, and keep a list of every difference in project/DIFFERENCES.md. "
        "The verdict is reproduced, not reproduced, or inconclusive. Before you record not reproduced, show that the fault is not here: run a case whose result is certain with the same code.",
        "Ask what the result depends on: change the one setting that most likely explains why it holds, or why it did not."))}
# Ways named by other words, as models do.
ALSO = {"review": "read", "survey": "read", "literature": "read", "reading": "read", "measurement": "measure", "benchmark": "measure", "compare": "measure", "comparison": "measure",
        "evaluate": "measure", "hypothesis": "test", "hypotheses": "test", "experiment": "test", "testing": "test", "exploration": "explore", "exploratory": "explore", "design": "build",
        "requirement": "build", "requirements": "build", "engineering": "build", "derivation": "derive", "theory": "derive", "proof": "derive", "prove": "derive", "replication": "replicate",
        "reproduce": "replicate", "reproduction": "replicate", "repeat": "replicate"}


def as_way(value):
    """The ID of the way a model or a person named, or ""."""
    said = re.findall(r"[a-z]+", value.lower())[:6] if isinstance(value, str) else []
    titles = {way.title.lower().replace(",", ""): way.id for way in WAYS.values()}
    return titles.get(" ".join(said)) or next((one if one in WAYS else ALSO[one] for one in said if one in WAYS or one in ALSO), "")


def guide(aims):
    """What the lead and the engineers do differently when not every aim is a hypothesis, or ""."""
    kinds = dict.fromkeys(kind_of(aim).name for aim in aims)
    others = [way.team for way in WAYS.values() if way.kind in kinds and way.team]
    if not others:
        return ""
    return ("The aims of this study\n" + "\n".join(others) + ("\nIts hypotheses (H..., each with a target) are tested as described above." if "hypothesis" in kinds else "")
            + "\nWherever these instructions speak of a hypothesis they mean an aim of any kind, and \"hypothesis\" in a tool call or a plan takes its ID as it is given: "
            + ", ".join(f"{aim['id']} ({kind_of(aim).name})" for aim in aims) + ".")


def catalogue(code=True):
    """The ways to choose from, for a prompt. code: whether engineers can run anything in this session."""
    return "\n".join(f"- {way.id} ({way.title}): it fits when {way.fits}." for way in WAYS.values() if code or not way.code)


# What a question says about the way it wants, for when no model has chosen one. The first that is found decides.
RESULT = r"(?:results?|findings?|claims?|papers?|stud(?:y|ies)|numbers?|experiments?)"
SIGNS = [(way, re.compile(pattern, re.I)) for way, pattern in (
    ("replicate", rf"\breplicat\w*\b|\breproduc(?:e[ds]?|ing|tion|ib\w+)\b[^.?!]{{0,60}}\b{RESULT}\b|\b{RESULT}\b[^.?!]{{0,60}}\breproduc(?:ed?|ing|tion|ib\w+)\b"),
    ("derive", r"\b(?:prove|proofs?|derive|derivation|closed[- ]form|theorems?|(?:upper|lower|tight) bounds?|analytical(?:ly)? (?:expression|solution))\b"),
    ("build", r"^\W*(?:please\s+)?(?:design|build|develop|create|implement|make|write)\b|\bdesign and (?:development|implementation)\b|\b(?:design|development|implementation) of an?\b|"
              r"\bprototype\b|\bhow (?:can|could|do|would) (?:i|we|you|one) (?:build|make|design|create|implement|extend)\b|\bhow (?:can|could) [^.?!]{3,120} be (?:extended|built|made|improved|designed)\b"),
    ("explore", r"\bexplor(?:e|ing|ation|atory)\b|\bwhat (?:happens|emerges|patterns?|controls?|determines?|drives?)\b|\bwhich (?:settings?|factors?|parameters?|conditions?)\b|\bemerg(?:e|es|ent|ence)\b|"
                r"\bwhat (?:the|a|do|does|did) [^.?!]{2,60} learn(?:s|ed|t)?\b|\bcharacteri[sz]e\b"),
    ("measure", r"\bhow (?:much|many|fast|often|large|long|big|well|accurate\w*|close|expensive|costly)\b|\bto what ext[ea]nd?t?\b|\bwhat (?:fraction|share|percentage|proportion)\b|\bmeasur(?:e|es|ing|ement)\b|"
                r"\bquantif\w+|\bbenchmark\w*\b|\bcompar(?:e|es|ing|ison)\b|\btrade(?:s|[- ]?offs?)?\b|\bevaluat(?:e|es|ing|ion)\b|\bwhich [^.?!]{0,60}\b(?:best|better|fastest|faster|cheapest|smallest|largest|most|least)\b"))]


def rule_way(topic):
    """The way a question asks for by its own words, among those that run something."""
    # A point after "et al" or inside a number ends no sentence.
    topic = re.sub(r"\b(et al|vs|cf|e\.g|i\.e|approx|no|fig)\.|(?<=\d)\.(?=\d)", lambda m: m[1] or ",", topic, flags=re.I)
    return next((way for way, sign in SIGNS if sign.search(topic)), "test")
