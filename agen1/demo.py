"""Deterministic offline transport for demonstrations, never a research source."""
import asyncio
import json
import re

from .ways import WAYS, rule_way


def reply(content):
    return {'choices': [{'message': {'content': content}}], 'usage': {'total_tokens': 100}}


def scientist(system, prompt):
    """The question's aim, of the kind that the way of working asks for; for the demo scout's idea, or for what the demo's
    exploration found, the hypothesis that decides it."""
    kind = re.search(r'Its aims are ([a-z ]+)\.', system)
    chosen = 'short' if re.search('This iteration takes up one idea|Your exploration has its results', system) else KINDS.get(kind[1], 'hypothesis') if kind else 'hypothesis'
    sid = re.search(r'"(S[0-9a-f]{10})"', prompt)
    design = {'rationale': 'Synthetic demonstration rationale' + (f' [{sid[1]}]' if sid else ''), 'citations': [sid[1]] if sid else [],
              **AIMS[chosen]['design'], **({'follows': 'E1'} if 'Your exploration has its results' in system else {})}
    return json.dumps({'hypotheses' if design['kind'] == 'hypothesis' else 'aims': [design]})


# A tiny, deterministic engineering session: real files, a real benchmark, a measured result.
SYSTEM = """import bisect


def linear_contains(items, value):
    for item in items:
        if item == value:
            return True
    return False


class SortedSet:
    def __init__(self, items):
        self.items = sorted(set(items))

    def __contains__(self, value):
        i = bisect.bisect_left(self.items, value)
        return i < len(self.items) and self.items[i] == value
"""
BENCH = """import json
import os
import random
import sys
import time

sys.path.insert(0, ".")
from system import SortedSet, linear_contains

random.seed(int(os.environ.get("AGEN1_SEED", 0)))
items = [random.randrange(100000) for _ in range(5000)]
queries = [random.randrange(100000) for _ in range(2000)]
fast_set = SortedSet(items)


def fastest(search, passes):
    # Whatever else the computer does can only slow a pass down, so the fastest one counts.
    times = []
    for _ in range(passes):
        start = time.perf_counter()
        found = [search(q) for q in queries]
        times.append(time.perf_counter() - start)
    return found, round(min(times) * 1000, 3)


fast, fast_ms = fastest(lambda q: q in fast_set, 25)
slow, slow_ms = fastest(lambda q: linear_contains(items, q), 2)
times = {"binary search": fast_ms, "linear scan": slow_ms}
os.makedirs("results", exist_ok=True)
with open("results/speed.csv", "w") as f:
    f.write("condition,items,queries,milliseconds\\n" + "".join(f"{name},{len(items)},{len(queries)},{ms}\\n" for name, ms in times.items()))
print(json.dumps({"speedup": round(slow_ms / max(fast_ms, 1e-6), 2), "correct": float(fast == slow), "binary_search_ms": fast_ms, "linear_scan_ms": slow_ms}))
"""
# The benchmark of the idea the demo goes on with when autopilot has time left.
SHORT = """import json
import os
import random
import sys
import time

sys.path.insert(0, ".")
from system import SortedSet, linear_contains

random.seed(int(os.environ.get("AGEN1_SEED", 0)))
items = random.sample(range(8), 4)
queries = [random.randrange(8) for _ in range(20000)]
fast_set = SortedSet(items)
scans, searches = [], []
for _ in range(5):
    start = time.perf_counter()
    slow = [linear_contains(items, q) for q in queries]
    middle = time.perf_counter()
    fast = [q in fast_set for q in queries]
    end = time.perf_counter()
    scans.append(middle - start)
    searches.append(end - middle)
# Whatever else the computer does can only slow a pass down, so the fastest one counts.
os.makedirs("results", exist_ok=True)
with open("results/short.csv", "w") as f:
    f.write("condition,pass,milliseconds\\n" + "".join(f"{name},{i + 1},{round(s * 1000, 3)}\\n" for name, all_passes in (("linear scan", scans), ("binary search", searches)) for i, s in enumerate(all_passes)))
print(json.dumps({"time_ratio": round(min(scans) / max(min(searches), 1e-9), 3), "correct": float(fast == slow)}))
"""
# How a search does as its list grows, and how many comparisons it needs at most, counted case by case.
SWEEP = """import json
import os
import random
import sys
import time

sys.path.insert(0, ".")
from system import SortedSet, linear_contains

random.seed(int(os.environ.get("AGEN1_SEED", 0)))
ratios = {}
for size in (4, 64, 1024, 4096):
    items = random.sample(range(size * 2), size)
    queries = [random.randrange(size * 2) for _ in range(max(200, 200000 // size))]
    fast_set, scans, searches = SortedSet(items), [], []
    for turn in range(25):
        start = time.perf_counter()
        fast = [q in fast_set for q in queries]
        searches.append(time.perf_counter() - start)
        if turn < 3:
            start = time.perf_counter()
            assert fast == [linear_contains(items, q) for q in queries]
            scans.append(time.perf_counter() - start)
    ratios[f"times_faster_{size}_items"] = round(min(scans) / max(min(searches), 1e-9), 2)
os.makedirs("results", exist_ok=True)
with open("results/sweep.csv", "w") as f:
    f.write("condition,times_faster\\n" + "".join(f"{name.split('_')[2]} items,{ratio}\\n" for name, ratio in ratios.items()))
print(json.dumps({**ratios, "largest_change": round(max(ratios.values()) / max(min(ratios.values()), 1e-9), 2)}))
"""
COUNT = """import json
import math
import os


def comparisons(size, wanted):
    low, high, count = 0, size, 0
    while low < high:
        middle, count = (low + high) // 2, count + 1
        if middle < wanted:
            low = middle + 1
        else:
            high = middle
    return count


# Every list of up to 256 items and every place in it, against the bound that was derived.
most = {size: max(comparisons(size, wanted) for wanted in range(size + 1)) for size in range(1, 257)}
gaps = [count - (math.floor(math.log2(size)) + 1) for size, count in most.items()]
os.makedirs("results", exist_ok=True)
with open("results/count.csv", "w") as f:
    f.write("items,most_comparisons,bound\\n" + "".join(f"{size},{most[size]},{math.floor(math.log2(size)) + 1}\\n" for size in (1, 2, 3, 4, 7, 8, 100, 255, 256)))
print(json.dumps({"largest_excess": max(gaps), "cases": sum(size + 1 for size in range(1, 257))}))
"""
SPEEDUP = {'name': 'speedup', 'command': 'python3 bench/speed.py', 'metric': 'speedup', 'goal': 'max', 'target': 2, 'hypothesis': 'H1', 'timeout': 60}
SHORT_LISTS = {'name': 'short_lists', 'command': 'python3 bench/short.py', 'metric': 'time_ratio', 'goal': 'min', 'target': 1, 'hypothesis': 'H2', 'timeout': 60}
MANIFEST = {'benchmarks': [SPEEDUP]}
TIMED = {'baseline': 'linear scan', 'conditions': ['binary search', 'linear scan'], 'formula': 'time(linear scan) / time(binary search)', 'metric': 'speedup'}
LONG_LISTS = 'Time 2000 membership queries over 5000 synthetic integers with binary search and with a linear scan.'
# One aim of each kind, and the program that settles it. Only the first list of a study is that long; the scout's idea is about short ones.
AIMS = {
    'hypothesis': {'path': 'bench/speed.py', 'code': BENCH, 'benchmark': SPEEDUP, 'design': {
        'kind': 'hypothesis', 'statement': 'DEMO: a sorted array with binary search answers membership queries at least twice as fast as a linear scan.', 'experiment': LONG_LISTS,
        **TIMED, 'if_true': 50, 'if_false': 1, 'goal': 'max', 'target': 2},
        'summary': 'timed 2000 membership queries over 5000 random integers, binary search versus a linear-scan baseline.'},
    'short': {'path': 'bench/short.py', 'code': SHORT, 'benchmark': SHORT_LISTS, 'design': {
        'kind': 'hypothesis', 'statement': 'DEMO: on a list of 4 items a linear scan is at least as fast as binary search.',
        'experiment': 'Time 20000 membership queries over 4 synthetic integers with a linear scan and with binary search.', 'baseline': 'binary search',
        'conditions': ['linear scan', 'binary search'], 'formula': 'time(linear scan) / time(binary search)', 'metric': 'time_ratio', 'if_true': .8, 'if_false': 2, 'goal': 'min', 'target': 1},
        'summary': 'timed 20000 membership queries over 4 random integers, a linear scan versus a binary-search baseline.'},
    'measurement': {'path': 'bench/speed.py', 'code': BENCH, 'benchmark': {**SPEEDUP, 'target': None}, 'design': {
        'kind': 'measurement', 'statement': 'DEMO: how many times faster binary search answers membership queries than a linear scan, on 5000 integers.', 'experiment': LONG_LISTS,
        **TIMED, 'expected': [5, 500]},
        'summary': 'timed 2000 membership queries over 5000 random integers with both methods; the speedup is the ratio of the two times.'},
    'exploration': {'path': 'bench/sweep.py', 'code': SWEEP, 'benchmark': {'name': 'sweep', 'command': 'python3 bench/sweep.py', 'metric': 'largest_change', 'goal': 'max', 'timeout': 60}, 'design': {
        'kind': 'exploration', 'statement': 'DEMO: how the speedup of binary search over a linear scan changes with the length of the list, from 4 to 4096 items.',
        'experiment': 'Time both searches on lists of 4, 64, 1024 and 4096 synthetic integers. Seeds 1000 and above are kept aside.',
        'baseline': 'linear scan', 'conditions': ['4 items', '64 items', '1024 items', '4096 items'], 'formula': 'largest speedup / smallest speedup', 'metric': 'largest_change', 'expected': [10, 1000]},
        'summary': 'the speedup grows with the length of the list, and on the shortest list the linear scan keeps up with binary search: that stood out.'},
    'requirement': {'path': 'bench/speed.py', 'code': BENCH, 'benchmark': SPEEDUP, 'design': {
        'kind': 'requirement', 'statement': 'DEMO: the finished set answers 2000 membership queries at least twice as fast as a linear scan, with the same answers.',
        'experiment': 'Build a sorted set that searches by halving. ' + LONG_LISTS, **TIMED, 'if_true': 50, 'if_false': 1, 'goal': 'max', 'target': 2},
        'summary': 'built the set and timed it on 2000 queries that were not used while building; every answer agrees with the linear scan.'},
    'derivation': {'path': 'bench/count.py', 'code': COUNT, 'benchmark': {'name': 'count', 'command': 'python3 bench/count.py', 'metric': 'largest_excess', 'goal': 'min', 'target': 0, 'timeout': 60}, 'design': {
        'kind': 'derivation', 'statement': 'DEMO: binary search over n sorted items needs at most floor(log2 n) + 1 comparisons.',
        'experiment': 'Count the comparisons for every list of up to 256 items and every place in it, and compare the largest count with the bound.',
        'baseline': 'the derived bound', 'conditions': [], 'formula': 'largest count - (floor(log2 n) + 1)', 'metric': 'largest_excess', 'if_true': 0, 'if_false': 1, 'goal': 'min', 'target': 0},
        'summary': 'counted every case up to 256 items; no list needs more comparisons than the bound allows.'},
    'replication': {'path': 'bench/speed.py', 'code': BENCH, 'benchmark': SPEEDUP, 'design': {
        'kind': 'replication', 'statement': 'DEMO: the synthetic source reports that binary search is at least twice as fast as a linear scan on 5000 integers.', 'experiment': LONG_LISTS,
        **TIMED, 'if_true': 50, 'if_false': 1, 'goal': 'max', 'target': 2},
        'summary': 'repeated the comparison of the synthetic source with 2000 queries over 5000 random integers.'}}
TABLES = {'bench/speed.py': 'the time of each search for the same queries.', 'bench/short.py': 'each pass of both searches over a list of 4 items.',
          'bench/sweep.py': 'how many times faster binary search is, by the length of the list.', 'bench/count.py': 'the most comparisons that any search needed, beside the derived bound.'}
KINDS = {'measurements': 'measurement', 'explorations': 'exploration', 'requirements': 'requirement', 'derivations': 'derivation', 'published results': 'replication'}


# The lab's own thoughts, and those of the two made-up models it asks.
OTHER_MODELS = ('demo-adviser-large:9b', 'demo-adviser-small:3b')


def mind(system, prompt):
    """What the lab thinks at each of its four moments, and once it has heard the others."""
    asked = {settle: re.findall(rf'^- (W\d+) \({settle}\)', prompt, re.M) for settle in ('read', 'measure', 'ask')}
    settled = lambda settle, answer: [{'id': one, 'answer': answer} for one in asked[settle]]
    if 'now you hear what others said' in system:
        return {'weighed': 'DEMO: the others expect the same. One reminded the lab that very short lists may behave differently, which is worth measuring.',
                'settled': settled('ask', 'DEMO: yes, when the list is searched only once.'),
                'questions': [{'question': 'DEMO: at which length does a linear scan catch up?', 'why': 'It limits the answer.', 'settle': 'measure'}] if 'Nothing is planned yet' not in prompt and '"way"' in prompt else []}
    fixed = re.search(r'The way of working is fixed: (\w+)', system)
    way = fixed[1] if fixed else rule_way(re.search(r'The question: (.*)', prompt)[1]) if 'Engineers can write and run code' in prompt else 'read'
    belief = {'answer': 'DEMO: binary search answers membership queries many times faster than a linear scan on a long list.', 'because': 'DEMO: it looks at far fewer items.',
              'would_change': 'DEMO: a linear scan that keeps up on a list of 5000 items.'}
    if 'Nothing is planned yet' in system:
        other = 'test' if way != 'test' else 'measure'
        return {'asked': 'DEMO: whether it pays to sort a list first when it is searched again and again.', 'good_answer': 'DEMO: a measured speedup, and the length of list it holds for.',
                'assumptions': ['DEMO: the list is searched often enough to pay for sorting it.'], **belief, 'sure': 'fairly sure',
                'ways': [{'way': way, 'for': 'DEMO: the words of the question ask for it.', 'against': 'DEMO: it says little about why.'},
                         {'way': other, 'for': 'DEMO: a clear yes or no.', 'against': 'DEMO: the question does not ask for one.'}],
                'way': way, 'why': f'DEMO: the words of the question ask for it ({WAYS[way].title.lower()}).', 'would_change_way': 'DEMO: a result that nobody can explain.',
                'questions': [{'question': 'DEMO: how much faster is binary search on 5000 items?', 'why': 'It is the answer.', 'settle': 'measure'},
                              {'question': 'DEMO: which comparisons have been published?', 'why': 'To check the measurement against them.', 'settle': 'read'},
                              {'question': 'DEMO: would anybody still choose a linear scan?', 'why': 'It shows where the answer stops.', 'settle': 'ask'}]}
    if 'The lab has read.' in system:
        return {**belief, 'sure': 'fairly sure', 'settled': settled('read', 'DEMO: the synthetic source reports one.'), 'way': way, 'why': 'DEMO: nothing that was read speaks against it.',
                'surprise': '', 'changed': '', 'questions': []}
    if 'The first results are in.' in system:
        return {**belief, 'sure': 'fairly sure', 'settled': settled('measure', 'DEMO: the engine measured it.'), 'surprise': 'DEMO: how large the difference is.',
                'explanations': [{'why': 'DEMO: a linear scan looks at every item.', 'test': 'DEMO: count the comparisons.'}], 'way': way, 'why': 'DEMO: it has worked.', 'changed': '', 'questions': []}
    return {**belief, 'sure': 'sure', 'settled': settled('measure', 'DEMO: the engine measured it.') + settled('read', 'DEMO: the synthetic source reports one.'),
            'objection': 'DEMO: only one length of list was timed.', 'reply': 'DEMO: the difference is far larger than the change in length could explain.', 'changed': 'DEMO: at first this was a guess; now it was measured.'}


def adviser(model, system, prompt):
    """An independent view, a little different for each of the two."""
    large = model == OTHER_MODELS[0]
    replies = {one: 'DEMO: yes, when the list is searched only once.' for one in re.findall(r'^(W\d+): ', prompt, re.M)}
    if 'Look for the strongest reason why it may be wrong' in system:
        return {'objection': 'DEMO: only one length of list was timed.' if large else 'DEMO: the time for sorting was left out.', 'serious': False, 'check': 'DEMO: time shorter lists too.', 'sure': 'leaning'}
    if 'The lab has read, and asks for your judgement' in system:
        return {'replies': replies, 'overlooked': ''}
    if 'The lab has its first results' in system:
        return {'answer': 'DEMO: sorting first pays off on long lists.', 'because': 'DEMO: the difference is large.', 'explanation': 'DEMO: far fewer comparisons.', 'rival': 'DEMO: the scan is slow because it runs in Python.',
                'question': 'DEMO: time both on a list of 4 items.', 'sure': 'fairly sure', 'replies': replies}
    fixed = re.search(r'The way of working is fixed: (\w+)', prompt)
    way = fixed[1] if fixed else rule_way(re.search(r'The question: (.*)', prompt)[1]) if large and 'Engineers can write and run code' in prompt else 'read'
    return {'asked': 'DEMO: when to sort first.', 'answer': 'DEMO: binary search wins on long lists.' if large else 'DEMO: it depends on the length of the list.', 'sure': 'fairly sure' if large else 'guess',
            'because': 'DEMO: it is in every textbook.' if large else 'DEMO: on very short lists a scan has less to set up.', 'way': way, 'why': 'DEMO: it is easy to measure.' if way != 'read' else 'DEMO: others have measured it.',
            'overlooked': 'DEMO: the time it takes to sort.' if large else 'DEMO: very short lists.', 'question': 'DEMO: how long is the list?', 'replies': replies}


def lead(brief):
    """Plan one task per untested hypothesis, and end the build after two tasks."""
    untested = re.search(r'untested: (\[[^\]]*\]|none)', brief)
    untested = json.loads(untested.group(1)) if untested and untested.group(1) != 'none' else []
    tasks = len(re.findall(r'^#\d+ \[', brief, re.M))
    if untested and tasks < 2:
        return json.dumps({'tasks': [{'title': f'Build and benchmark {untested[0]}', 'hypothesis': untested[0],
                                      'instructions': 'Write the system and its benchmark, run it, and record the measured result.'}], 'done': False})
    return json.dumps({'tasks': [], 'done': True, 'reason': 'Demo lead: every hypothesis has a result' if not untested else 'Demo lead: stopping after two tasks'})


def engineer(messages):
    turn = sum(m['role'] == 'assistant' for m in messages)
    task = re.search(r'\b([A-Z][a-z ]+) ([HMERDP]\d+) in full: (.*)', messages[1]['content'])
    aim_id, kind = (task[2], 'short' if '"time_ratio"' in task[3] else KINDS.get(task[1].lower() + 's', 'hypothesis')) if task else ('H1', 'hypothesis')
    aim = AIMS[kind]
    # The benchmarks of other aims stay as they were registered; this one gets its own.
    listed = re.search(r'^Benchmarks: (\[\{.*\}\])$', messages[-1]['content'], re.M)
    known = {a['benchmark']['name']: a['benchmark'] for a in AIMS.values()}
    others = [{**next(known[n] for n in sorted(known, key=len, reverse=True) if b['name'].startswith(n)), 'name': b['name'], 'hypothesis': b['hypothesis']}
              for b in (json.loads(listed[1]) if listed else []) if b['hypothesis'] != aim_id]
    own = {**aim['benchmark'], 'hypothesis': aim_id}
    if any(b['name'] == own['name'] for b in others):
        own['name'] += '_' + aim_id.lower()
    steps = [
        {'tool': 'write_file', 'args': {'path': 'system.py', 'content': SYSTEM}},
        {'tool': 'write_file', 'args': {'path': aim['path'], 'content': aim['code']}},
        {'tool': 'write_file', 'args': {'path': 'benchmarks.json', 'content': json.dumps({'benchmarks': [*others, own]}, indent=2)}},
        {'tool': 'run_benchmarks', 'args': {}},
    ]
    if turn < len(steps):
        return json.dumps(steps[turn])
    if turn == len(steps):
        measured = re.search(rf'"{own["name"]}", "status": "\w+", "value": (-?[0-9.]+)', messages[-1]['content'])
        value = float(measured[1]) if measured else None
        if value is None:
            verdict = 'inconclusive'
        elif own.get('target') is None:
            verdict = 'answered'
        else:
            verdict = 'supported' if (value <= own['target'] if own['goal'] == 'min' else value >= own['target']) else 'refuted'
        return json.dumps({'tool': 'record_result', 'args': {'hypothesis': aim_id, 'verdict': verdict, 'summary': 'Synthetic demo: ' + aim['summary'],
                                                             'metrics': {} if value is None else {own['metric']: value}}})
    if turn == len(steps) + 1:
        return json.dumps({'tool': 'add_table', 'args': {'path': aim['path'].replace('bench/', 'results/').replace('.py', '.csv'), 'caption': 'DEMO: ' + TABLES[aim['path']], 'hypothesis': aim_id}})
    return json.dumps({'tool': 'finish', 'args': {'reason': 'Offline demonstration build complete'}})


def scout(messages):
    """Search once, then propose one idea; the lab has it already when it looks again."""
    turn = sum(m['role'] == 'assistant' for m in messages)
    if turn == 0:
        return json.dumps({'tool': 'search_papers', 'args': {'query': 'synthetic demonstration short lists'}})
    if turn == 1:
        return json.dumps({'tool': 'propose', 'args': {
            'title': 'DEMO: find out whether a linear scan is the faster search on very short lists', 'how': 'Time both searches on lists of 4 items with the same queries, and compare the two times.',
            'why': 'The demo timed only lists of 5000 items, where binary search always wins.', 'gain': 'A rule for when sorting first is not worth it.'}})
    return json.dumps({'tool': 'finish', 'args': {'reason': 'DEMO: nothing else is worth the time.'}})


class DemoHTTP:
    async def json(self, url, **kwargs):
        await asyncio.sleep(.02)
        if url.endswith('/models'):
            return {'data': [{'id': model} for model in OTHER_MODELS]}
        if url.endswith('/chat/completions'):
            messages = kwargs['body']['messages']
            system = messages[0]['content']
            if 'You are asked for your independent view by a research lab' in system:
                return reply(json.dumps(adviser(kwargs['body']['model'], system, messages[1]['content'])) if 'Return only JSON' in system else 'DEMO: I would time both and trust the numbers.')
            if 'You are the mind of an autonomous research lab' in system:
                return reply(json.dumps(mind(system, messages[1]['content'])))
            if 'Propose the follow-up that most changes' in system:
                return reply(json.dumps({'hypotheses': [], 'enough': 'DEMO: the measured speedup answers the question.'}))
            if 'You turn research findings into testable hypotheses' in system or 'You set up what a study has to find out' in system:
                return reply(scientist(system, messages[1]['content']))
            if 'You are an engineer in an autonomous research lab' in system:
                return reply(engineer(messages))
            if 'You lead the engineering team' in system:
                return reply(lead(messages[1]['content']))
            if "You compress an AI agent's working memory" in system:
                return reply('Demo summary: I worked through my task step by step; the earlier turns are condensed here.')
            if 'You are a research analyst' in system:
                cited = re.search(r'\[(S[0-9a-f]{10})\]', messages[1]['content'])
                return reply('Demo digest: the findings in this part concern the synthetic source' + (f' [{cited.group(1)}].' if cited else '.'))
            if 'You are a fact-checker' in system:
                claims = json.loads(messages[1]['content'].split('\nExperiment records: ')[0])['claims']
                return reply(json.dumps({'checks': [{'claim': c['claim'], 'verdict': 'supported', 'problem': '', 'revision': ''} for c in claims]}))
            if 'You are the editor of a research paper' in system:
                planned = json.loads(re.search(r'\{"topic".*', messages[1]['content'], re.S)[0])['planned_sections']
                return reply(json.dumps({'sections': planned, 'leave_out': [], 'charts': []}))
            if 'You are the scout of an autonomous research lab' in system:
                return reply(scout(messages))
            if 'You look back at how an autonomous research lab worked' in system:
                return reply(json.dumps({'lessons': []}))
            if 'You are the skeptic of a research lab' in system:
                return reply(json.dumps({'problems': [], 'findings': []}))
            if 'You review the code of a research experiment' in system:
                return reply(json.dumps({'issues': []}))
            if "You review a research team's progress" in system:
                return reply(json.dumps({'answered': ['Q1', 'Q2'], 'gaps': []}))
            if 'You plan literature research' in system:
                count = int(re.search(r'Workers: (\d+)', messages[1]['content']).group(1))
                way = rule_way(re.search(r'Topic: (.*)', messages[1]['content'])[1])
                content = json.dumps({'goal': 'DEMO: show whether binary search beats a linear scan for membership queries, with a measured speedup.',
                                      'deliverable': 'a measured comparison', 'study_type': 'empirical', 'domain': 'algorithms',
                                      'questions': [{'id': 'Q1', 'question': 'How fast is binary search against a linear scan?'},
                                                    {'id': 'Q2', 'question': 'When does sorting first pay off?'}],
                                      'success_criteria': ['a speedup of at least 2 measured over repeated trials'],
                                      'figures': ['the speedup across benchmark runs'],
                                      'way': way, 'way_reason': f'DEMO: the words of the question ask for it ({WAYS[way].title.lower()})',
                                      'needs_code': True, 'code_reason': 'DEMO: a speedup has to be measured here.', 'approach': 'Time both methods on the same queries.',
                                      'needs_figures': True, 'figures_reason': 'DEMO: the runs show how the speedup varies.', 'max_hypotheses': 1,
                                      'paper': [{'heading': 'Introduction', 'purpose': 'the question'}, {'heading': 'How the Two Searches Were Timed', 'purpose': 'the method'},
                                                {'heading': 'Measured Speedup', 'purpose': 'the results'}, {'heading': 'Limitations', 'purpose': 'what the demo cannot show'},
                                                {'heading': 'Conclusion', 'purpose': 'the answer'}],
                                      'assignments': [{'questions': ['Q1'], 'task': f'DEMO: examine synthetic evidence from perspective {i+1}'} for i in range(count)]})
            elif 'Write a rigorous' in system:
                sid = re.search(r'"(S[0-9a-f]{10})"', messages[1]['content']).group(1)
                content = f'# Offline demonstration paper\n\n## Abstract\nThis is synthetic demonstration data, not real research.\n\n## Method\nAn offline transport supplied a fictional source.\n\n## Findings\nThe demo exercised retrieval and note-taking [{sid}].\n\n## Limitations\nNo scientific conclusions may be drawn.\n\n## Conclusion\nThe workflow executed successfully.'
                # One JSON value per labelled line, in whatever order the writer's request has them.
                fields = dict(re.findall(r'^(Evidence|Experiments|Figures and tables): (.*)$', messages[1]['content'], re.M))
                evidence, experiments_text, catalog_text = json.loads(fields['Evidence']), fields.get('Experiments'), fields.get('Figures and tables')
                if experiments_text:
                    experiments = json.loads(experiments_text)
                    content += '\n\n## Results (synthetic demo)\n' + '\n'.join(
                        f"- {b['name']} ({b.get('hypothesis') or 'no hypothesis'}): {b['status']}, latest {b['latest']}, measured by the engine." for b in experiments['benchmarks_measured_by_engine'])
                    content += '\n' + '\n'.join(f"- {r['hypothesis']}: {r['verdict']}." for r in experiments['recorded_results'])
                # Each figure and table goes where its marker is.
                for item in json.loads(catalog_text) if catalog_text else []:
                    said = re.sub(r'^[A-Z](?=[a-z])', lambda m: m[0].lower(), item['caption'])
                    content += f"\n\n{item['label']} shows {said}\n\n{item['marker']}"
                if evidence.get('materials'):
                    content += '\n\n## Supplied context (unverified)\n' + '\n'.join('- ' + m['title'] + ' [' + m['id'] + ']' for m in evidence['materials'])
            else:
                turns = sum(m['role'] == 'assistant' for m in messages)
                # The status, with the shared evidence, is appended to the newest message.
                context = json.JSONDecoder().raw_decode(messages[-1]['content'].split('Shared evidence:\n', 1)[1])[0]
                supplied = context.get('materials', [])
                if supplied and turns == 0:
                    content = json.dumps({'tool': 'read_material', 'args': {'source_id': supplied[0]['id']}})
                    return {'choices': [{'message': {'content': content}}], 'usage': {'total_tokens': 100}}
                if supplied and turns == 1:
                    task = system.split('Your assignment:')[-1].split('\n')[0]
                    content = json.dumps({'tool': 'note', 'args': {'text': 'Synthetic demo: inspected supplied context (unverified): ' + supplied[0]['title'] + '; ' + task, 'citations': [supplied[0]['id']]}})
                    return {'choices': [{'message': {'content': content}}], 'usage': {'total_tokens': 100}}
                turns -= 2 if supplied else 0
                if turns == 0:
                    content = json.dumps({'tool': 'search_papers', 'args': {'query': 'synthetic demonstration'}})
                elif turns == 1:
                    sid = re.search(r'"(S[0-9a-f]{10})"', messages[-1]['content']).group(1)
                    task = system.split('Your assignment:')[-1].split('\n')[0]
                    content = json.dumps({'tool': 'note', 'args': {'text': 'Synthetic demo finding: ' + task, 'citations': [sid]}})
                else:
                    content = json.dumps({'tool': 'finish', 'args': {'reason': 'Offline demonstration complete'}})
            return {'choices': [{'message': {'content': content}}], 'usage': {'total_tokens': 100}}
        if 'api.semanticscholar.org' in url:
            return {'data': [{'paperId': 'demo-only', 'title': 'Synthetic demonstration source (not a real paper)',
                             'url': 'https://example.invalid/demo', 'abstract': 'Fictional fixture used only to test workflow execution.', 'year': 2026, 'authors': []}]}
        raise RuntimeError('Offline demo blocks all other network destinations')

    async def request(self, url, **kwargs):
        raise RuntimeError('Offline demo does not fetch real web pages or PDFs')
