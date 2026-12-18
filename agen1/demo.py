"""Deterministic offline transport for demonstrations, never a research source."""
import asyncio
import json
import re


def reply(content):
    return {'choices': [{'message': {'content': content}}], 'usage': {'total_tokens': 100}}


def scientist(prompt):
    sid = re.search(r'"(S[0-9a-f]{10})"', prompt)
    return json.dumps({'hypotheses': [{
        'statement': 'DEMO: a sorted array with binary search answers membership queries at least twice as fast as a linear scan.',
        'rationale': 'Synthetic demonstration rationale' + (f' [{sid.group(1)}]' if sid else ''),
        'citations': [sid.group(1)] if sid else [],
        'experiment': 'Time 2000 membership queries over 5000 synthetic integers with binary search and with a linear scan.',
        'baseline': 'linear scan', 'conditions': ['binary search', 'linear scan'], 'formula': 'time(linear scan) / time(binary search)', 'metric': 'speedup', 'if_true': 50, 'if_false': 1, 'goal': 'max', 'target': 2}]})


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
start = time.perf_counter()
fast = [q in fast_set for q in queries]
middle = time.perf_counter()
slow = [linear_contains(items, q) for q in queries]
end = time.perf_counter()
print(json.dumps({"speedup": round((end - middle) / max(middle - start, 1e-9), 2), "correct": float(fast == slow),
                  "binary_search_ms": round((middle - start) * 1000, 3), "linear_scan_ms": round((end - middle) * 1000, 3)}))
"""
MANIFEST = {'benchmarks': [{'name': 'speedup', 'command': 'python3 bench/speed.py', 'metric': 'speedup', 'goal': 'max',
                            'target': 2, 'hypothesis': 'H1', 'timeout': 60}]}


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
    steps = [
        {'tool': 'write_file', 'args': {'path': 'system.py', 'content': SYSTEM}},
        {'tool': 'write_file', 'args': {'path': 'bench/speed.py', 'content': BENCH}},
        {'tool': 'write_file', 'args': {'path': 'benchmarks.json', 'content': json.dumps(MANIFEST, indent=2)}},
        {'tool': 'run_benchmarks', 'args': {}},
    ]
    if turn < len(steps):
        return json.dumps(steps[turn])
    if turn == len(steps):
        measured = re.search(r'"speedup", "status": "\w+", "value": ([0-9.]+)', messages[-1]['content'])
        speedup = float(measured.group(1)) if measured else None
        return json.dumps({'tool': 'record_result', 'args': {
            'hypothesis': 'H1', 'verdict': 'inconclusive' if speedup is None else 'supported' if speedup >= 2 else 'refuted',
            'summary': 'Synthetic demo: timed 2000 membership queries over 5000 random integers, binary search versus a linear-scan baseline.',
            'metrics': {} if speedup is None else {'speedup': speedup}}})
    return json.dumps({'tool': 'finish', 'args': {'reason': 'Offline demonstration build complete'}})


class DemoHTTP:
    async def json(self, url, **kwargs):
        await asyncio.sleep(.02)
        if url.endswith('/chat/completions'):
            messages = kwargs['body']['messages']
            system = messages[0]['content']
            if 'Your first hypotheses have been tested' in system:
                return reply(json.dumps({'hypotheses': [], 'enough': 'DEMO: the measured speedup answers the question.'}))
            if 'You turn research findings into testable hypotheses' in system:
                return reply(scientist(messages[1]['content']))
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
            if 'You are the skeptic of a research lab' in system:
                return reply(json.dumps({'problems': [], 'findings': []}))
            if 'You review the code of a research experiment' in system:
                return reply(json.dumps({'issues': []}))
            if "You review a research team's progress" in system:
                return reply(json.dumps({'answered': ['Q1', 'Q2'], 'gaps': []}))
            if 'You plan literature research' in system:
                count = int(re.search(r'Workers: (\d+)', messages[1]['content']).group(1))
                content = json.dumps({'goal': 'DEMO: show whether binary search beats a linear scan for membership queries, with a measured speedup.',
                                      'deliverable': 'a measured comparison', 'study_type': 'empirical', 'domain': 'algorithms',
                                      'questions': [{'id': 'Q1', 'question': 'How fast is binary search against a linear scan?'},
                                                    {'id': 'Q2', 'question': 'When does sorting first pay off?'}],
                                      'success_criteria': ['a speedup of at least 2 measured over repeated trials'],
                                      'figures': ['the speedup across benchmark runs'],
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
                    content += f"\n\n{item['label']} shows {item['caption'][0].lower() + item['caption'][1:]}\n\n{item['marker']}"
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
