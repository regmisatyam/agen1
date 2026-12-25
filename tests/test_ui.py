import contextlib
import http.client
import http.server
import io
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from agen1 import cli, ideas, refine, storage, ui
from agen1.interactive import Session
from agen1.storage import Journal, atomic_json

KEY = 'k' * 43
START = ('coordinator', 'start', 'Research topic: x', {'hours': 1, 'model': 'm'})
TASK = ('lead', 'task', 'Task #1', {'task': {'id': 1, 'title': 'Write the benchmark', 'instructions': 'Do it'}})
CALL = ('engineer-1', 'tool_call', 'Calling shell: ls', {'tool': 'shell', 'args': {'command': 'ls'}})
RESULT = ('engineer-1', 'tool_result', 'shell completed (exit 0)', {'result': {'exit_code': 0, 'output': 'a.py'}})
END = ('coordinator', 'complete', 'Run complete', {'elapsed_seconds': 60, 'tokens': 7})


class LabFolder(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root / 'runs'
        self.folder.mkdir()
        environment = patch.dict(os.environ, {'AGEN1_HOME': str(self.root / 'home'), 'AGEN1_SETTINGS': str(self.root / 'home' / 'settings.json'), 'AGEN1_LESSONS': str(self.root / 'home' / 'lessons.json'),
                                              'AGEN1_FEEDBACK': str(self.root / 'home' / 'feedback.json'), 'AGEN1_MEMORY': 'off'})
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop('AGEN1_AUTOPILOT', None)
        self.lab = ui.Lab(self.folder, KEY)

    def make(self, name, *events, topic='Which search is faster?', finished=True, **files):
        """A run as its files show it. files: hypotheses=[...] writes hypotheses.json."""
        directory = self.folder / name
        directory.mkdir()
        self.log(directory, *(events or (START, TASK, CALL, RESULT, *([END] if finished else []))))
        atomic_json(directory / 'state.json', {'topic': topic, 'sources': {}, 'notes': []})
        atomic_json(directory / 'status.json', {'phase': 'complete' if finished else 'build', 'topic': topic, 'tokens': 7, 'sources': 3, 'session_remaining_seconds': 50})
        for file, content in files.items():
            atomic_json(directory / f'{file}.json', content)
        if finished:
            (directory / 'paper.md').write_text('# Paper')
            (directory / 'paper.html').write_text('<h1>Paper</h1>')
        return directory

    @staticmethod
    def log(directory, *events):
        journal = Journal(directory, quiet=True)
        for agent, kind, summary, data in events:
            journal.event(agent, kind, summary, **data)


class ServerTests(LabFolder):
    def setUp(self):
        super().setUp()
        self.server, self.port = ui.open_server(self.folder, 0, KEY)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .02}, daemon=True).start()

    def ask(self, path, body=None, key=KEY, method=None, **headers):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            connection.request(method or ('GET' if body is None else 'POST'), path, body if isinstance(body, (bytes, type(None))) else json.dumps(body), {**({'X-Agen1': key} if key else {}), **headers})
            response = connection.getresponse()
            content = response.read()
            return response.status, json.loads(content) if response.headers['Content-Type'].startswith('application/json') else content.decode(), response.headers
        finally:
            connection.close()

    def test_nothing_is_told_or_done_without_the_key(self):
        self.make('one')
        for key in (None, '', 'wrong', KEY[:-1], 'ü'.encode()):
            for path, body in (('/api/runs', None), ('/api/run/one', None), ('/api/settings', None), ('/api/start', {'question': 'x', 'demo': True}), ('/api/run/one/stop', {}), ('/nowhere', None)):
                self.assertEqual(self.ask(path, body, key)[0], 401, (path, key))
        status, answer, headers = self.ask('/api/runs')
        self.assertEqual((status, [r['name'] for r in answer['runs']], headers['Cache-Control']), (200, ['one'], 'no-store'))
        # The page itself has no secret in it; it says what to do.
        for path in ('/', '/app.js', '/style.css', '/icon.svg'):
            status, page, headers = self.ask(path, key=None)
            self.assertEqual((status, KEY in page), (200, False), path)
            self.assertIn("default-src 'none'", headers['Content-Security-Policy'])
        self.assertIsNone(headers['Set-Cookie'])

    def test_only_this_computer_is_answered(self):
        # A website that lets its name point to this computer sends its own name along.
        for host in ('evil.example', f'evil.example:{self.port}', '127.0.0.1', f'127.0.0.1:{self.port + 1}'):
            self.assertEqual(self.ask('/', Host=host)[0], 403, host)
            self.assertEqual(self.ask('/api/runs', Host=host)[0], 403, host)
        self.assertEqual(self.ask('/api/runs', Host=f'localhost:{self.port}')[0], 200)
        self.assertEqual(self.server.server_address[0], '127.0.0.1')

    def test_what_makes_no_sense_is_refused_with_a_reason(self):
        self.make('one')
        for path, body, status, words in (('/api/nothing', None, 404, 'nothing at this address'), ('/api/run/two', None, 404, 'There is no run two'), ('/api/run/one/job/99', None, 404, 'No such job'), ('/api/run/one/event/3/5', None, 404, 'No event'),
                                          ('/api/start', b'not json', 400, 'Expecting value'), ('/api/start', [1], 400, 'JSON object'), ('/api/start', {}, 400, 'question first'), ('/api/run/one/stop', {}, 409, 'already ended'),
                                          ('/api/run/one/ideas/I1', {'do': 'sing'}, 400, 'choose or dismiss'), ('/api/run/one/go-on', {'what': 'dance'}, 400, 'what is'), ('/api/run/one/autopilot', {'mode': 'perhaps'}, 400, 'on, suggest'),
                                          ('/api/run/one/message', {'text': ' '}, 400, '')):
            got = self.ask(path, body)
            self.assertEqual(got[0], status, (path, got[1]))
            self.assertIn(words, got[1]['error'])
        self.assertEqual(self.ask('/api/start', b'{}', **{'Content-Length': str(ui.LARGEST_BODY + 1)})[0], 400)
        self.assertEqual(self.ask('/api/start', None, method='POST', **{'Transfer-Encoding': 'chunked'})[0], 403)

    def test_a_paper_and_a_figure_open_at_their_signed_address_and_run_nothing(self):
        directory = self.make('one', figures=[{'id': 'F1', 'file': 'figures/speed.svg', 'caption': 'Speed'}, {'id': 'T1', 'markdown': '| a |\n| - |\n| 1 |'}])
        (directory / 'figures').mkdir()
        (directory / 'figures' / 'speed.svg').write_text('<svg/>')
        (directory / 'figures' / 'notes.txt').write_text('no picture')
        (directory / 'paper.html').write_text('<h1>Paper</h1><a href="#ref-1">[1]</a><a href="https://example.org/a">A source</a>')
        paper = self.ask('/api/run/one')[1]['papers'][0]['url']
        figure = self.ask('/api/run/one/results')[1]['figures'][0]['url']
        # A source opens in a tab of its own: in the paper's place the page would block it.
        for address, content in ((paper, '<h1>Paper</h1><a href="#ref-1">[1]</a><a target="_blank" rel="noopener" href="https://example.org/a">A source</a>'), (figure, '<svg/>')):
            status, got, headers = self.ask(address, key=None)
            self.assertEqual((status, got), (200, content))
            policy = headers['Content-Security-Policy']
            self.assertEqual((policy.split()[0], "default-src 'none'" in policy, 'allow-scripts' in policy, 'allow-same-origin' in policy, 'script-src' in policy), ('sandbox', True, False, False, False), 'scripts in it do not run')
            self.assertEqual(headers['X-Content-Type-Options'], 'nosniff')
        sign = paper.split('?sign=')[1].split('&')[0]
        for address in ('/run/one/paper/1', paper.replace(sign, sign[::-1]), f'/run/one/paper/2?sign={sign}', f'/run/one/figures/speed.svg?sign={sign}'):
            self.assertEqual(self.ask(address)[0], 401, address)
        # Signed or not, only pictures of this run are figures.
        for name in ('notes.txt', '../paper.html', '..%2F..%2Ftwo', 'missing.svg'):
            self.assertIn(self.ask(self.server.lab.signed('one', 'figures', name))[0], (401, 404), name)

    def test_a_server_shows_that_it_knows_the_key_without_telling_it(self):
        status, answer, _ = self.ask('/api/hello?nonce=n1', key=None)
        self.assertEqual((status, answer['proof'], KEY in str(answer)), (200, ui.proof(KEY, 'n1', self.port, self.folder), False))
        self.assertNotEqual(answer['proof'], self.ask('/api/hello?nonce=n2', key=None)[1]['proof'])

    def test_a_page_that_is_served_already_is_used_and_a_taken_port_is_passed_over(self):
        self.assertEqual(ui.open_server(self.folder, self.port, KEY), (None, self.port))
        other = self.root / 'other'
        for folder, key in ((other, KEY), (self.folder, 'x' * 43)):
            server, port = ui.open_server(folder, self.port, key)
            server.server_close()
            self.assertGreater(port, self.port)
        with self.assertRaisesRegex(ValueError, 'up to 65535'):
            ui.open_server(self.folder, 70000, KEY)

    def test_every_answer_of_the_page_fits_what_the_page_reads(self):
        """The page is plain JavaScript that no test runs: at least each address it asks for has an answer."""
        page = (ui.APP / 'app.js').read_text(encoding='utf-8')
        asked = set(re.findall(r'"(/(?:api/)?[a-z][a-z/-]*)"', page)) | {'/' + part for part in re.findall(r'\$\{this\.path\}/([a-z-]+)', page)}
        served = ' '.join(path.pattern for path, _ in ui.GET + ui.POST)
        for path in asked:
            self.assertIn(path.removeprefix('/api'), served)
        self.assertGreater(len(asked), 9)
        for name in re.findall(r'(?:src|href)="([^"#]+)"', (ui.APP / 'index.html').read_text(encoding='utf-8')):
            self.assertTrue((ui.APP / name.lstrip('/')).is_file(), name)


class LookingTests(LabFolder):
    def test_the_key_is_made_once_and_only_you_can_read_it(self):
        key = ui.page_key()
        path = self.root / 'home' / 'ui-key'
        self.assertEqual((ui.page_key(), stat.S_IMODE(path.stat().st_mode)), (key, 0o600))
        self.assertGreater(len(key), 40)
        path.write_text('short\n')
        self.assertNotIn(ui.page_key(), (key, 'short'))

    def test_the_list_says_how_each_run_stands_and_the_working_one_comes_first(self):
        self.make('done')
        broken_off = self.make('broken-off', finished=False)
        works = self.make('works', finished=False)
        (self.folder / 'no-run').mkdir()
        (self.folder / 'notes.txt').write_text('')
        ideas.add_own(broken_off, 'Try shorter lists')
        os.utime(works / 'events.jsonl', (1, 1))
        with storage.run_lock(works):
            runs = self.lab.runs()['runs']
        self.assertEqual([(r['name'], r['state'], r['ideas']) for r in runs][0], ('works', 'working', 0))
        self.assertEqual({(r['name'], r['state'], r['ideas'], r['topic']) for r in runs[1:]}, {('done', 'finished', 0, 'Which search is faster?'), ('broken-off', 'stopped', 1, 'Which search is faster?')})

    def test_a_run_without_a_status_file_still_has_its_question(self):
        directory = self.folder / 'old'
        directory.mkdir()
        (directory / 'state.json').write_text('{"topic": "Is \\"fast\\" enough?", "sources": {')
        self.assertEqual(self.lab.runs()['runs'][0]['topic'], 'Is "fast" enough?')
        self.assertEqual(ui.Lab(self.root / 'nowhere').runs()['runs'], [])

    def test_nothing_outside_the_folder_is_a_run(self):
        self.make('one')
        (self.root / 'state.json').write_text('{}')
        for name in ('..', '.', '', '../runs/one', '/etc', 'one/../one', 'a\0b', '..\\one'):
            with self.assertRaises(ui.Missing, msg=name):
                self.lab.run(name)

    def test_the_page_gets_what_changed_and_everything_when_it_has_another_copy(self):
        directory = self.make('one', START, TASK, CALL, finished=False)
        first = self.lab.run('one')
        self.assertEqual([j['agent'] for j in first['activity']['jobs']], ['engine', 'engineer-1'])
        since, epoch = first['activity']['version'], first['epoch']
        self.assertEqual(self.lab.run('one', since, epoch)['activity']['jobs'], [])
        self.log(directory, RESULT)
        self.assertEqual([(j['agent'], j['last']['state']) for j in self.lab.run('one', since, epoch)['activity']['jobs']], [('engineer-1', 'ok')])
        self.assertEqual(len(self.lab.run('one', since, 'another')['activity']['jobs']), 2)
        # Every step and everything behind it is there on request.
        job = self.lab.job('one', first['activity']['jobs'][1]['id'])
        self.assertEqual([(s['text'], s['outcome']) for s in job['steps']], [('ls', 'a.py')])
        self.assertEqual(self.lab.event('one', *job['steps'][0]['result'])['data']['result']['output'], 'a.py')
        self.assertEqual(self.lab.event('one', *job['about']['at'])['data']['task']['instructions'], 'Do it')

    def test_only_the_runs_looked_at_last_stay_in_memory(self):
        for n in range(ui.KEPT + 2):
            self.make(f'run-{n}')
            self.lab.run(f'run-{n}')
        self.assertEqual(list(self.lab.activities), [f'run-{n}' for n in range(2, ui.KEPT + 2)])

    def test_a_run_that_starts_again_is_not_shown_as_its_last_session(self):
        directory = self.make('one', START, TASK, ('coordinator', 'stop', 'Stop requested', {}), finished=False)
        old = time.time() - 60
        # The log ended a minute ago.
        lines = (directory / 'events.jsonl').read_text()
        stamp = time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime(old))
        (directory / 'events.jsonl').write_text(re.sub(r'"time": "[^"]*"', f'"time": "{stamp}"', lines))
        view = self.lab.run('one')
        self.assertEqual((view['state'], view['starting'], view['stopping']), ('stopped', False, False))
        with storage.run_lock(directory):
            view = self.lab.run('one')
            self.assertEqual((view['state'], view['starting'], view['stopping'], view['status']), ('working', True, False, {'sources': 3}))
            storage.request_stop(directory)
            self.assertTrue(self.lab.run('one')['stopping'])
            storage.take_stop(directory)
            self.log(directory, START)
            view = self.lab.run('one')
            self.assertEqual((view['starting'], view['stopping'], view['status']['session_remaining_seconds']), (False, False, 50))
            self.log(directory, ('coordinator', 'stop', 'Stop requested', {}))
            self.assertTrue(self.lab.run('one')['stopping'], 'the engine has taken the request up')

    def test_planned_steps_ideas_and_what_you_said_are_on_the_page(self):
        sources = {'S1': {'id': 'S1', 'title': 'A paper', 'url': 'https://example.org/a'}}
        directory = self.make('one', finished=False, sources=sources, workplan={'steps': [{'id': 'P1', 'title': 'Measure', 'status': 'done'}, {'id': 'P2', 'title': 'Plot', 'hypothesis': 'H1', 'status': 'pending'}]})
        ideas.add(directory, [{'kind': 'next', 'title': 'Try shorter lists', 'why': 'w', 'how': 'h', 'sources': ['S1', 'S9']}])
        refine.add_feedback('Use three seeds', directory)
        view = self.lab.run('one')
        self.assertEqual(view['planned'], [{'id': 'P2', 'title': 'Plot', 'hypothesis': 'H1'}])
        self.assertEqual(view['ideas'][0]['links'], [{'title': 'A paper', 'url': 'https://example.org/a'}, {'title': 'S9', 'url': None}])
        self.assertEqual(([m['text'] for m in view['messages']], view['mode'], view['papers']), (['Use three seeds'], 'on', []))

    def test_results_have_verdicts_with_what_speaks_against_them(self):
        directory = self.make('one', plan={'goal': 'Find out', 'questions': [{'id': 'Q1', 'question': 'How fast?'}]},
                              hypotheses={'hypotheses': [{'id': 'H1', 'statement': 'Faster', 'metric': 'speedup', 'goal': 'max', 'target': 2}, {'id': 'H2', 'statement': 'Smaller'}]},
                              results=[{'hypothesis': 'H1', 'statement': 'Faster', 'verdict': 'supported', 'summary': '3 times', 'check': {'met': False, 'problems': ['one seed']}}],
                              results_review={'findings': [{'hypothesis': 'H1', 'severity': 'major', 'problem': 'No warm-up'}]}, reproduction={'total': 2, 'reproduced': 1},
                              code_review={'files': ['a.py'], 'issues': [{'severity': 'minor'}]}, verification={'checked': 4, 'supported': 3, 'corrected': 1})
        (directory / 'benchmarks').mkdir()
        results = self.lab.results('one')
        first, second = results['hypotheses']
        self.assertEqual((first['verdict'], first['met'], first['problems'], first['doubts'], second['verdict']), ('supported', False, ['one seed'], [{'severity': 'major', 'problem': 'No warm-up'}], 'untested'))
        self.assertEqual((results['goal'], results['questions'], len(results['checks'])), ('Find out', ['How fast?'], 3))
        self.assertIn('1 of 2 benchmarks came out the same', results['checks'][0])
        self.assertEqual((results['called'], first['word'], first['kind']), ('hypotheses', 'supported', 'hypothesis'))
        # A run that has nothing yet has empty results, and damaged files are passed over.
        for path in directory.glob('*.json'):
            path.write_text('{')
        self.assertEqual({k: v for k, v in self.lab.results('one').items() if v}, {})

    def test_each_kind_of_aim_has_its_verdict_in_its_own_words(self):
        self.make('one', hypotheses={'hypotheses': [{'id': 'M1', 'kind': 'measurement', 'statement': 'Time per query', 'metric': 'ms', 'goal': 'max'}, {'id': 'R2', 'kind': 'requirement', 'statement': 'It works', 'goal': 'max', 'target': 1}]},
                  results=[{'hypothesis': 'M1', 'verdict': 'answered', 'summary': '3 ms'}, {'hypothesis': 'R2', 'verdict': 'refuted', 'summary': 'It fails'}])
        results = self.lab.results('one')
        self.assertEqual((results['called'], [(h['word'], h['kind'], h.get('goal')) for h in results['hypotheses']]), ('aims', [('answered', 'measurement', None), ('not met', 'requirement', 'max')]))

    def test_what_the_lab_thinks_is_on_the_page(self):
        answer = {'text': 'The index wins', 'sure': 'fairly sure', 'because': 'M1', 'moment': 'after the results'}
        self.make('one', mind={'asked': 'Whether it is worth it', 'answer': answer, 'way': {'id': 'measure', 'why': 'It asks how much', 'weighed': [{'way': 'test', 'against': 'No claim'}]},
                               'questions': [{'id': 'W1', 'question': 'How long is the list?', 'settle': 'read', 'status': 'open'}], 'moments': [{'moment': 'before the plan', 'views': [{'by': 'large', 'answer': 'Yes'}]}]},
                  plan={'goal': 'x', 'strategy': {'way': 'measure', 'way_reason': 'It asks how much'}})
        self.make('two')
        self.make('three', mind={'way': {'id': 'measure', 'why': 'It asks how much'}}, plan={'goal': 'x', 'strategy': {'way': 'read', 'code_reason': 'It needs a telescope'}})
        self.assertEqual(self.lab.run('one')['belief'], {'text': 'The index wins', 'sure': 'fairly sure', 'moment': 'after the results'})
        thoughts = self.lab.thoughts('one')
        self.assertEqual((thoughts['way']['title'], thoughts['way']['why'], thoughts['way']['weighed'][0]['way'], thoughts['titles']['test']), ('Measure and compare', 'It asks how much', 'test', 'Test hypotheses'))
        self.assertEqual((thoughts['questions'][0]['question'], thoughts['moments'][0]['views'][0]['by']), ('How long is the list?', 'large'))
        # The plan had the last word on what can be run.
        self.assertEqual([self.lab.thoughts('three')['way'][k] for k in ('id', 'why')], ['read', 'It needs a telescope'])
        self.assertEqual((self.lab.run('two')['belief'], self.lab.thoughts('two')['way'], self.lab.thoughts('two')['moments']), (None, None, []))

    def test_every_iterations_paper_can_be_read(self):
        directory = self.make('one')
        earlier = directory / 'iterations' / '1'
        earlier.mkdir(parents=True)
        (earlier / 'paper.html').write_text('<h1>First</h1>')
        (earlier / 'paper.md').write_text('# First')
        self.assertEqual([p['iteration'] for p in self.lab.run('one')['papers']], [2, 1])
        self.assertEqual([self.lab.paper('one', n).read_text() for n in (2, 1)], ['<h1>Paper</h1>', '<h1>First</h1>'])


class DoingTests(LabFolder):
    def setUp(self):
        super().setUp()
        self.started = []
        launched = patch('agen1.ui.subprocess.Popen', side_effect=self.launch)
        launched.start()
        self.addCleanup(launched.stop)
        ready = patch('agen1.interactive.Session.check_server', return_value=True)
        self.check = ready.start()
        self.addCleanup(ready.stop)

    def launch(self, command, **options):
        self.started.append(command)
        process = unittest.mock.Mock()
        process.poll.return_value = None
        self.process = process
        return process

    def ended(self):
        """The process that was started last is over."""
        self.process.poll.return_value = 0
        self.lab.processes.clear()

    def options(self):
        """What the command line of the run started last means."""
        self.assertEqual(self.started[-1][1:4], ['-m', 'agen1', 'run'])
        return cli.run_parser().parse_args(self.started[-1][4:])

    def test_a_question_starts_a_run_with_what_was_chosen_and_that_is_kept_for_the_next(self):
        paper = self.root / 'notes.md'
        paper.write_text('x')
        name = self.lab.start({'question': '--help me: is it fast?', 'hours': 4, 'autopilot': 'suggest', 'build': 'always', 'model': 'big', 'hypotheses': 'It is\n\n It is not ', 'files': str(paper)})['name']
        options = self.options()
        self.assertEqual((options.topic, options.run_dir, options.hours, options.autopilot, options.build, options.must_build, options.model, options.hypotheses, options.material),
                         ('--help me: is it fast?', self.folder / name, 4, 'suggest', True, True, 'big', ['It is', 'It is not'], [paper]))
        self.assertEqual(json.loads((self.root / 'home' / 'settings.json').read_text()), {'hours': 4.0, 'autopilot': 'suggest', 'must_build': True, 'model': 'big'})
        self.assertEqual({k: self.lab.settings()[k] for k in ('hours', 'autopilot', 'build', 'model')}, {'hours': 4.0, 'autopilot': 'suggest', 'build': 'always', 'model': 'big'})
        # Until its first word is in the log it is on the list as working.
        self.assertEqual([(r['name'], r['topic'], r['state']) for r in self.lab.runs()['runs']], [(name, '--help me: is it fast?', 'working')])
        self.assertEqual((self.lab.run(name)['state'], self.lab.run(name)['starting']), ('working', True))

    def test_a_study_goes_the_way_you_choose_and_asks_whom_you_name(self):
        self.lab.start({'question': 'x', 'way': 'measure', 'advisors': 'big,far@https://far.example/v1#FAR_API_KEY', 'think': False})
        options = self.options()
        self.assertEqual((options.way, options.advisors, options.think), ('measure', 'big,far@https://far.example/v1#FAR_API_KEY', False))
        self.ended()
        # The way was for that question; whom to ask and whether to stop and think is kept.
        self.lab.start({'question': 'y'})
        options = self.options()
        self.assertEqual((options.way, options.advisors, options.think), ('auto', 'big,far@https://far.example/v1#FAR_API_KEY', False))
        settings = self.lab.settings()
        self.assertEqual((settings['way'], settings['think'], [way['id'] for way in settings['ways']][:2]), ('auto', False, ['read', 'measure']))
        self.assertTrue(all(way['title'] and way['brief'] for way in settings['ways']))

    def test_what_cannot_start_leaves_nothing_behind_and_says_why(self):
        for values, words in (({'question': ' '}, 'question first'), ({'question': 'x', 'hours': 0}, 'hours'), ({'question': 'x', 'hours': 'soon'}, 'float'), ({'question': 'x', 'autopilot': 'perhaps'}, 'autopilot'),
                              ({'question': 'x', 'build': 'maybe'}, 'build is'), ({'question': 'x', 'files': 'nowhere.pdf'}, 'There is no file'),
                              ({'question': 'x', 'way': 'sing'}, 'way must be auto'), ({'question': 'x', 'way': 'measure', 'build': 'never'}, 'runs code, and you chose that this study runs none'),
                              ({'question': 'x', 'way': 'read', 'build': 'always'}, 'runs no code, and you chose'), ({'question': 'x', 'way': 'derive', 'hypotheses': 'It is'}, 'Hypotheses are for "Test hypotheses"'),
                              ({'question': 'x', 'advisors': 'two words'}, 'advisors'), ({'question': 'x', 'advisors': 'a@https://far.example/v1#MINE'}, 'MINE_API_KEY')):
            with self.assertRaisesRegex(ValueError, words, msg=values):
                self.lab.start(values)
        self.check.return_value = False
        with self.assertRaisesRegex(ValueError, 'The model is not available'):
            self.lab.start({'question': 'x'})
        self.assertEqual((self.started, list(self.folder.iterdir()), (self.root / 'home' / 'settings.json').exists()), ([], [], False))

    def test_a_demo_is_a_choice_for_one_run(self):
        self.lab.start({'question': 'x', 'demo': True})
        self.assertTrue(self.options().demo)
        self.ended()
        self.lab.start({'question': 'y'})
        self.assertFalse(self.options().demo)

    def test_why_a_run_broke_off_is_on_the_page_until_it_works_again(self):
        name = self.lab.start({'question': 'x'})['name']
        self.ended()
        (self.folder / name / ui.CONSOLE).write_text('Traceback\nError: The model server is gone\n')
        self.assertEqual((self.lab.run(name)['state'], self.lab.run(name)['error']), ('stopped', 'The model server is gone'))
        self.log(self.folder / name, START)
        os.utime(self.folder / name / ui.CONSOLE, (time.time() - 60,) * 2)
        self.assertNotIn('error', self.lab.run(name))

    def test_a_run_goes_on_in_the_way_you_choose(self):
        finished, broken_off = self.make('finished'), self.make('broken-off', finished=False)
        idea = ideas.add(finished, [{'kind': 'next', 'title': 'Try shorter lists', 'why': 'w', 'how': 'h', 'sources': []}])[0]['id']
        later = ideas.add(broken_off, [{'kind': 'next', 'title': 'Try longer lists', 'why': 'w', 'how': 'h', 'sources': []}])[0]['id']
        for name, values, expected in (('broken-off', {'what': 'continue', 'hours': 2}, {'hours': 2.0, 'refine': None, 'look_ahead': False}), ('finished', {'what': 'next'}, {'look_ahead': True}),
                                       ('finished', {'what': 'look'}, {'look_ahead': True, 'hours': ui.LOOK / 3600}), ('finished', {'what': 'write'}, {'write_only': True}),
                                       ('finished', {'what': 'idea', 'idea': idea, 'hours': 8}, {'refine': idea, 'hours': 8.0}),
                                       # Its paper comes first; the idea waits for that.
                                       ('broken-off', {'what': 'idea', 'idea': later}, {'refine': None})):
            self.lab.go_on(name, values)
            options = vars(self.options())
            self.assertEqual((options['run_dir'], options['topic'], options['demo'], options['autopilot'], {k: options[k] for k in expected}), (self.folder / name, None, False, None, expected), values)
            self.ended()
        self.assertEqual([ideas.find(finished, idea)['status'], ideas.find(broken_off, later)['status']], ['chosen'] * 2)

    def test_a_demo_goes_on_as_a_demo(self):
        self.make('one', ('coordinator', 'context', 'Context window: 1', {}), ('coordinator', 'demo', 'OFFLINE DEMO', {}), START, END)
        self.lab.go_on('one', {'what': 'next'})
        self.assertTrue(self.options().demo)

    def test_a_run_that_works_is_not_started_twice(self):
        directory = self.make('one')
        with storage.run_lock(directory), self.assertRaisesRegex(ui.Busy, 'working already'):
            self.lab.go_on('one', {'what': 'next'})
        self.lab.go_on('one', {'what': 'next'})
        with self.assertRaisesRegex(ui.Busy, 'working already'):
            self.lab.go_on('one', {'what': 'next'})
        with self.assertRaisesRegex(ui.Busy, 'only just starting'):
            self.lab.stop('one')
        self.assertEqual(len(self.started), 1)
        # It took the lock and let go of it: its work is over, although the process has not gone yet.
        time.sleep(.05)
        with storage.run_lock(directory):
            self.assertEqual(self.lab.stop('one'), {'stopping': True})
        self.assertEqual(self.lab.run('one')['state'], 'finished')

    def test_you_talk_to_the_agents_and_keep_their_list(self):
        directory = self.make('one')
        self.lab.message('one', {'text': 'Use three seeds'})
        self.assertEqual([m['text'] for m in refine.load_feedback(directory)['run']], ['Use three seeds'])
        self.lab.set_mode('one', {'mode': 'off'})
        idea = self.lab.add_idea('one', {'text': 'Try shorter lists'})
        self.assertEqual((ideas.mode(directory), idea['status'], idea['by']), ('off', 'chosen', 'you'))
        self.assertEqual([self.lab.change_idea('one', idea['id'], {'do': do})['status'] for do in ('dismiss', 'choose')], ['dismissed', 'chosen'])
        ideas.note_lessons(['Install pandas first.'], run='one')
        self.assertEqual([x['text'] for x in self.lab.lessons()['lessons']], ['Install pandas first.'])
        self.lab.forget({'text': 'Install pandas first.'})
        self.assertEqual(self.lab.lessons(), {'lessons': []})

    def test_options_of_the_session_come_through_to_the_run(self):
        session = Session([])
        session.options.update(workers=7, build=False, research_time='30%')
        options = cli.run_parser().parse_args(ui.arguments(session))
        self.assertEqual((options.workers, options.build, options.research_time), (7, False, '30%'))
        self.assertEqual(ui.arguments(Session([])), [])


class CommandTests(LabFolder):
    def command(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), patch('agen1.ui.webbrowser.open') as opened, patch('agen1.ui.Server.serve_forever', side_effect=KeyboardInterrupt):
            code = cli.main(['ui', *argv])
        return code, out.getvalue(), [call.args[0] for call in opened.call_args_list]

    def test_the_command_prints_and_opens_the_address_with_the_key(self):
        self.make('one two')
        code, out, opened = self.command(str(self.folder), '--port', '0')
        key = (self.root / 'home' / 'ui-key').read_text().strip()
        self.assertEqual((code, len(opened)), (0, 1))
        self.assertRegex(opened[0], rf'^http://127\.0\.0\.1:\d+/#key={re.escape(key)}$')
        self.assertIn(opened[0], out)
        # One run's folder opens that run; the key stays the same, so a bookmark goes on working.
        code, out, opened = self.command(str(self.folder / 'one two'), '--port', '0', '--no-open')
        self.assertEqual((code, opened), (0, []))
        self.assertIn(f'/#key={key}/run/one%20two\n', out)
        self.assertEqual(self.command(str(self.folder / 'one two' / 'events.jsonl'))[0], 1)

    def test_the_interactive_session_serves_the_page_in_a_process_of_its_own(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        out = io.StringIO()
        session = Session([], stdout=out)
        repo = str(Path(__file__).resolve().parent.parent)
        with patch.dict(os.environ, {'AGEN1_UI_PORT': '0', 'BROWSER': 'true', 'PYTHONPATH': repo}):
            session.handle('/ui')
        try:
            address = re.search(r'http://127\.0\.0\.1:(\d+)/#key=(\S+)', out.getvalue())
            self.assertIsNotNone(address, out.getvalue())
            connection = http.client.HTTPConnection('127.0.0.1', int(address[1]), timeout=10)
            connection.request('GET', '/api/runs', headers={'X-Agen1': address[2]})
            self.assertEqual(json.loads(connection.getresponse().read())['folder'], str(self.folder))
            connection.close()
        finally:
            session.page.terminate()
            session.page.wait(10)
            session.page.stdout.close()


class WholeRunTests(LabFolder):
    def test_a_study_started_from_the_page_works_on_its_own_and_goes_on_with_its_idea(self):
        repo = str(Path(__file__).resolve().parent.parent)
        with patch.dict(os.environ, {'PYTHONPATH': repo}):
            name = self.lab.start({'question': 'Which search is faster?', 'hours': 1, 'demo': True})['name']
        process = self.lab.processes[name][0]
        states, version, epoch, latest = [], 0, '', time.monotonic() + 120
        while process.poll() is None:
            self.assertLess(time.monotonic(), latest, 'the run hangs')
            view = self.lab.run(name, version, epoch)
            version, epoch = view['activity']['version'], view['epoch']
            states.append('starting' if view['starting'] else view['state'])
            time.sleep(.05)
        view = self.lab.run(name)
        self.assertEqual((process.returncode, view['state'], view.get('error')), (0, 'finished', None), (self.folder / name / ui.CONSOLE).read_text())
        self.assertEqual((states[0], set(states) <= {'starting', 'working', 'finished'}), ('starting', True))
        self.assertEqual([p['iteration'] for p in view['papers']], [2, 1])
        self.assertEqual([(i['id'], i['status']) for i in view['ideas'] if i['by'] == 'scout'], [('I1', 'done')])
        self.assertIn('nothing else is worth the time', view['next']['end'])
        self.assertLessEqual({'planner', 'researcher-1', 'scientist', 'lead', 'engineer-1', 'benchmarks', 'reproduction', 'writer', 'scout-1'}, {j['agent'] for j in view['activity']['jobs']})
        self.assertEqual([j for j in view['activity']['jobs'] if j['status'] == 'running'], [])
        self.assertEqual({h['id']: h['verdict'] for h in self.lab.results(name)['hypotheses']}, {'M1': 'answered', 'H2': 'supported'})
        # "Do it now" on an idea of your own: one more iteration, with the results before it left as they are.
        idea = self.lab.add_idea(name, {'text': 'Measure lists of four strings'})
        with patch.dict(os.environ, {'PYTHONPATH': repo}):
            self.lab.go_on(name, {'what': 'idea', 'idea': idea['id'], 'hours': 1})
        self.assertEqual(self.lab.processes[name][0].wait(60), 0)
        view = self.lab.run(name)
        self.assertEqual([(i['id'], i['status'], i['by']) for i in view['ideas'] if i['id'] == idea['id']], [(idea['id'], 'done', 'you')])
        self.assertEqual(([p['iteration'] for p in view['papers']], [s.get('iteration') for s in view['activity']['sessions']]), ([3, 2, 1], [None, 2, 3]))
        results = self.lab.results(name)
        self.assertEqual({h['id']: h['verdict'] for h in results['hypotheses']}, {'M1': 'answered', 'H2': 'supported', 'H3': 'supported'})
        self.assertEqual(json.loads((self.folder / name / 'preregistration.json').read_text())['deviations'], [])


if __name__ == '__main__':
    unittest.main()
