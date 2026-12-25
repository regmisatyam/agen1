"""The interactive session (`agen1` with no command), driven without a terminal."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agen1 import cli
from agen1.interactive import QUIT, Session, duration, parse_duration


class InteractiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = self.root / 'home' / 'settings.json'
        environment = patch.dict(os.environ, {'AGEN1_SETTINGS': str(self.settings)})
        environment.start()
        self.addCleanup(environment.stop)
        cwd = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)

    def session(self, *argv):
        out = io.StringIO()
        return Session(argv, stdout=out), out

    def test_durations(self):
        self.assertEqual(parse_duration('2h'), 7200)
        self.assertEqual(parse_duration('90m'), 5400)
        self.assertEqual(parse_duration('1h30m'), 5400)
        self.assertEqual(parse_duration('1.5'), 5400, 'a bare number means hours')
        self.assertEqual(parse_duration('2d'), 172800)
        for bad in ('soon', '2x', '0m', '-1h', ''):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_duration(bad)
        self.assertEqual(duration(90), '1m 30s')
        self.assertEqual(duration(150120), '1d 17h 42m')

    def test_how_it_works_and_whom_it_asks(self):
        session, out = self.session()
        said = lambda line: (out.seek(0), out.truncate(), session.handle(line), out.getvalue())[-1]
        self.assertIn('agen1 chooses what suits the question', said('/way'))
        self.assertIn('Nothing is run', said('/way'))
        self.assertIn('explore, then test, for the studies of this session', said('/way explore'))
        self.assertIn('explore, then test', session.plan_line())
        self.assertIn('way must be one of auto, read, measure', said('/way sing'))
        self.assertEqual(session.options['way'], 'explore')
        self.assertIn('big, far@https://far.example/v1#FAR_API_KEY', said('/advisors big far@https://far.example/v1#FAR_API_KEY'))
        self.assertIn('advisors:', said('/advisors big@api.example.com/v1'))
        self.assertIn('nobody else is asked', said('/advisors none'))
        said('/think off')
        # The way belongs to the questions of this session; the other two are how you like to work.
        self.assertEqual(json.loads(self.settings.read_text()), {'advisors': 'none', 'think': False})
        config = cli.run_config({**session.options, 'topic': 'x', 'run_dir': self.root / 'run'})
        self.assertEqual((config.way, config.advisors, config.think), ('explore', 'none', False))
        later, _ = self.session()
        self.assertEqual((later.options['way'], later.options['advisors'], later.options['think']), ('auto', 'none', False))

    def test_settings_are_saved_but_command_line_options_and_demo_are_not(self):
        session, out = self.session('--workers', '5')
        for line in ('/time 2h', '/research 25%', '/reasoning off', '/build off', '/model llm1',
                     '/url http://llm.invalid/v1', '/set request_timeout 180', '/demo on', '/access restricted'):
            with patch.object(Session, 'check_server', return_value=True):
                session.handle(line)
        saved = json.loads(self.settings.read_text())
        self.assertEqual(saved, {'hours': 2, 'research_time': '25%', 'no_reasoning': True, 'build': False, 'must_build': False, 'model': 'llm1',
                                 'base_url': 'http://llm.invalid/v1', 'request_timeout': 180.0, 'access': 'restricted'})
        self.assertIn('restricted access', session.plan_line())
        self.assertNotIn('allow_shell', session.actions, 'older spellings are not settings')
        self.assertEqual(session.options['workers'], 5)
        later, _ = self.session()
        self.assertEqual((later.options['hours'], later.options['model'], later.options['no_reasoning']), (2, 'llm1', True))
        self.assertEqual((later.options['workers'], later.options['demo']), (3, False))
        later.handle('/reset')
        self.assertFalse(self.settings.exists())
        self.assertIsNone(later.options['hours'])

    def test_bad_input_is_explained_not_fatal(self):
        session, out = self.session()
        for line in ('/time soon', '/set bogus 1', '/set workers many', '/memory sometimes', '/reasoning maybe', '/nope', '/research 120%'):
            self.assertIsNone(session.handle(line))
        text = out.getvalue()
        for message in ('not a duration', "No run option 'bogus'", 'invalid literal', 'must be one of', 'Use /reasoning on',
                        'Unknown command /nope', 'at most 100%'):
            self.assertIn(message, text)
        self.assertIs(session.handle('/quit'), QUIT)
        self.assertIs(session.handle('/exit'), QUIT)

    def test_mentions_attach_files_and_folders(self):
        (self.root / 'notes.md').write_text('# Notes\nCooling uses chillers.')
        folder = self.root / 'papers'
        (folder / 'deep').mkdir(parents=True)
        (folder / 'a.txt').write_text('alpha')
        (folder / 'deep' / 'b.csv').write_text('x,y\n1,2')
        (folder / 'image.png').write_bytes(b'\x89PNG')
        (folder / '.hidden.txt').write_text('skip')
        session, out = self.session()
        question = session.mentions('How do chillers compare? @notes.md see @papers/ and @missing.md, email me@x.org')
        self.assertEqual(question, 'How do chillers compare? see and @missing.md, email me@x.org')
        self.assertEqual([p.name for p in session.materials], ['notes.md', 'a.txt', 'b.csv'])
        session.handle('/add notes.md')
        self.assertEqual(len(session.materials), 3, 'attaching twice keeps one copy')
        (self.root / 'data.xyz').write_text('?')
        session.handle('/proposal data.xyz')
        self.assertIn('Cannot attach data.xyz', out.getvalue())
        session.handle('/files clear')
        self.assertEqual(session.materials, [])

    def test_a_question_starts_a_run_and_resume_continues_it(self):
        (self.root / 'notes.md').write_text('Binary search halves the interval each step.')
        session, out = self.session('--demo', '--seconds', '90')
        session.handle('/hypothesis Binary search beats a linear scan')
        with redirect_stdout(io.StringIO()):
            session.handle('Can binary search speed up membership queries? @notes.md')
        runs = list((self.root / 'runs').iterdir())
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertTrue((run / 'paper.md').exists())
        self.assertEqual(json.loads((run / 'hypotheses.json').read_text())['hypotheses'][0]['statement'], 'Binary search beats a linear scan')
        self.assertTrue(any(s.get('material_role') == 'reference' for s in json.loads((run / 'sources.json').read_text()).values()))
        self.assertIn('Run ended (exit 0)', out.getvalue())
        self.assertEqual((session.materials, session.hypotheses), ([], []), 'attachments belong to the run that used them')
        before = len(out.getvalue())
        session.handle('/runs')
        listing = out.getvalue()[before:].splitlines()
        self.assertEqual(sum(run.name in line for line in listing), 1, 'each run is listed once')
        session.handle('/status 1')
        self.assertIn('Phase: complete', out.getvalue())
        with redirect_stdout(io.StringIO()):
            session.handle('/resume')
        self.assertIn('Resuming', out.getvalue())
        self.assertEqual(json.loads((run / 'state.json').read_text())['sessions'], 2)

    def test_runs_need_a_reachable_model(self):
        session, out = self.session('--base-url', 'http://127.0.0.1:9/v1')
        session.handle('A question')
        self.assertIn('Cannot start', out.getvalue())
        self.assertFalse((self.root / 'runs').exists())

    def test_no_command_opens_the_session(self):
        with patch('agen1.interactive.interactive', return_value=0) as opened:
            self.assertEqual(cli.main([]), 0)
            self.assertEqual(cli.main(['What limits solar efficiency?', '--hours', '2']), 0)
        self.assertEqual([c.args[0] for c in opened.call_args_list], [[], ['What limits solar efficiency?', '--hours', '2']])


if __name__ == '__main__':
    unittest.main()
