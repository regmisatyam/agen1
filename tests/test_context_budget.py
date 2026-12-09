"""Agents use the context window they have, and write code in parts they can build on."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock

from agen1.builder import BuildPhase, BuildTools, file_view, normalize_hypotheses, outline, salvage_write
from agen1.config import Config
from agen1.engine import Engine
from agen1.network import LLM, PART_LINES, code_part_lines
from agen1.storage import SOURCE_TEXT, Journal, Store
from agen1.tools import Tools


TOPIC = 'Does a sorted index beat a linear scan?'
FINISH = '{"tool":"finish","args":{"reason":"done"}}'


def reply(content, finish='stop'):
    return {'choices': [{'message': {'content': content}, 'finish_reason': finish}], 'usage': {'total_tokens': 100}}


class Transport:
    def __init__(self, model):
        self.model = model

    async def json(self, url, **kw):
        if url.endswith('/chat/completions'):
            answer = self.model(kw['body'])
            return reply(*answer) if isinstance(answer, tuple) else reply(answer)
        return {'data': []}

    async def request(self, url, **kw):
        raise RuntimeError('offline')


class Fixture(unittest.IsolatedAsyncioTestCase):
    def make(self, **settings):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        run_dir = Path(temp.name) / 'run'
        self.config = Config(TOPIC, run_dir, hours=1, workers=1, build=True, research_time='0%', supervisor_interval=.02,
                             request_timeout=5, demo=True, **settings)
        self.journal = Journal(run_dir, quiet=True)
        self.store = Store(run_dir, TOPIC, self.journal)
        self.model = lambda body: FINISH
        http = Transport(lambda body: self.model(body))
        self.engine = Engine(self.config, LLM(self.config, self.journal, http), Tools(self.config, self.store, self.journal, http),
                             self.store, self.journal)
        self.engine.pause = AsyncMock()
        self.engine.phase_deadline = self.engine.build_deadline
        self.tools = BuildTools(self.engine)
        self.tools.hypotheses = normalize_hypotheses([{'statement': 'The index is faster.', 'metric': 'speedup'}], [], set(), 3)
        self.project = self.tools.project
        return self.engine

    def events(self, kind):
        lines = (self.config.run_dir / 'events.jsonl').read_text().splitlines()
        return [event for event in map(json.loads, lines) if event['kind'] == kind]


class WindowTests(Fixture):
    def test_a_200k_window_is_filled_to_80_percent_before_compaction(self):
        engine = self.make(context_limit=200_000, max_output_tokens=8192)
        llm = engine.llm
        self.assertEqual(engine.context_chars, int(200_000 * .8 * llm.chars_per_token))
        # The prompt, at its compaction point, plus the reply still fits the window.
        self.assertLessEqual(engine.context_chars / llm.chars_per_token + llm.output_budget(False), 200_000 * .95)
        self.assertEqual(engine.context_chars, llm.working_chars(.8))

    def test_the_budget_follows_the_window_and_a_user_setting_wins(self):
        small = self.make(context_limit=32_000, max_output_tokens=2048).context_chars
        large = self.make(context_limit=200_000, max_output_tokens=2048).context_chars
        self.assertGreater(large, 5 * small)
        self.assertEqual(self.make(context_limit=200_000, context_chars=40_000).context_chars, 40_000)

    def test_a_simplified_restart_halves_it(self):
        engine = self.make(context_limit=200_000)
        full = engine.context_chars
        engine.context_scale /= 2
        self.assertEqual(engine.context_chars, full // 2)

    def test_researchers_see_more_of_the_shared_evidence_on_a_large_window(self):
        engine = self.make(context_limit=200_000)
        sid, _ = self.store.source('Paper', 'https://paper.invalid', 'text ' * 100, 'brave', evidence_type='abstract')
        for i in range(120):
            self.store.note(f'Finding {i:03d} about sorted indexes and scan speed.', [sid], 'agent')
        small = self.store.evidence(8000, excerpt=300)
        large = engine.evidence_view(engine.context_chars // 5)
        self.assertEqual(len(small['notes']), 20)
        self.assertGreater(len(large['notes']), 80)
        self.assertEqual(large['notes'][-1]['text'][:11], 'Finding 119')

    async def test_read_source_pages_are_sized_to_the_window(self):
        engine = self.make(context_limit=200_000)
        text = 'x' * 90_000
        sid, _ = self.store.source('Long paper', 'https://long.invalid', text, 'brave', evidence_type='pdf_excerpt')
        self.assertEqual(len(self.store.state['sources'][sid]['text']), 90_000)
        page = await engine.tools.read_source(sid)
        self.assertTrue(page['eof'])
        with self.assertRaises(ValueError):
            await engine.tools.read_source(sid, limit=engine.page_chars() + 16001)
        small = self.make(context_limit=16_000, max_output_tokens=1024)
        sid, _ = self.store.source('Long paper', 'https://long.invalid', text, 'brave', evidence_type='pdf_excerpt')
        self.assertLess(len((await small.tools.read_source(sid))['text']), 16_000)

    def test_whole_papers_are_kept(self):
        self.make()
        sid, _ = self.store.source('Paper', 'https://p.invalid', 'y' * (SOURCE_TEXT + 500), 'brave', evidence_type='pdf_excerpt')
        self.assertEqual(len(self.store.state['sources'][sid]['text']), SOURCE_TEXT)


class CodePartTests(unittest.TestCase):
    def test_parts_follow_the_output_limit_and_stay_bounded(self):
        self.assertEqual(code_part_lines(2048), 70)
        self.assertLess(code_part_lines(1024), code_part_lines(2048))
        for tokens in (8192, 32_768, 65_536):
            self.assertEqual(code_part_lines(tokens), PART_LINES)

    def test_outline_and_view_show_the_file_as_it_is(self):
        code = 'import json\n\nclass Index:\n    def find(self, key):\n        return key\n\nasync def main(argv) -> int:\n    return 0\n'
        self.assertEqual(outline(code), ['3: class Index:', '4: def find(self, key):', '7: async def main(argv) -> int:'])
        view = file_view(Path('a.py'), code)
        self.assertEqual(view['syntax'], 'ok')
        self.assertEqual(view['lines'], 8)
        self.assertIn('    8|     return 0', view['ends_with'])
        self.assertEqual(file_view(Path('a.py'), 'def broken(:\n')['syntax'], "line 1: invalid syntax")
        self.assertIn('invalid JSON', file_view(Path('b.json'), '{"a": ')['syntax'])
        self.assertNotIn('syntax', file_view(Path('notes.txt'), 'hello'))


class SalvageTests(unittest.TestCase):
    def cut(self, content, keep):
        reply = json.dumps({'tool': 'write_file', 'args': {'path': 'src/model.py', 'content': content}})
        return reply[:keep]

    def test_the_complete_lines_of_a_cut_off_write_are_kept(self):
        content = ''.join(f'line_{i} = "{i}"\n' for i in range(40))
        reply = self.cut(content, len(json.dumps({'tool': 'write_file', 'args': {'path': 'src/model.py', 'content': content}})) // 2)
        action = salvage_write(reply)
        self.assertEqual(action['tool'], 'write_file')
        self.assertEqual(action['args']['path'], 'src/model.py')
        self.assertTrue(content.startswith(action['args']['content']))
        self.assertTrue(action['args']['content'].endswith('\n'))
        self.assertGreater(action['args']['content'].count('\n'), 10)

    def test_a_cut_inside_an_escape_sequence_is_dropped(self):
        content = 'a = 1\nb = "quoted"\nc = "\\u00e9t\\u00e9"\n'
        full = json.dumps({'tool': 'append_file', 'args': {'path': 'x.py', 'content': content}})
        for keep in range(len(full) - 30, len(full)):
            action = salvage_write(full[:keep])
            if action:
                self.assertTrue(content.startswith(action['args']['content']))

    def test_nothing_is_salvaged_without_a_complete_line_or_a_write(self):
        self.assertIsNone(salvage_write('{"tool":"write_file","args":{"path":"a.py","content":"import js'))
        self.assertIsNone(salvage_write('{"tool":"shell","args":{"command":"cat <<EOF > a.py\\nimport json\\n'))


class EngineerTests(Fixture):
    async def test_a_write_cut_off_at_the_output_limit_is_saved_and_continued(self):
        self.make(max_output_tokens=100)
        first = ''.join(f'def f{i}():\n    return {i}\n\n' for i in range(30))
        cut = json.dumps({'tool': 'write_file', 'args': {'path': 'model.py', 'content': first + 'def f30():\n    ret'}})[:-12]
        prompts = []

        def model(body):
            last = body['messages'][-1]['content']
            prompts.append(last)
            if 'Continue it with append_file' in last:
                return json.dumps({'tool': 'append_file', 'args': {'path': 'model.py', 'content': 'def f30():\n    return 30\n'}})
            if any(m['role'] == 'assistant' for m in body['messages']):
                return FINISH
            return cut, 'length'
        self.model = model
        report = await BuildPhase(self.engine, self.tools).run_task({'id': 1, 'title': 'Model', 'instructions': 'Write model.py.', 'hypothesis': ''})
        self.assertEqual(report['outcome'], 'done')
        text = (self.project / 'model.py').read_text()
        self.assertEqual(text, first + 'def f30():\n    return 30\n')
        compile(text, 'model.py', 'exec')
        recovery = [e['summary'] for e in self.events('recovery') if 'cut off at the output limit while writing' in e['summary']]
        self.assertEqual(len(recovery), 1)
        self.assertFalse([e for e in self.events('error') if e['agent'] == 'engineer-1'])
        continued = next(p for p in prompts if 'Continue it with append_file' in p)
        # The engineer sees where the file really ends before writing the next part.
        self.assertIn('"ends_with"', continued)
        self.assertIn('return 29', continued)

    async def test_the_status_shows_the_current_code_and_the_part_size(self):
        self.make(context_limit=200_000, max_output_tokens=32_768)
        (self.project / 'model.py').write_text('def predict(x):\n    return x\n')
        (self.project / 'results').mkdir()
        (self.project / 'results' / 'gen.py').write_text('print(1)\n')
        build = BuildPhase(self.engine, self.tools)
        build.state = None
        from agen1.builder import Engineer
        status = build.task_status(Engineer('engineer-1', 'task'))
        self.assertIn('=== model.py (2 lines) ===\ndef predict(x):\n    return x\n', status)
        self.assertNotIn('gen.py (', status)
        self.assertIn(f'parts of at most {PART_LINES} lines', build.system_prompt())
        # A small budget shows outlines instead of whole files.
        (self.project / 'big.py').write_text(''.join(f'def g{i}(a, b):\n    return a + b + {i}\n' for i in range(400)))
        view = build.code_view(3000)
        self.assertIn('big.py (800 lines; outline only', view)
        self.assertIn('1: def g0(a, b):', view)

    async def test_an_edit_shows_the_lines_around_it(self):
        self.make()
        await self.tools.execute('engineer-1', 'write_file', {'path': 'm.py', 'content': ''.join(f'x{i} = {i}\n' for i in range(50))})
        result = await self.tools.execute('engineer-1', 'edit_file', {'path': 'm.py', 'old': 'x25 = 25\n', 'new': 'x25 = 2500\n'})
        self.assertIn('   26| x25 = 2500', result['around_edit'])
        self.assertNotIn('ends_with', result)
        self.assertEqual(result['syntax'], 'ok')


if __name__ == '__main__':
    unittest.main()
