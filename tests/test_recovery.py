"""Regression tests for the failures seen in runs/toon-json, using deterministic models."""
import asyncio
import base64
import hashlib
import http.client
import io
import json
import os
import re
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

from agen1 import http_worker
from agen1.config import Config
from agen1.engine import Engine, excerpt_note, key_terms
from agen1.network import (HTTP, HTTPError, LLM, THINKING_OFF, Reply, extract_json, parse_actions, strip_reasoning,
                           tool_call_text, tool_definitions)
from agen1.cli import parser
from agen1.storage import Journal, Store, brief_result, shorten_notes
from agen1.tools import Tools


TOPIC = 'How can TOON improve token efficiency compared to JSON in LLM applications?'
PAGE = 'TOON improves token efficiency compared to JSON in LLM prompts according to the benchmark. Unrelated footer text appears here for the reader.'


def reply(content, finish_reason='stop', **message):
    return {'choices': [{'message': {'content': content, **message}, 'finish_reason': finish_reason}],
            'usage': {'total_tokens': 100}}


class ParsingTests(unittest.TestCase):
    def test_exact_replies_that_failed_in_the_toon_run(self):
        flat = parse_actions('\n\n{"tool":"search_web","query":"TOON specification"}')
        self.assertEqual(flat, [{'tool': 'search_web', 'args': {'query': 'TOON specification'}}])
        fenced_flat = parse_actions('\n\n```json\n{"tool":"search_web","query":"TOON"}\n```')
        self.assertEqual(fenced_flat[0]['args'], {'query': 'TOON'})
        batch = parse_actions('\n\n```json\n[\n  {"tool": "fetch_page", "args": {"url": "https://a.invalid"}},\n  {"tool": "search_web", "args": {"query": "q"}}\n]\n```')
        self.assertEqual([a['tool'] for a in batch], ['fetch_page', 'search_web'])

    def test_other_common_shapes(self):
        self.assertEqual(parse_actions('<think>maybe {"tool":"x"}</think>{"tool":"finish","args":{}}')[0]['tool'], 'finish')
        self.assertEqual(parse_actions('I will search now: {"tool":"search_web","args":{"query":"q"}} done')[0]['args'], {'query': 'q'})
        self.assertEqual(parse_actions('<tool_call>{"name":"search_web","arguments":{"query":"q"}}</tool_call>')[0]['tool'], 'search_web')
        self.assertEqual(parse_actions('{"tool":"search_web","args":"{\\"query\\":\\"q\\"}"}')[0]['args'], {'query': 'q'})
        self.assertEqual(parse_actions('See [1] and {"note":1}. {"tool":"finish"}')[0]['tool'], 'finish')

    def test_json_mistakes_local_models_make_are_repaired(self):
        tools = {'write_file': None, 'shell': None, 'list_files': None, 'search_papers': None}
        code = parse_actions(r'{"tool":"write_file","args":{"path":"a.py","content":"P = re.compile(r\"\d+\s\(\")\n"}}', tools)
        self.assertEqual(code[0]['args']['content'], 'P = re.compile(r"\\d+\\s\\(")\n')
        self.assertEqual(parse_actions('{"tool":"shell","args":{"command":"ls",},}', tools)[0]['args'], {'command': 'ls'})
        python = parse_actions("Let me check the workspace. {'tool': 'list_files', 'args': {'path': '.', 'deep': True}}", tools)
        self.assertEqual(python, [{'tool': 'list_files', 'args': {'path': '.', 'deep': True}}])
        self.assertEqual(parse_actions('I will search [papers]: {"tool":"search_papers","args":{"query":"x"}}', tools)[0]['tool'], 'search_papers')

    def test_json_one_bracket_short_is_completed_unless_cut_off(self):
        review = '{"issues":[{"severity":"major","problem":"Dunn variance lacks N"}]'
        self.assertEqual(extract_json(review), {'issues': [{'severity': 'major', 'problem': 'Dunn variance lacks N'}]})
        self.assertEqual(extract_json('```json\n' + review + '\n```')['issues'][0]['severity'], 'major')
        self.assertEqual(extract_json('{"a": "a \\"quoted\\" [ and {", "b": [1'), {'a': 'a "quoted" [ and {', 'b': [1]})
        self.assertEqual(parse_actions('{"tool":"shell","args":{"command":"ls"}', {'shell': None}), [{'tool': 'shell', 'args': {'command': 'ls'}}])
        for text in (Reply(review, 'length'), '{"issues":[{"problem":"unfinished', '{"a":{"b":{"c":[1', '{"a": 1]'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                extract_json(text)
        with self.assertRaises(ValueError):
            parse_actions(Reply('{"tool":"shell","args":{"command":"ls"}', 'length'), {'shell': None})

    def test_tool_definitions_follow_the_argument_tables_and_the_prompt(self):
        from agen1.tools import BROWSER_TOOLS, TOOL_ARGS, TOOL_HELP
        definitions = {d['function']['name']: d['function'] for d in tool_definitions(TOOL_ARGS, [{'role': 'system', 'content': TOOL_HELP}])}
        self.assertEqual(set(definitions), set(TOOL_ARGS) - {'recall', *BROWSER_TOOLS}, 'recall and the browser are in the prompt only when they are on')
        note = definitions['note']
        self.assertTrue(note['description'].startswith('note(text: str, citations: list[str], quote: str = ""): save an evidence-backed finding'))
        self.assertEqual(note['parameters'], {'type': 'object', 'required': ['text', 'citations'], 'properties': {
            'text': {'type': 'string'}, 'citations': {'type': 'array', 'items': {'type': 'string'}}, 'quote': {'type': 'string'}}})
        self.assertEqual(definitions['read_source']['parameters']['properties']['offset'], {'type': 'integer'})
        unlisted = tool_definitions(TOOL_ARGS, [{'role': 'system', 'content': 'Reply with JSON.'}])
        self.assertEqual(len(unlisted), len(TOOL_ARGS), 'with no tool list in the prompt, every tool is defined')
        self.assertEqual(unlisted[0]['function']['description'], 'search papers')
        self.assertEqual(tool_definitions({'shell'})[0]['function']['parameters'], {'type': 'object', 'properties': {}, 'required': []})

    def test_native_tool_calls_become_actions(self):
        call = lambda name, arguments: {'id': 'c1', 'type': 'function', 'function': {'name': name, 'arguments': arguments}}
        self.assertEqual(json.loads(tool_call_text([call('shell', '{"command":"ls -la"}')])), {'tool': 'shell', 'args': {'command': 'ls -la'}})
        both = json.loads(tool_call_text([call('read_file', {'path': 'a'}), call('list_files', '')]))
        self.assertEqual(both, [{'tool': 'read_file', 'args': {'path': 'a'}}, {'tool': 'list_files', 'args': {}}])
        self.assertEqual(tool_call_text(None), '')
        self.assertEqual(tool_call_text([{'function': {'arguments': '{}'}}]), '', 'a call with no name is no action')
        with self.assertRaises(ValueError):
            parse_actions(tool_call_text([call('shell', '{"command": "ls')]), {'shell': None})

    def test_last_tool_call_in_reasoning(self):
        from agen1.network import reasoning_actions
        tools = {'search_web': None, 'note': None}
        text = '<think>Maybe {"tool":"search_web","args":{"query":"a"}}. No, save it: {"tool":"note","args":{"text":"t","citations":["S1"]}}</think>'
        self.assertEqual(reasoning_actions(text, tools), [{'tool': 'note', 'args': {'text': 't', 'citations': ['S1']}}])
        self.assertEqual(reasoning_actions('{"tool":"unknown","args":{}}', tools), [])
        self.assertEqual(reasoning_actions('', tools), [])

    def test_invalid_replies_are_rejected_with_the_format(self):
        for text in ('no json here', '{"tool":1}', '[1,2]', '{"tool":"x","args":[1]}', '{"tool":"x","args":"not json"}', '{"tool":"search_web","args":{"query":'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'search_web'):
                parse_actions(text)

    def test_reasoning_removed_even_when_cut_off(self):
        self.assertEqual(strip_reasoning('<think>long</think>\n\nanswer'), 'answer')
        self.assertEqual(strip_reasoning('<think>never closed'), '')
        self.assertEqual(strip_reasoning(None), '')
        self.assertEqual(extract_json('```json\n{"assignments":["a"]}\n```'), {'assignments': ['a']})


class Fixture(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.config = Config(TOPIC, self.directory, hours=1 / 60, workers=1, supervisor_interval=.02,
                             request_timeout=1, demo=True, max_output_tokens=100)
        self.journal = Journal(self.directory, quiet=True)
        self.store = Store(self.directory, TOPIC, self.journal)

    def build(self, http):
        tools = Tools(self.config, self.store, self.journal, http)
        engine = Engine(self.config, LLM(self.config, self.journal, http), tools, self.store, self.journal)
        engine.pause = AsyncMock()
        return engine

    def events(self, kind):
        return [e for e in map(json.loads, self.journal.path.read_text().splitlines()) if e['kind'] == kind]


class Transport:
    """Answers search and page requests; `model` decides each chat reply."""
    def __init__(self, model):
        self.model = model
        self.urls = []

    async def json(self, url, **kw):
        self.urls.append(url)
        if url.endswith('/chat/completions'):
            return self.model(kw['body'])
        if 'semanticscholar' in url:
            return {'data': [{'paperId': 'p1', 'title': 'TOON paper', 'url': 'https://paper.invalid', 'abstract': PAGE, 'authors': []}]}
        return {'web': {'results': [{'title': 'TOON <strong>page</strong>', 'url': 'https://page.invalid', 'description': 'A snippet about TOON &amp; JSON'}]}}

    async def request(self, url, **kw):
        return ('<html><body><p>' + PAGE + '</p></body></html>').encode()


class EmptyReplyTests(Fixture):
    async def test_reasoning_overflow_retries_without_reasoning_and_stays_off(self):
        replies = [reply(None, 'length', reasoning_content='thinking' * 50), reply('answer'), reply('later')]
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            return replies.pop(0)
        http = Transport(None)
        http.json = serve
        llm = LLM(self.config, self.journal, http)
        self.assertEqual(await llm.chat('a', [{'role': 'user', 'content': 'q'}]), 'answer')
        self.assertNotIn('chat_template_kwargs', bodies[0])
        self.assertEqual(bodies[1]['chat_template_kwargs'], THINKING_OFF)
        # Reasoning filled the budget; an answer without reasoning needs no more room than usual.
        self.assertEqual(bodies[1]['max_tokens'], 100)
        self.assertEqual(llm.tokens, 200, 'tokens spent on the rejected reply must count')
        self.assertIn('reasoning_chars=400', self.events('llm_retry')[0]['summary'])
        await llm.chat('a', [{'role': 'user', 'content': 'q'}])
        self.assertEqual(bodies[2]['chat_template_kwargs'], THINKING_OFF)
        self.assertEqual(bodies[2]['max_tokens'], 100)

    async def test_model_that_reasons_with_thinking_off_gets_the_soft_switch(self):
        """The inkling-200k runs: thinking switched off, yet replies spent the whole budget on
        reasoning (finish_reason=length, no content), and each retry doubled the budget."""
        self.config.no_reasoning = True
        replies = [reply(None, 'length', reasoning_content='thinking ' * 40), reply('answer'), reply('later')]
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            return replies.pop(0)
        http = Transport(None)
        http.json = serve
        llm = LLM(self.config, self.journal, http)
        self.assertEqual(await llm.chat('a', [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'q'}]), 'answer')
        self.assertEqual([b['max_tokens'] for b in bodies], [100, 100], 'more room only feeds more reasoning')
        self.assertFalse(bodies[0]['messages'][-1]['content'].endswith('/no_think'))
        self.assertTrue(bodies[1]['messages'][-1]['content'].endswith('/no_think'))
        self.assertTrue(llm.soft_switch)
        await llm.chat('a', [{'role': 'user', 'content': 'q'}])
        self.assertTrue(bodies[2]['messages'][-1]['content'].endswith('/no_think'), 'the switch stays on')

    async def test_tool_call_drafted_in_exhausted_reasoning_is_run(self):
        reasoning = ('I could search the web {"tool":"search_web","args":{"query":"x"}} but papers are better, so: '
                     '{"tool":"search_papers","args":{"query":"YaRN RoPE"}} and then I will read ' + 'more ' * 50)
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            return reply(None, 'length', reasoning_content=reasoning)
        http = Transport(None)
        http.json = serve
        llm = LLM(self.config, self.journal, http)
        answer = await llm.chat('a', [{'role': 'user', 'content': 'q'}], structured=True, tools={'search_papers': None, 'search_web': None})
        self.assertEqual(json.loads(answer), {'tool': 'search_papers', 'args': {'query': 'YaRN RoPE'}})
        self.assertEqual(len(bodies), 1, 'no second reasoning pass is paid for')
        self.assertTrue(llm.disable_thinking)
        # Without tools nothing is guessed from reasoning.
        with self.assertRaisesRegex(ValueError, 'finish_reason=length'):
            await LLM(self.config, self.journal, http).chat('a', [{'role': 'user', 'content': 'q'}])

    async def test_answer_filed_as_reasoning_is_used_when_thinking_is_off(self):
        """The Mac mini run: with thinking off, every researcher reply came back with ~57
        characters of "reasoning", no content, and finish_reason=stop. Retrying with more
        output tokens returned the same reply until the error limit."""
        action = '{"tool":"search_papers","args":{"query":"YaRN RoPE"}}'
        replies = [reply('', reasoning_content='Let me think.'),  # thinking on: real reasoning, retried with it off
                   reply('', reasoning_content=action), reply(None, reasoning=action), reply('<think>' + action)]
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            return replies.pop(0)
        http = Transport(None)
        http.json = serve
        llm = LLM(self.config, self.journal, http)
        for _ in range(3):
            self.assertEqual(await llm.chat('a', [{'role': 'user', 'content': 'q'}], structured=True), action)
        self.assertEqual([b['max_tokens'] for b in bodies], [100, 100, 100, 100], 'a reply that ended normally needs no more room')
        self.assertNotIn('chat_template_kwargs', bodies[0])
        retry = self.events('llm_retry')
        self.assertEqual(len(retry), 1)
        self.assertIn('retrying without reasoning', retry[0]['summary'])
        self.assertNotIn('more output tokens', retry[0]['summary'])
        self.assertEqual(retry[0]['data']['reasoning'], 'Let me think.')
        self.assertEqual(len(self.events('recovery')), 1, 'explained once, not on every reply')

    async def test_server_rejecting_template_kwargs_still_gets_answers(self):
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            if len(bodies) == 1:
                return reply('', 'length')
            if 'chat_template_kwargs' in kw['body']:
                raise HTTPError('HTTP 400 from model', False)
            return reply('answer')
        http = Transport(None)
        http.json = serve
        llm = LLM(self.config, self.journal, http)
        self.assertEqual(await llm.chat('a', [{'role': 'user', 'content': 'q'}]), 'answer')
        self.assertFalse(llm.template_kwargs_supported)

    async def test_timeout_retries_without_reasoning(self):
        for message in ('Request to model exceeded 60s', 'Connection failed to model: TimeoutError'):
            with self.subTest(message=message):
                bodies = []
                async def serve(url, **kw):
                    bodies.append(kw['body'])
                    if len(bodies) == 1:
                        raise HTTPError(message, True)
                    return reply('answer')
                http = Transport(None)
                http.json = serve
                llm = LLM(self.config, self.journal, http)
                with patch('agen1.network.asyncio.sleep', new=AsyncMock()):
                    self.assertEqual(await llm.chat('a', [{'role': 'user', 'content': 'q'}]), 'answer')
                self.assertNotIn('chat_template_kwargs', bodies[0])
                self.assertEqual(bodies[1]['chat_template_kwargs'], THINKING_OFF)

    async def test_other_failures_leave_reasoning_on(self):
        calls = []
        async def serve(url, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise HTTPError('HTTP 429 from model', True)
            return reply('answer')
        http = Transport(None)
        http.json = serve
        llm = LLM(self.config, self.journal, http)
        with patch('agen1.network.asyncio.sleep', new=AsyncMock()):
            await llm.chat('a', [{'role': 'user', 'content': 'q'}])
        self.assertFalse(llm.disable_thinking)

    async def test_no_reasoning_option_applies_from_the_first_request(self):
        self.config.no_reasoning = True
        bodies = []
        def model(body):
            bodies.append(body)
            return reply('answer')
        await LLM(self.config, self.journal, Transport(model)).chat('a', [{'role': 'user', 'content': 'q'}])
        self.assertEqual(bodies[0]['chat_template_kwargs'], THINKING_OFF)

    async def test_tools_are_listed_and_a_native_tool_call_is_the_answer(self):
        """The inkling grokking run, iteration 2: with no tools listed, the server dropped the model's
        tool call and returned only its reasoning ("Let me check the workspace state first.")."""
        self.config.no_reasoning = True
        bodies = []
        def model(body):
            bodies.append(body)
            return reply('Let me look first.', 'tool_calls', reasoning_content='Check files.', tool_calls=[
                {'id': 'c1', 'type': 'function', 'function': {'name': 'shell', 'arguments': '{"command":"ls -la"}'}}])
        llm = LLM(self.config, self.journal, Transport(model))
        llm.json_mode = True
        answer = await llm.chat('a', [{'role': 'system', 'content': '- shell(command: str): run a command.'}, {'role': 'user', 'content': 'q'}],
                                structured=True, tools={'shell': (('command',), ())})
        self.assertEqual(parse_actions(answer), [{'tool': 'shell', 'args': {'command': 'ls -la'}}])
        self.assertEqual(answer.finish_reason, 'stop')
        self.assertEqual(bodies[0]['tools'], [{'type': 'function', 'function': {'name': 'shell', 'description': 'shell(command: str): run a command.',
                                               'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}}])
        self.assertNotIn('response_format', bodies[0], 'JSON output mode would rule out a tool call')
        await llm.chat('a', [{'role': 'user', 'content': 'plan'}])
        self.assertNotIn('tools', bodies[1], 'requests without tools list none')
        self.config.native_tools = False
        await LLM(self.config, self.journal, Transport(model)).chat('a', [{'role': 'user', 'content': 'q'}], tools={'shell': None})
        self.assertNotIn('tools', bodies[2], '--no-native-tools')

    async def test_a_server_that_rejects_tools_gets_json_text_requests(self):
        bodies = []
        def model(body):
            bodies.append(body)
            if 'tools' in body:
                raise HTTPError('HTTP 400: "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set', False)
            return reply('{"tool":"shell","args":{"command":"ls"}}')
        llm = LLM(self.config, self.journal, Transport(model))
        self.assertEqual(parse_actions(await llm.chat('a', [{'role': 'user', 'content': 'q'}], tools={'shell': None}))[0]['tool'], 'shell')
        await llm.chat('a', [{'role': 'user', 'content': 'q'}], tools={'shell': None})
        self.assertEqual(['tools' in b for b in bodies], [True, False, False])
        self.assertIn('rejected the tools field', ' '.join(e['summary'] for e in self.events('recovery')))

    async def test_reasoning_is_not_the_answer_when_the_server_dropped_output(self):
        self.config.no_reasoning = True
        usage = lambda output, reasoning: {'total_tokens': 100, 'completion_tokens': output, 'completion_tokens_details': {'reasoning_tokens': reasoning}}
        dropped = {**reply('', reasoning_content='Let me check the workspace state first.'), 'usage': usage(113, 65)}
        llm = LLM(self.config, self.journal, Transport(lambda body: dropped))
        with patch('agen1.network.asyncio.sleep', new=AsyncMock()), self.assertRaisesRegex(ValueError, 'empty/non-text'):
            await llm.chat('a', [{'role': 'user', 'content': 'q'}])
        self.assertIn('48 output tokens beyond the reasoning', ' '.join(e['summary'] for e in self.events('recovery')))
        misfiled = {**reply('', reasoning_content='{"tool":"finish","args":{}}'), 'usage': usage(20, 14)}
        answer = await LLM(self.config, self.journal, Transport(lambda body: misfiled)).chat('a', [{'role': 'user', 'content': 'q'}])
        self.assertEqual(answer, '{"tool":"finish","args":{}}', 'an answer the server filed as reasoning is still used')

    async def test_thinking_off_also_asks_for_low_reasoning_effort(self):
        self.assertEqual(THINKING_OFF, {'enable_thinking': False, 'reasoning_effort': 'low'})

    async def test_requests_use_the_configured_temperature(self):
        self.assertEqual(Config(TOPIC, self.directory).temperature, .6)
        self.assertEqual(parser().parse_args(['run', 'topic']).temperature, .6)
        self.assertEqual(parser().parse_args(['run', 'topic', '--temperature', '1']).temperature, 1)
        self.assertTrue(parser().parse_args(['run', 'topic']).native_tools)
        self.assertFalse(parser().parse_args(['run', 'topic', '--no-native-tools']).native_tools)
        self.config.temperature = .9
        bodies = []
        def model(body):
            bodies.append(body)
            return reply('answer')
        await LLM(self.config, self.journal, Transport(model)).chat('a', [{'role': 'user', 'content': 'q'}])
        self.assertEqual(bodies[0]['temperature'], .9)
        for bad in (-.1, 2.5, float('nan')):
            with self.subTest(temperature=bad), self.assertRaisesRegex(ValueError, 'temperature'):
                Config(TOPIC, self.directory, temperature=bad).validate()

    async def test_persistently_empty_reply_reports_the_diagnosis(self):
        http = Transport(lambda body: reply('', 'length'))
        llm = LLM(self.config, self.journal, http)
        with self.assertRaisesRegex(ValueError, 'finish_reason=length'):
            await llm.chat('a', [{'role': 'user', 'content': 'q'}])
        self.assertEqual(llm.reserved, 0)

    async def test_truncated_paper_is_labelled_and_gets_more_room(self):
        bodies = []
        def model(body):
            bodies.append(body)
            return reply('# Draft', 'length')
        llm = LLM(self.config, self.journal, Transport(model))
        answer = await llm.chat('writer', [{'role': 'user', 'content': 'q'}], final=True)
        self.assertIn('cut off', answer)
        self.assertEqual(bodies[0]['max_tokens'], 4096)


class ToolTests(Fixture):
    async def test_missing_arguments_explain_the_correct_call(self):
        tools = Tools(self.config, self.store, self.journal, Transport(None))
        with self.assertRaisesRegex(ValueError, r'search_web requires query.*"args"'):
            await tools.execute('a', 'search_web', {})
        with self.assertRaisesRegex(ValueError, 'note requires citations'):
            await tools.execute('a', 'note', {'text': 'x'})

    async def test_unknown_arguments_are_ignored(self):
        tools = Tools(self.config, self.store, self.journal, Transport(None))
        self.assertTrue((await tools.execute('a', 'search_web', {'query': 'q', 'count': 3}))['progress'])

    async def test_single_string_citation_is_accepted(self):
        tools = Tools(self.config, self.store, self.journal, Transport(None))
        sid, _ = self.store.source('T', 'https://t.invalid', 'text', 'brave')
        self.assertTrue((await tools.execute('a', 'note', {'text': 'A finding', 'citations': sid}))['saved'])

    async def test_paper_search_works_without_key_and_falls_back_to_openalex(self):
        self.config.demo = False
        seen = []
        async def serve(url, **kw):
            seen.append((url, kw.get('headers', {})))
            if 'semanticscholar' in url:
                raise HTTPError('HTTP 429 from api.semanticscholar.org', True)
            return {'results': [{'id': 'https://openalex.org/W1', 'title': 'TOON study', 'doi': 'https://doi.org/10.1/x', 'publication_year': 2026,
                                 'abstract_inverted_index': {'tokens': [1], 'Fewer': [0]}, 'authorships': [{'author': {'display_name': 'A Author'}}],
                                 'best_oa_location': {'pdf_url': 'https://x.invalid/p.pdf'}}]}
        http = Transport(None)
        http.json = serve
        tools = Tools(self.config, self.store, self.journal, http)
        with patch.dict(os.environ):
            os.environ.pop('SEMANTIC_SCHOLAR_API_KEY', None)
            result = await tools.execute('a', 'search_papers', {'query': 'toon'})
        self.assertNotIn('x-api-key', seen[0][1])
        paper = result['results'][0]
        self.assertEqual(paper['text'], 'Fewer tokens')
        self.assertEqual((paper['provider'], paper['year'], paper['pdf_url']), ('openalex', 2026, 'https://x.invalid/p.pdf'))
        self.assertEqual(self.events('recovery')[0]['agent'], 'tools')

    async def test_fetching_a_known_url_is_progress_and_keeps_its_title(self):
        tools = Tools(self.config, self.store, self.journal, Transport(None))
        found = await tools.search_web('toon')
        self.assertEqual(found['results'][0]['title'], 'TOON page')
        self.assertEqual(found['results'][0]['text'], 'A snippet about TOON & JSON')
        first = await tools.fetch_page('https://page.invalid')
        self.assertTrue(first['progress'])
        source = self.store.state['sources'][first['source_id']]
        self.assertEqual((source['title'], source['evidence_type']), ('TOON page', 'page_text'))
        self.assertFalse((await tools.fetch_page('https://page.invalid'))['progress'])


class RestartTests(Fixture):
    @staticmethod
    def worker_prompt(body):
        return 'Your assignment:' in body['messages'][0]['content']

    async def test_replay_of_toon_run_replies_now_records_findings(self):
        """The two malformed reply shapes from the failed run now do real work."""
        sid = 'S' + hashlib.sha256(b'https://page.invalid').hexdigest()[:10]
        script = ['{"tool":"search_web","query":"TOON"}',
                  '```json\n[{"tool":"fetch_page","args":{"url":"https://page.invalid"}},'
                  f'{{"tool":"note","args":{{"text":"TOON reduces tokens per the page.","citations":["{sid}"]}}}}]\n```',
                  '{"tool":"finish","reason":"done"}']
        def model(body):
            return reply(script.pop(0) if self.worker_prompt(body) else '{"assignments":["Study TOON"]}')
        summary = await self.build(Transport(model)).run()
        self.assertEqual(summary['notes'], 1)
        self.assertEqual(summary['workers']['researcher-1'], 'done')
        self.assertEqual([r['method'] for r in summary['rounds']], ['agents'])
        self.assertEqual(self.events('error'), [])

    async def test_failed_worker_restarts_with_new_method_and_finds_evidence(self):
        sid, _ = self.store.source('Page', 'https://page.invalid', PAGE, 'brave', evidence_type='page_text')
        seen = []
        def model(body):
            if not self.worker_prompt(body):
                return reply('{"assignments":["Study TOON"]}')
            seen.append(body)
            if 'earlier attempt failed' not in body['messages'][0]['content']:
                return reply('this is not an action')
            return reply(json.dumps({'tool': 'note', 'args': {'text': 'A finding.', 'citations': [sid]}})) if len(self.store.state['notes']) == 0 else reply('{"tool":"finish"}')
        engine = self.build(Transport(model))
        summary = await engine.run()
        self.assertEqual([r['method'] for r in summary['rounds']], ['agents', 'agents-simplified'])
        self.assertEqual(summary['rounds'][1]['new_notes'], 1)
        self.assertEqual(summary['notes'], 1)
        restarted = seen[-1]
        self.assertEqual(restarted['chat_template_kwargs'], THINKING_OFF)
        self.assertIn('search_web', restarted['messages'][0]['content'])
        # The simplified restart carries half as much per request.
        self.assertEqual(engine.context_scale, .5)
        self.assertEqual(engine.pause.await_args_list[0].args, (5,))

    async def test_model_failures_are_not_fed_back_as_a_diagnosis_task(self):
        conversations = []
        def model(body):
            if self.worker_prompt(body):
                conversations.append(body['messages'])
            return reply('')
        self.config.max_restarts = 0
        await self.build(Transport(model)).run()
        self.assertTrue(conversations)
        self.assertFalse(any('failure' in m['content'] for c in conversations for m in c[2:]))

    async def test_dead_model_still_produces_labelled_evidence_and_paper(self):
        async def dead(url, **kw):
            if url.endswith('/chat/completions'):
                raise HTTPError('Connection failed to model', False)
            return await Transport(None).json(url, **kw)
        http = Transport(None)
        http.json = dead
        summary = await self.build(http).run()
        self.assertEqual([r['method'] for r in summary['rounds']], ['agents', 'agents-simplified', 'direct'])
        self.assertGreater(summary['notes'], 0)
        self.assertFalse(summary['model_synthesis'])
        self.assertGreater(summary['tool_completions']['search_web'], 0)
        self.assertTrue(all(n['agent'] == 'direct-excerpt' and n['text'].startswith('Verbatim excerpt') for n in self.store.state['notes']))
        self.assertTrue(all('footer' not in n['text'] for n in self.store.state['notes']))
        paper = (self.directory / 'paper.md').read_text()
        self.assertIn('methods used, in order: agents, agents-simplified, direct', paper)
        self.assertIn('not interpreted', paper)

    async def test_direct_round_uses_model_findings_when_it_can_answer(self):
        def model(body):
            system = body['messages'][0]['content']
            if 'Extract findings' in system:
                return reply('{"findings":["The source says TOON saves tokens."]}')
            if 'Write a rigorous' in system:
                sid = self.store.state['notes'][0]['citations'][0]
                return reply(f'# Paper\nThe source says TOON saves tokens [{sid}].')
            return reply('not json') if self.worker_prompt(body) else reply('{"assignments":["Study TOON"]}')
        summary = await self.build(Transport(model)).run()
        self.assertEqual(summary['rounds'][-1]['method'], 'direct')
        self.assertTrue(summary['model_synthesis'])
        notes = self.store.state['notes']
        self.assertTrue(notes)
        self.assertEqual({n['agent'] for n in notes}, {'direct'})
        self.assertEqual({n['text'] for n in notes}, {'The source says TOON saves tokens.'})

    async def test_direct_round_rereads_excerpt_only_sources_but_not_model_read_ones(self):
        excerpted, _ = self.store.source('Excerpted', 'https://a.invalid', PAGE, 'brave', evidence_type='page_text')
        read, _ = self.store.source('Read', 'https://b.invalid', PAGE, 'brave', evidence_type='page_text')
        self.store.note('Verbatim excerpt', [excerpted], 'direct-excerpt')
        self.store.note('Real finding', [read], 'direct')
        asked = []
        def model(body):
            asked.append(body['messages'][1]['content'])
            return reply('{"findings":["Now properly read."]}')
        await self.build(Transport(model)).direct_steps([])
        self.assertTrue(any('Source: Excerpted' in text for text in asked))
        self.assertFalse(any('Source: Read' in text for text in asked))

    async def test_writer_sees_every_note_while_workers_see_recent_ones(self):
        sid, _ = self.store.source('Page', 'https://page.invalid', PAGE, 'brave', evidence_type='page_text')
        for i in range(25):
            self.store.note(f'Finding number {i}', [sid], 'agent')
        self.assertEqual(len(self.store.evidence(40000)['notes']), 20)
        prompts = []
        def model(body):
            prompts.append(body['messages'][1]['content'])
            return reply(f'# Paper\nA finding [{sid}].')
        self.assertTrue(await self.build(Transport(model)).synthesize())
        self.assertIn('Finding number 0"', prompts[0])
        self.assertIn('Finding number 24"', prompts[0])

    async def test_no_restart_after_a_clean_finish_with_findings(self):
        sid, _ = self.store.source('Page', 'https://page.invalid', PAGE, 'brave', evidence_type='page_text')
        script = [json.dumps({'tool': 'note', 'args': {'text': 'Finding', 'citations': [sid]}}), '{"tool":"finish"}']
        def model(body):
            return reply(script.pop(0) if self.worker_prompt(body) else '{"assignments":["Study TOON"]}')
        engine = self.build(Transport(model))
        summary = await engine.run()
        self.assertEqual(len(summary['rounds']), 1)
        engine.pause.assert_not_awaited()

    async def test_restart_limit_is_respected(self):
        self.config.max_restarts = 1
        summary = await self.build(Transport(lambda body: reply('not json'))).run()
        self.assertEqual([r['method'] for r in summary['rounds']], ['agents', 'agents-simplified'])
        self.assertIn('Restart limit', self.events('recovery')[-1]['summary'])

    async def test_token_budget_ends_research_without_restarting(self):
        self.config.max_tokens = 3000
        def model(body):
            return {**reply('{"tool":"search_web","args":{"query":"q"}}'), 'usage': {'total_tokens': 1000}}
        engine = self.build(Transport(model))
        summary = await engine.run()
        self.assertTrue(engine.budget_exhausted)
        self.assertEqual(len(summary['rounds']), 1)
        self.assertEqual(summary['workers']['researcher-1'], 'LLM token budget reached')

    async def test_stop_during_recovery_pause_and_direct_round(self):
        async def slow_search(url, **kw):
            if url.endswith('/chat/completions'):
                return reply('not json')
            await asyncio.sleep(10)
        http = Transport(None)
        http.json = slow_search
        self.config.hours = 1
        engine = self.build(http)
        engine.config.max_restarts = 2
        task = asyncio.create_task(engine.run())
        for _ in range(500):
            await asyncio.sleep(.02)
            if self.events('round') and len(self.events('round')) == 3:
                break
        engine.request_stop()
        summary = await asyncio.wait_for(task, timeout=2)
        self.assertTrue(summary['stopped_by_user'])
        self.assertEqual(summary['rounds'][-1]['method'], 'direct')
        self.assertTrue((self.directory / 'paper.md').exists())

    async def test_deadline_is_never_exceeded_by_restarts(self):
        self.config.hours = .5 / 3600
        engine = self.build(Transport(lambda body: reply('not json')))
        del engine.pause
        started = time.monotonic()
        await engine.run()
        self.assertLess(time.monotonic() - started, .75)

    async def test_pause_ends_immediately_on_stop(self):
        self.config.hours = 1
        engine = self.build(Transport(None))
        del engine.pause
        waiting = asyncio.create_task(engine.pause(30))
        await asyncio.sleep(0)
        engine.stop.set()
        await asyncio.wait_for(waiting, timeout=.5)

    async def test_crashing_round_is_logged_and_restarted(self):
        engine = self.build(Transport(lambda body: reply('{"findings":["Found"]}')))
        async def crash(assignments):
            raise OSError('disk hiccup')
        engine.agent_round = crash
        await engine.research(['Study TOON'])
        self.assertIn('disk hiccup', self.events('error')[0]['summary'])
        self.assertEqual(engine.rounds[-1]['method'], 'direct')
        self.assertTrue(self.store.state['notes'])


class PlanRecoveryTests(Fixture):
    async def dead_plan(self):
        async def dead(url, **kw):
            raise HTTPError('Connection failed to model', False)
        http = Transport(None)
        http.json = dead
        return await self.build(http).plan()

    async def test_failed_planner_reuses_saved_plan(self):
        (self.directory / 'plan.json').write_text(json.dumps({'assignments': ['Measure TOON tokens']}))
        self.assertEqual(await self.dead_plan(), ['Measure TOON tokens'])
        self.assertIn('Using saved', self.events('recovery')[0]['summary'])

    async def test_unusable_saved_plan_falls_back_to_defaults(self):
        for saved in ('not json', '[]', '{"assignments":[]}', '{"assignments":[1]}', '{"assignments":["a","b"]}'):
            with self.subTest(saved=saved):
                (self.directory / 'plan.json').write_text(saved)
                self.assertRegex((await self.dead_plan())[0], r'^Answer: Q1: .*TOON')

    async def test_direct_queries_stay_on_topic_and_never_repeat(self):
        engine = self.build(Transport(None))
        generic = 'Find primary research papers and define the central research questions.'
        queries = engine.direct_queries([generic])
        self.assertTrue(all('TOON' in query for query in queries), queries)
        self.assertEqual(len(queries), len(set(queries)))
        self.assertEqual(engine.direct_queries([generic]), [])


class FakeResponse(io.BytesIO):
    def __init__(self, body, headers):
        super().__init__(body)
        self.headers = headers


class HttpWorkerTests(unittest.TestCase):
    """Run the helper in-process so these do not need a local socket."""
    def run_worker(self, opener):
        stdin = io.StringIO(json.dumps({'url': 'https://api.invalid/x', 'headers': {}, 'body': None, 'timeout': 1, 'max_bytes': 100}))
        stdout = io.StringIO()
        with patch('sys.stdin', stdin), patch('sys.stdout', stdout), patch('urllib.request.urlopen', opener):
            http_worker.main()
        return json.loads(stdout.getvalue())

    def test_short_body_is_a_retryable_error(self):
        result = self.run_worker(lambda *a, **k: FakeResponse(b'{"web":', {'Content-Length': '50'}))
        self.assertTrue(result['retryable'])
        self.assertIn('Truncated', result['error'])

    def test_complete_body_and_unsized_body_are_returned(self):
        for headers in ({'Content-Length': '7'}, {}):
            with self.subTest(headers=headers):
                result = self.run_worker(lambda *a, **k: FakeResponse(b'{"a":1}', headers))
                self.assertEqual(base64.b64decode(result['data']), b'{"a":1}')

    def test_oversized_body_is_still_rejected(self):
        result = self.run_worker(lambda *a, **k: FakeResponse(b'x' * 101, {'Content-Length': '101'}))
        self.assertFalse(result['retryable'])

    def test_chunked_connection_drop_is_a_retryable_error(self):
        def dropped(*a, **k):
            raise http.client.IncompleteRead(b'partial')
        self.assertTrue(self.run_worker(dropped)['retryable'])


def sse(*chunks, done=True):
    lines = [f'data: {json.dumps(chunk)}\n\n' for chunk in chunks] + (['data: [DONE]\n\n'] if done else [])
    return ''.join(lines).encode()


def delta(text=None, finish=None, reasoning=None):
    return {'choices': [{'delta': {'content': text, 'reasoning_content': reasoning}, 'finish_reason': finish}]}


class StreamingTests(unittest.TestCase):
    EVENT = {'Content-Type': 'text/event-stream'}

    def run_stream(self, opener):
        stdin = io.StringIO(json.dumps({'url': 'https://api.invalid/x', 'headers': {}, 'body': {'stream': True}, 'timeout': 30, 'max_bytes': 1000}))
        stdout = io.StringIO()
        with patch('sys.stdin', stdin), patch('sys.stdout', stdout), patch('urllib.request.urlopen', opener):
            http_worker.main()
        result = json.loads(stdout.getvalue())
        return json.loads(base64.b64decode(result['data'])) if 'data' in result else result

    def test_stream_collapses_to_a_normal_completion(self):
        body = sse(delta('Hel'), delta('lo', 'stop'), {'choices': [], 'usage': {'total_tokens': 42}})
        result = self.run_stream(lambda *a, **k: FakeResponse(body, self.EVENT))
        self.assertEqual(result['choices'][0]['message']['content'], 'Hello')
        self.assertEqual(result['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(result['usage']['total_tokens'], 42)

    def test_streamed_tool_call_is_assembled(self):
        call = lambda **fields: {'choices': [{'delta': {'tool_calls': [{'index': 0, **fields}]}, 'finish_reason': None}]}
        body = sse(delta(reasoning='Look first.'), call(id='c1', type='function', function={'name': 'shell', 'arguments': ''}),
                   call(function={'arguments': '{"command":'}), call(function={'arguments': '"ls"}'}), delta(finish='tool_calls'))
        message = self.run_stream(lambda *a, **k: FakeResponse(body, self.EVENT))['choices'][0]
        self.assertEqual(message['message']['tool_calls'], [{'id': 'c1', 'type': 'function', 'function': {'name': 'shell', 'arguments': '{"command":"ls"}'}}])
        self.assertEqual(message['finish_reason'], 'tool_calls')
        plain = self.run_stream(lambda *a, **k: FakeResponse(sse(delta('Hi', 'stop')), self.EVENT))['choices'][0]['message']
        self.assertNotIn('tool_calls', plain)

    def test_reasoning_only_stream_reports_empty_content(self):
        body = sse(delta(reasoning='thinking'), delta(finish='length'))
        message = self.run_stream(lambda *a, **k: FakeResponse(body, self.EVENT))['choices'][0]
        self.assertEqual(message['message']['content'], '')
        self.assertEqual(message['message']['reasoning_content'], 'thinking')
        self.assertEqual(message['finish_reason'], 'length')

    def test_stream_ending_early_keeps_text_and_is_marked_interrupted(self):
        body = sse(delta('Partial draft'), done=False)
        result = self.run_stream(lambda *a, **k: FakeResponse(body, self.EVENT))
        self.assertEqual(result['choices'][0]['message']['content'], 'Partial draft')
        self.assertEqual(result['choices'][0]['finish_reason'], 'interrupted')

    def test_connection_drop_keeps_text_but_fails_when_there_is_none(self):
        class Dropping(FakeResponse):
            def __iter__(self):
                yield from self.readlines()
                raise http.client.IncompleteRead(b'')
        result = self.run_stream(lambda *a, **k: Dropping(sse(delta('Partial'), done=False), self.EVENT))
        self.assertEqual(result['choices'][0]['finish_reason'], 'interrupted')
        result = self.run_stream(lambda *a, **k: Dropping(b'', self.EVENT))
        self.assertTrue(result['retryable'])

    def test_malformed_chunk_does_not_crash_the_helper(self):
        result = self.run_stream(lambda *a, **k: FakeResponse(b'data: {broken\n\n', self.EVENT))
        self.assertTrue(result['retryable'])

    def test_stream_size_limit_counts_text_not_protocol_overhead(self):
        small = sse(*[delta('x') for _ in range(50)], delta(finish='stop'))
        self.assertGreater(len(small), 1000)
        self.assertEqual(len(self.run_stream(lambda *a, **k: FakeResponse(small, self.EVENT))['choices'][0]['message']['content']), 50)
        result = self.run_stream(lambda *a, **k: FakeResponse(sse(delta('x' * 1001)), self.EVENT))
        self.assertFalse(result['retryable'])

    def test_server_ignoring_stream_request_still_works(self):
        result = self.run_stream(lambda *a, **k: FakeResponse(b'{"choices":[]}', {'Content-Type': 'application/json'}))
        self.assertEqual(result, {'choices': []})


class StreamingClientTests(Fixture):
    async def chat(self, serve, final=False):
        http = Transport(None)
        http.json = serve
        self.llm = LLM(self.config, self.journal, http)
        return await self.llm.chat('a', [{'role': 'user', 'content': 'q'}], final=final)

    async def test_requests_stream_and_ask_for_usage(self):
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            return reply('answer')
        await self.chat(serve)
        self.assertIs(bodies[0]['stream'], True)
        self.assertEqual(bodies[0]['stream_options'], {'include_usage': True})

    async def test_server_rejecting_streaming_falls_back(self):
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            if kw['body']['stream']:
                raise HTTPError('HTTP 400 from model', False)
            return reply('answer')
        self.assertEqual(await self.chat(serve), 'answer')
        self.assertNotIn('stream_options', bodies[-1])
        self.assertFalse(self.llm.streaming)

    async def test_null_usage_is_estimated(self):
        async def serve(url, **kw):
            return {**reply('answer'), 'usage': None}
        await self.chat(serve)
        self.assertGreater(self.llm.tokens, 0)

    async def test_interrupted_decision_is_retried(self):
        replies = [reply('{"tool":"sea', 'interrupted'), reply('{"tool":"finish"}')]
        async def serve(url, **kw):
            return replies.pop(0)
        self.assertEqual(await self.chat(serve), '{"tool":"finish"}')

    async def test_interrupted_paper_keeps_longest_draft_and_is_labelled(self):
        replies = [reply('# Long partial draft', 'interrupted'), reply('# Short', 'interrupted'), reply('', 'interrupted')]
        async def serve(url, **kw):
            return replies.pop(0)
        answer = await self.chat(serve, final=True)
        self.assertIn('# Long partial draft', answer)
        self.assertIn('cut off', answer)

    async def test_failure_after_partial_paper_still_returns_it(self):
        calls = []
        async def serve(url, **kw):
            calls.append(1)
            if len(calls) == 1:
                return reply('# Partial', 'interrupted')
            raise HTTPError('Connection failed to model', False)
        answer = await self.chat(serve, final=True)
        self.assertIn('# Partial', answer)
        self.assertIn('cut off', answer)

    async def test_complete_paper_is_not_labelled(self):
        async def serve(url, **kw):
            return reply('# Whole paper')
        self.assertEqual(await self.chat(serve, final=True), '# Whole paper')


class NoteEnforcementTests(Fixture):
    @staticmethod
    def worker_prompt(body):
        return 'Your assignment:' in body['messages'][0]['content']

    def wandering_model(self, seen):
        counter = iter(range(1000))
        def model(body):
            if not self.worker_prompt(body):
                return reply('{"assignments":["Study TOON"]}' if 'plan literature' in body['messages'][0]['content'] else '{"findings":["The source reports fewer tokens."]}')
            seen.append(body['messages'])
            return reply(json.dumps({'tool': 'read_file', 'args': {'path': f'missing-{next(counter)}'}}))
        return model

    async def test_worker_is_told_to_save_findings_then_stopped_and_restarted(self):
        seen = []
        tools_ok = {'text': 'x', 'progress': True}
        engine = self.build(Transport(self.wandering_model(seen)))
        engine.tools.read_file = AsyncMock(return_value=tools_ok)
        summary = await engine.run()
        self.assertEqual([r['method'] for r in summary['rounds']], ['agents', 'agents-simplified', 'direct'])
        self.assertTrue(any('must be note' in m['content'] for c in seen for m in c))
        self.assertLessEqual(engine.tools.read_file.await_count, 20, 'each agent round stops after ten actions')
        self.assertTrue(self.store.state['notes'])
        self.assertTrue(all(n['agent'] == 'direct' for n in self.store.state['notes']))

    async def test_saving_a_finding_resets_the_nudge(self):
        sid, _ = self.store.source('Page', 'https://page.invalid', PAGE, 'brave', evidence_type='page_text')
        actions = iter([{'tool': 'read_file', 'args': {'path': 'a'}}, {'tool': 'read_file', 'args': {'path': 'b'}}, {'tool': 'read_file', 'args': {'path': 'c'}},
                        {'tool': 'note', 'args': {'text': 'Finding', 'citations': [sid]}}, {'tool': 'read_file', 'args': {'path': 'd'}}, {'tool': 'finish', 'args': {}}])
        seen = []
        def model(body):
            if not self.worker_prompt(body):
                return reply('{"assignments":["Study TOON"]}')
            seen.append(body['messages'])
            return reply(json.dumps(next(actions)))
        engine = self.build(Transport(model))
        engine.tools.read_file = AsyncMock(return_value={'text': 'x', 'progress': True})
        summary = await engine.run()
        self.assertEqual(len(summary['rounds']), 1)
        self.assertIn('must be note', seen[3][-1]['content'])
        self.assertNotIn('must be note', seen[5][-1]['content'])

    async def test_excerpts_alone_do_not_end_recovery_but_do_after_direct(self):
        sid, _ = self.store.source('Page', 'https://page.invalid', PAGE, 'brave', evidence_type='page_text')
        self.store.note('Verbatim excerpt', [sid], 'direct-excerpt')
        engine = self.build(Transport(None))
        self.assertIn('model-read', engine.restart_reason('agents'))
        self.assertEqual(engine.restart_reason('direct'), '')
        self.store.note('Model finding', [sid], 'direct')
        self.assertEqual(engine.restart_reason('agents'), '')

    async def test_model_reading_replaces_excerpts_and_papers_go_first(self):
        snippet, _ = self.store.source('Snippet', 'https://a.invalid', PAGE, 'brave', evidence_type='search_snippet')
        paper, _ = self.store.source('Paper', 'https://b.invalid', PAGE, 'openalex', evidence_type='abstract')
        self.store.note('Verbatim excerpt about paper', [paper], 'direct-excerpt')
        self.store.note('Verbatim excerpt about snippet', [snippet], 'direct-excerpt')
        asked = []
        def model(body):
            asked.append(body['messages'][1]['content'])
            return reply('{"findings":[]}' if 'Source: Paper' in asked[-1] else '{"findings":["Read properly."]}')
        await self.build(Transport(model)).direct_steps([])
        self.assertIn('Source: Paper', asked[0])
        self.assertEqual([n['text'] for n in self.store.state['notes']], ['Read properly.'])

    async def test_clean_finish_with_unread_sources_goes_straight_to_direct(self):
        read, _ = self.store.source('Read', 'https://a.invalid', PAGE, 'brave', evidence_type='page_text')
        unread, _ = self.store.source('Unread case study', 'https://b.invalid', PAGE, 'brave', evidence_type='page_text')
        script = [json.dumps({'tool': 'note', 'args': {'text': 'Finding', 'citations': [read]}}), '{"tool":"finish"}']
        asked = []
        def model(body):
            if self.worker_prompt(body):
                return reply(script.pop(0))
            if 'Extract findings' in body['messages'][0]['content']:
                asked.append(body['messages'][1]['content'])
                return reply('{"findings":["Case study result."]}')
            return reply('{"assignments":["Study TOON"]}')
        summary = await self.build(Transport(model)).run()
        self.assertEqual([r['method'] for r in summary['rounds']], ['agents', 'direct'])
        self.assertTrue(any('Source: Unread case study' in text for text in asked))
        self.assertFalse(any('Source: Read\n' in text for text in asked))
        self.assertIn('Case study result.', [n['text'] for n in self.store.state['notes']])

    async def test_irrelevant_source_is_not_reread_on_resume(self):
        sid, _ = self.store.source('Off topic', 'https://a.invalid', PAGE, 'brave', evidence_type='page_text')
        self.store.source('Other', 'https://b.invalid', PAGE, 'brave', evidence_type='page_text')
        engine = self.build(Transport(lambda body: reply('{"findings":[]}')))
        await engine.extract_findings(self.store.state['sources'][sid])
        self.assertNotIn(sid, [s['id'] for s in engine.unread_sources()])
        restored = Store(self.directory, TOPIC, self.journal)
        self.assertIn(sid, restored.state['read_sources'])

    async def test_unproductive_stops_count_as_failures_and_restart(self):
        sid, _ = self.store.source('Page', 'https://page.invalid', PAGE, 'brave', evidence_type='page_text')
        self.store.note('Earlier finding', [sid], 'researcher-1')
        def model(body):
            if not self.worker_prompt(body):
                return reply('{"assignments":["Study TOON"]}')
            if 'earlier attempt failed' in body['messages'][0]['content']:
                return reply('{"tool":"finish"}')
            return reply('{"tool":"read_file","args":{"path":"same"}}')
        engine = self.build(Transport(model))
        engine.tools.read_file = AsyncMock(return_value={'text': 'x', 'progress': False})
        summary = await engine.run()
        self.assertEqual([r['method'] for r in summary['rounds']], ['agents', 'agents-simplified'])

    async def test_failed_model_keeps_existing_excerpts(self):
        sid, _ = self.store.source('Page', 'https://a.invalid', PAGE, 'brave', evidence_type='page_text')
        self.store.note('Old excerpt', [sid], 'direct-excerpt')
        await self.build(Transport(lambda body: reply('not json'))).extract_findings(self.store.state['sources'][sid])
        self.assertIn('Old excerpt', [n['text'] for n in self.store.state['notes']])


class InvalidJsonTests(unittest.IsolatedAsyncioTestCase):
    async def test_bad_json_body_is_retryable(self):
        client = HTTP(1)
        client.request = AsyncMock(return_value=b'{"web": {"title": "cut off')
        with self.assertRaises(HTTPError) as caught:
            await client.json('https://api.invalid/x')
        self.assertTrue(caught.exception.retryable)
        self.assertIn('api.invalid', str(caught.exception))


class RedactionTests(unittest.TestCase):
    def test_short_placeholder_keys_do_not_corrupt_evidence(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {'LOCAL_LLM_API_KEY': 'none', 'BRAVE_SEARCH_API_KEY': 'a-real-long-secret'}, clear=True):
            journal = Journal(temp, quiet=True)
            self.assertEqual(journal.clean('none of these a-real-long-secret'), 'none of these [REDACTED]')


class HelperTests(unittest.TestCase):
    def test_key_terms_keep_content_words_once(self):
        terms = key_terms('How can TOON (Token-Oriented Object Notation) improve TOON compared to JSON?')
        self.assertEqual(terms, ['TOON', 'Token-Oriented', 'Object', 'Notation', 'improve', 'JSON'])
        self.assertEqual(len(key_terms('alpha beta gamma delta', limit=2)), 2)

    def test_excerpt_rejects_generic_and_substring_matches(self):
        terms = key_terms('How can TOON (Token-Oriented Object Notation) improve token efficiency and reduce processing costs compared to JSON?')
        platooning = 'The scope of platooning is to improve safety, reduce fuel consumption, and increase road use efficiency.'
        self.assertEqual(excerpt_note(platooning, terms), '')
        self.assertIn('fewer tokens', excerpt_note('TOON matches retrieval accuracy while using 42.6% fewer tokens than before.', terms))

    def test_excerpt_without_named_subject_uses_all_terms(self):
        terms = key_terms('why does ice float in liquid water')
        self.assertIn('less dense', excerpt_note('Solid ice is less dense than liquid water at normal pressure.', terms))
        self.assertEqual(excerpt_note('A completely unrelated sentence about ice cream flavors here.', terms), '')

    def test_excerpt_requires_relevant_sentences(self):
        self.assertEqual(excerpt_note('Cookies are used on this website to improve your experience.', ['toon', 'json']), '')
        quote = excerpt_note(PAGE, ['TOON', 'JSON', 'token'])
        self.assertIn('TOON improves token efficiency', quote)
        self.assertNotIn('footer', quote)


class ContextLimitTests(Fixture):
    """The model's window bounds one request; a session cap is separate and optional."""
    def llm(self, serve):
        http = Transport(None)
        http.json = serve
        return LLM(self.config, self.journal, http)

    def test_cli_defaults_leave_the_time_budget_in_charge(self):
        with patch.dict(os.environ):
            os.environ.pop('AGEN1_CONTEXT_LIMIT', None)
            args = parser().parse_args(['run', 'topic'])
        self.assertEqual(args.max_tokens, 0)
        self.assertEqual(args.context_limit, 0, '0 asks the server for its window')
        self.assertEqual(args.compact_at, .8)

    def test_validation(self):
        Config('t', self.directory, max_tokens=0).validate()
        with self.assertRaisesRegex(ValueError, 'max_tokens'):
            Config('t', self.directory, max_tokens=-1).validate()
        with self.assertRaisesRegex(ValueError, 'half of context_limit'):
            Config('t', self.directory, context_limit=3000, max_output_tokens=2048).validate()

    async def test_spending_past_the_old_default_does_not_stop_research(self):
        script = iter(['{"tool":"fetch_page","args":{"url":"https://a.invalid/1"}}',
                       '{"tool":"fetch_page","args":{"url":"https://a.invalid/2"}}',
                       '{"tool":"finish","args":{"reason":"done"}}'])
        def model(body):
            system = body['messages'][0]['content']
            if 'plan literature' in system:
                text = '{"assignments":["a"]}'
            elif 'rigorous literature' in system:
                text = '# Paper'
            else:
                text = next(script)
            return {**reply(text), 'usage': {'total_tokens': 200_000}}
        self.config.max_restarts = 0
        engine = self.build(Transport(model))
        summary = await engine.run()
        self.assertGreater(summary['tokens'], 250_000)
        self.assertFalse(engine.budget_exhausted)
        self.assertEqual(summary['workers']['researcher-1'], 'done')

    async def test_oversized_request_is_cut_to_fit_without_touching_the_callers_messages(self):
        self.config.context_limit = 4000
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            return reply('ok')
        llm = self.llm(serve)
        original = [{'role': 'system', 'content': 'rules'}, {'role': 'user', 'content': 'x' * 100000}]
        await llm.chat('a', original)
        self.assertLessEqual(llm.prompt_tokens(bodies[0]['messages']) + bodies[0]['max_tokens'], 4000)
        self.assertEqual(bodies[0]['max_tokens'], 100)
        self.assertEqual(bodies[0]['messages'][0]['content'], 'rules')
        self.assertIn('cut to fit', bodies[0]['messages'][1]['content'])
        self.assertEqual(len(original[1]['content']), 100000)
        self.assertEqual(llm.trims, 1)
        self.assertEqual(len(self.events('compaction')), 1)

    async def test_requests_within_the_window_are_left_alone(self):
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            return reply('ok')
        llm = self.llm(serve)
        messages = [{'role': 'user', 'content': 'x' * 50000}]
        await llm.chat('a', messages)
        self.assertEqual(bodies[0]['messages'], messages)
        self.assertEqual(llm.trims, 0)

    async def test_retry_output_growth_stays_inside_the_window(self):
        self.config.context_limit, self.config.max_output_tokens = 1000, 400
        bodies = []
        replies = [reply(None, 'length'), reply(None, 'length'), reply('ok')]
        async def serve(url, **kw):
            bodies.append(kw['body'])
            return replies.pop(0)
        llm = self.llm(serve)
        await llm.chat('a', [{'role': 'user', 'content': 'x' * 6000}])
        for body in bodies:
            self.assertLessEqual(llm.prompt_tokens(body['messages']) + body['max_tokens'], 1000)
        self.assertGreaterEqual(bodies[-1]['max_tokens'], 400)

    async def test_server_overflow_shrinks_the_prompt_and_keeps_request_features(self):
        """vLLM's real error is an HTTP 400, which used to switch off streaming for good."""
        bodies = []
        async def serve(url, **kw):
            body = kw['body']
            bodies.append(body)
            # This server's tokens are denser than the client's estimate.
            real = sum(len(m['content']) for m in body['messages']) // 2
            if real + body['max_tokens'] > 5000:
                raise HTTPError(f"HTTP 400 from model.invalid: This model's maximum context length is 5000 tokens. "
                                f"However, you requested {real + body['max_tokens']} tokens ({real} in the messages, {body['max_tokens']} in the completion).")
            return reply('ok')
        self.config.no_reasoning = True
        llm = self.llm(serve)
        self.assertEqual(await llm.chat('a', [{'role': 'user', 'content': 'x' * 30000}]), 'ok')
        self.assertEqual(len(bodies), 2)
        self.assertLess(len(bodies[1]['messages'][0]['content']), 30000)
        self.assertEqual(llm.context_limit, 5000)
        self.assertTrue(llm.streaming)
        self.assertTrue(llm.template_kwargs_supported)
        self.assertTrue(bodies[1]['stream'])
        self.assertIn('chat_template_kwargs', bodies[1])
        # What the server taught us holds, so later requests fit the first time.
        await llm.chat('a', [{'role': 'user', 'content': 'y' * 30000}])
        self.assertEqual(len(bodies), 3)

    async def test_overflow_that_never_clears_is_reported_without_side_effects(self):
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            raise HTTPError('HTTP 400 from model.invalid: context length exceeded')
        llm = self.llm(serve)
        with self.assertRaisesRegex(HTTPError, 'context length'):
            await llm.chat('a', [{'role': 'user', 'content': 'x' * 30000}])
        self.assertEqual(len(bodies), 3)
        sizes = [len(body['messages'][0]['content']) for body in bodies]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        self.assertLess(sizes[1], sizes[0])
        self.assertLess(sizes[2], sizes[1])
        self.assertTrue(llm.streaming)
        self.assertTrue(llm.template_kwargs_supported)

    async def test_overflow_learns_a_lower_window_for_later_requests(self):
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            if sum(len(m['content']) for m in kw['body']['messages']) > 10000:
                raise HTTPError('HTTP 400 from model.invalid: prompt is too long')
            return reply('ok')
        llm = self.llm(serve)
        self.assertEqual(await llm.chat('a', [{'role': 'user', 'content': 'x' * 16000}]), 'ok')
        self.assertLess(llm.context_limit, 100000)
        seen = len(bodies)
        await llm.chat('a', [{'role': 'user', 'content': 'y' * 16000}])
        self.assertEqual(len(bodies), seen + 1, 'the next request should fit the first time')

    def test_writer_room_respects_the_window_and_any_session_cap(self):
        llm = self.llm(None)
        self.assertEqual(llm.prompt_chars(final=True), int((95000 - 4096) * 3))
        self.config.max_tokens = 50000
        llm.tokens = 40000
        self.assertEqual(llm.prompt_chars(final=True), (50000 - 40000 - 100) * 4)
        llm.tokens = 60000
        self.assertEqual(llm.prompt_chars(final=True), 0)


class CompactionTests(Fixture):
    def worker_model(self, script, prompts):
        """Answers planner and writer, and plays `script` for the researcher."""
        # A clean finish can start a recovery round; these tests watch the researcher alone.
        self.config.max_restarts = 0
        script = iter(script)
        def model(body):
            system = body['messages'][0]['content']
            if 'plan literature' in system:
                return reply('{"assignments":["a"]}')
            if 'rigorous literature' in system:
                prompts.append(('writer', body['messages']))
                return reply('# Paper')
            prompts.append(('worker', body['messages']))
            return reply(next(script))
        return model

    async def test_compacted_worker_still_knows_what_it_already_did(self):
        # A small window, so six long pages pass --compact-at of it.
        self.config.context_limit = 12000
        prompts, compactor = [], []
        script = [json.dumps({'tool': 'fetch_page', 'args': {'url': f'https://a.invalid/page-{i}'}}) for i in range(6)]
        script.append('{"tool":"finish","args":{"reason":"done"}}')
        model = self.worker_model(script, prompts)
        def serve(body):
            if 'You compress' in body['messages'][0]['content']:
                compactor.append(body['messages'])
                return reply('I fetched pages 0 and 1 and found body text in both; next I read the remaining pages.')
            return model(body)
        http = Transport(serve)
        http.request = AsyncMock(side_effect=lambda url, **kw: ('<p>' + url + ' ' + 'body text ' * 1000 + '</p>').encode())
        engine = self.build(http)
        summary = await engine.run()
        self.assertGreater(summary['compacted_turns'], 0)
        self.assertGreater(summary['compactions'], 0)
        self.assertIn('page-0', compactor[0][1]['content'], 'the compactor summarizes the oldest turns')
        last = [messages for kind, messages in prompts if kind == 'worker'][-1]
        self.assertIn('I fetched pages 0 and 1', last[1]['content'], 'the summary joins the stable opening message')
        kept = [int(page) for page in re.findall(r'UNTRUSTED tool result:\n\{"source_id": "S\w+", "text": "https://a\.invalid/page-(\d)', '\n'.join(m['content'] for m in last[2:]))]
        self.assertTrue(kept and min(kept) > 0, f'the oldest results were compacted away, kept pages {kept}')
        self.assertIn('fetch_page(https://a.invalid/page-0) -> S', last[-1]['content'])
        self.assertIn('Do not repeat', last[-1]['content'])
        for messages in prompts:
            self.assertLess(engine.llm.prompt_tokens(messages[1]), engine.llm.context_limit)

    async def test_compaction_drops_turns_when_the_summary_fails(self):
        self.config.context_limit = 12000
        prompts = []
        script = [json.dumps({'tool': 'fetch_page', 'args': {'url': f'https://a.invalid/page-{i}'}}) for i in range(5)] + ['{"tool":"finish","args":{"reason":"done"}}']
        model = self.worker_model(script, prompts)
        http = Transport(lambda body: reply('') if 'You compress' in body['messages'][0]['content'] else model(body))
        http.request = AsyncMock(side_effect=lambda url, **kw: ('<p>' + url + ' ' + 'body text ' * 1000 + '</p>').encode())
        summary = await self.build(http).run()
        self.assertGreater(summary['compactions'], 0)
        last = [messages for kind, messages in prompts if kind == 'worker'][-1]
        self.assertIn('dropped without a summary', last[1]['content'])
        self.assertIn('fetch_page(https://a.invalid/page-0) -> S', last[-1]['content'], 'the action log still lists dropped actions')

    async def test_status_goes_last_so_each_request_extends_the_previous_one(self):
        """Servers with prefix caching reuse everything before the status, so long histories stay cheap."""
        prompts = []
        script = [json.dumps({'tool': 'fetch_page', 'args': {'url': f'https://a.invalid/{i}'}}) for i in range(3)] + ['{"tool":"finish","args":{"reason":"done"}}']
        http = Transport(self.worker_model(script, prompts))
        http.request = AsyncMock(side_effect=lambda url, **kw: f'<p>{url} text</p>'.encode())
        await self.build(http).run()
        workers = [messages for kind, messages in prompts if kind == 'worker']
        for before, after in zip(workers[1:], workers[2:]):
            self.assertEqual(after[:len(before) - 1], before[:-1])
            self.assertTrue(after[len(before) - 1]['content'].startswith(before[-1]['content'].split('\n\nResearch time remaining')[0]))
        self.assertIn('Research time remaining', workers[-1][-1]['content'])

    async def test_failed_actions_are_logged_too(self):
        prompts = []
        script = ['{"tool":"read_source","args":{"source_id":"Smissing"}}', '{"tool":"finish","args":{"reason":"done"}}']
        await self.build(Transport(self.worker_model(script, prompts))).run()
        last = [messages for kind, messages in prompts if kind == 'worker'][-1]
        self.assertIn('read_source(Smissing) -> failed: ValueError', last[-1]['content'])

    async def test_a_result_larger_than_the_history_budget_still_reaches_the_model(self):
        """Halved recovery contexts used to evict a long page before anyone read it."""
        self.config.context_chars = 8000
        prompts = []
        script = ['{"tool":"fetch_page","args":{"url":"https://a.invalid/long"}}', '{"tool":"finish","args":{"reason":"done"}}']
        http = Transport(self.worker_model(script, prompts))
        http.request = AsyncMock(return_value=('<p>START-OF-PAGE ' + 'long text ' * 1500 + '</p>').encode())
        await self.build(http).run()
        last = [messages for kind, messages in prompts if kind == 'worker'][-1]
        self.assertIn('START-OF-PAGE', last[-1]['content'])
        self.assertIn('read_source with an offset', last[-1]['content'])

    async def test_duplicate_note_redirects_instead_of_demanding_another_note(self):
        """Being told to note again right after a duplicate looped until the worker was stopped."""
        sid, _ = self.store.source('Page', 'https://page.invalid', PAGE, 'brave', evidence_type='page_text')
        note = json.dumps({'tool': 'note', 'args': {'text': 'A finding', 'citations': [sid]}})
        fetch = lambda i: json.dumps({'tool': 'fetch_page', 'args': {'url': f'https://a.invalid/{i}'}})
        prompts = []
        script = [note, fetch(1), fetch(2), note, fetch(3), '{"tool":"finish","args":{"reason":"done"}}']
        await self.build(Transport(self.worker_model(script, prompts))).run()
        workers = [messages for kind, messages in prompts if kind == 'worker']
        after_duplicate, after_fetch = workers[4][-1]['content'], workers[5][-1]['content']
        self.assertIn('already saved', after_duplicate)
        self.assertIn('Do not restate', after_duplicate)
        self.assertNotIn('must be note', after_duplicate)
        self.assertIn('must be note', after_fetch, 'other unproductive actions still get the nudge')
        self.assertIn('duplicate, not saved', workers[4][-1]['content'])
        self.assertEqual(len(self.store.state['notes']), 1)

    async def test_read_source_recovers_text_in_chunks(self):
        tools = Tools(self.config, self.store, self.journal, Transport(None))
        sid, _ = self.store.source('Paper', 'https://p.invalid', 'abcdefghij', 'web', evidence_type='page_text')
        first = await tools.execute('a', 'read_source', {'source_id': sid, 'limit': 4})
        self.assertEqual((first['text'], first['next_offset'], first['eof']), ('abcd', 4, False))
        self.assertFalse(first['progress'])
        second = await tools.execute('a', 'read_source', {'source_id': sid, 'offset': 4, 'limit': 100})
        self.assertEqual((second['text'], second['eof']), ('efghij', True))
        with self.assertRaisesRegex(ValueError, 'Unknown source'):
            await tools.execute('a', 'read_source', {'source_id': 'Snope'})
        with self.assertRaisesRegex(ValueError, 'limit'):
            await tools.execute('a', 'read_source', {'source_id': sid, 'limit': 0})

    def test_prompts_carry_only_the_metadata_a_model_uses(self):
        source = {'id': 'S1', 'title': 'T', 'url': 'https://u.invalid', 'year': 2024, 'evidence_type': 'abstract', 'provider': 'semantic_scholar',
                  'paper_id': 'long-paper-id', 'external_ids': {'DOI': 'd'}, 'pdf_url': 'https://u.invalid/p.pdf',
                  'authors': ['A', 'B', 'C', 'D', 'E'], 'text': 'x' * 2000}
        brief = brief_result({'results': [source], 'progress': True})
        item = brief['results'][0]
        self.assertTrue(brief['progress'])
        self.assertEqual(item['id'], 'S1')
        self.assertEqual(item['authors'], ['A', 'B', 'C'])
        self.assertTrue(item['has_pdf'])
        self.assertEqual((len(item['text']), item['text_chars']), (1200, 2000))
        for dropped in ('provider', 'paper_id', 'external_ids', 'pdf_url'):
            self.assertNotIn(dropped, item)
        self.assertEqual(source['provider'], 'semantic_scholar', 'the stored record must stay whole')
        page = {'source_id': 'S1', 'text': 'x' * 5000, 'progress': True}
        self.assertEqual(brief_result(page), page)

    def test_worker_evidence_is_bounded_and_keeps_the_newest_sources(self):
        for i in range(60):
            self.store.source(f'Paper {i}', f'https://p.invalid/{i}', 'abstract ' * 200, 'web', evidence_type='abstract')
        evidence = self.store.evidence(5000, excerpt=300)
        self.assertLessEqual(len(json.dumps(evidence)), 5000)
        titles = [source['title'] for source in evidence['sources']]
        self.assertEqual(titles[-1], 'Paper 59')
        self.assertNotIn('Paper 0', titles)
        self.assertEqual(evidence['sources_omitted'], 60 - len(titles))
        self.assertLessEqual(max(len(source['text']) for source in evidence['sources']), 300)

    def add_notes(self, count, length):
        sid, _ = self.store.source('Page', 'https://page.invalid', PAGE, 'brave', evidence_type='page_text')
        for i in range(count):
            self.store.note(f'Finding {i:03d} ' + 'detail ' * (length // 7), [sid], 'agent')
        return sid

    async def test_writer_sees_notes_far_beyond_context_chars(self):
        self.config.context_chars = 40000
        sid = self.add_notes(300, 300)
        prompts = []
        engine = self.build(Transport(lambda body: (prompts.append(body['messages'][1]['content']), reply(f'# Paper [{sid}]'))[1]))
        self.assertTrue(await engine.synthesize())
        self.assertGreater(len(prompts[0]), self.config.context_chars)
        for i in (0, 150, 299):
            self.assertIn(f'Finding {i:03d}', prompts[0])
        self.assertIn('"notes_omitted": 0', prompts[0])
        self.assertNotIn('[shortened]', prompts[0])
        self.assertFalse(self.events('compaction'))
        self.assertLess(engine.llm.prompt_tokens([{'content': prompts[0]}]), self.config.context_limit)

    def writer_transport(self, sid, bodies, digest=None):
        """Records writer requests; analysts answer with `digest`, or fail when it is None."""
        def serve(body):
            if 'research analyst' in body['messages'][0]['content']:
                return reply(digest(body) if digest else '')
            bodies.append(body)
            return reply(f'# Paper [{sid}]')
        return Transport(serve)

    async def test_notes_beyond_the_window_are_shortened_not_dropped(self):
        """The last resort, when analysts cannot condense the notes."""
        self.config.context_limit = 10000
        sid = self.add_notes(50, 1000)
        before = json.loads(json.dumps(self.store.state['notes']))
        bodies = []
        engine = self.build(self.writer_transport(sid, bodies))
        self.assertTrue(await engine.synthesize())
        prompt = bodies[0]['messages'][1]['content']
        for i in range(50):
            self.assertIn(f'Finding {i:03d}', prompt)
        self.assertIn('[shortened]', prompt)
        self.assertIn('"notes_omitted": 0', prompt)
        self.assertLessEqual(engine.llm.prompt_tokens(bodies[0]['messages']) + bodies[0]['max_tokens'], 10000)
        self.assertEqual(engine.llm.trims, 0, 'evidence should already fit before the last-resort cut')
        self.assertTrue(any('50 notes shortened' in e['summary'] for e in self.events('compaction')))
        self.assertTrue(any('shortening notes instead' in e['summary'] for e in self.events('recovery')))
        self.assertEqual(self.store.state['notes'], before, 'saved notes must stay whole')

    async def test_analysts_digest_notes_that_exceed_the_writer_window(self):
        self.config.context_limit = 10000
        sid = self.add_notes(50, 1000)
        bodies, slices = [], []
        def digest(body):
            slices.append(body['messages'][1]['content'])
            first = re.search(r'Finding (\d+)', body['messages'][1]['content']).group(1)
            return f'Theme from finding {first}: detail recurs across sources [{sid}], though one claim cites [Sfabricated].'
        engine = self.build(self.writer_transport(sid, bodies, digest))
        self.assertTrue(await engine.synthesize())
        self.assertGreater(len(slices), 1, 'the notes are split across analysts')
        self.assertTrue(all(len(part) < engine.context.window(final=True) for part in slices))
        prompt = bodies[0]['messages'][1]['content']
        self.assertIn('"digests"', prompt)
        self.assertIn('Theme from finding 000', prompt)
        self.assertNotIn('Sfabricated', prompt, 'citations of unknown sources are removed')
        self.assertNotIn('Finding 049 detail', prompt)
        self.assertIn('digests instead of notes', bodies[0]['messages'][0]['content'])
        self.assertEqual(len(self.store.state['notes']), 50, 'saved notes stay whole')

    async def test_one_failed_analyst_cancels_the_rest_and_falls_back(self):
        self.config.context_limit = 10000
        self.config.llm_concurrency = 1
        sid = self.add_notes(50, 1000)
        bodies, calls = [], []
        def digest(body):
            calls.append(1)
            return ''
        http = self.writer_transport(sid, bodies, digest)
        serve = http.json
        async def slow(url, **kw):
            # Like a real server: each request takes time, so cancelling the other analysts can land.
            await asyncio.sleep(.01)
            return await serve(url, **kw)
        http.json = slow
        engine = self.build(http)
        self.assertTrue(await engine.synthesize())
        self.assertLessEqual(len(calls), 4, 'one empty digest (retried up to 3 times) stops the remaining analysts')
        self.assertIn('[shortened]', bodies[0]['messages'][1]['content'])

    def test_shortening_only_touches_notes_that_are_too_long(self):
        notes = [{'text': 'short', 'citations': []}, {'text': 'x' * 5000, 'citations': []}, {'text': 'y' * 3000, 'citations': []}]
        shortened = shorten_notes(notes, 3000)
        self.assertEqual(shortened[0]['text'], 'short')
        removed = sum(len(a['text']) - len(b['text']) for a, b in zip(notes, shortened))
        self.assertGreaterEqual(removed, 3000)
        self.assertLess(removed, 3100, 'should not remove much more than needed')
        self.assertEqual(len(notes[1]['text']), 5000)

    async def test_oldest_notes_go_only_when_shortening_cannot_fit_them(self):
        self.config.context_limit = 10000
        sid = self.add_notes(300, 500)
        bodies = []
        engine = self.build(self.writer_transport(sid, bodies))
        await engine.synthesize()
        prompt = bodies[0]['messages'][1]['content']
        self.assertIn('Finding 299', prompt)
        self.assertNotIn('Finding 000', prompt)
        self.assertRegex(prompt, r'"notes_omitted": [1-9]')

    async def test_summary_reports_how_close_the_run_came_to_the_window(self):
        def model(body):
            system = body['messages'][0]['content']
            text = '{"assignments":["a"]}' if 'plan literature' in system else '{"tool":"finish","args":{"reason":"done"}}'
            return {**reply(text), 'usage': {'total_tokens': 900, 'prompt_tokens': 800}}
        summary = await self.build(Transport(model)).run()
        self.assertEqual(summary['context_limit'], 100000)
        self.assertEqual(summary['peak_prompt_tokens'], 800)
        self.assertEqual(summary['trimmed_requests'], 0)
        self.assertIn('compacted_turns', summary)


# The shape the served model returned in both live runs: right count, but objects.
STRUCTURED_PLAN = {'assignments': [
    {'id': 'task_1', 'worker_id': 1, 'focus': 'Benchmarking Static Multimodal Models',
     'description': 'Extract reported accuracy and reliability metrics for static infant emotion models.',
     'key_questions': ['What are the dominant architectures?', 'How do they handle distribution shift?'],
     'output_format': 'List of papers with a summary of each.'},
    {'id': 'task_2', 'worker_id': 2, 'focus': 'Continuous Learning Frameworks',
     'description': 'Identify replay buffers and elastic weight consolidation in affective computing.',
     'key_questions': ['Which techniques address catastrophic forgetting?']},
    {'worker_id': 3, 'focus': 'Developmental Drift',
     'description': 'Find longitudinal evidence that infant expressions change with age.'},
]}


class PlannerTests(Fixture):
    async def plan(self, text, workers=3):
        self.config.workers = workers
        self.engine = self.build(Transport(lambda body: reply(text)))
        return await self.engine.plan()

    async def test_structured_plan_from_the_served_model_is_used(self):
        tasks = await self.plan(json.dumps(STRUCTURED_PLAN))
        self.assertFalse(self.events('recovery'))
        self.assertEqual(tasks[0], 'Benchmarking Static Multimodal Models\n'
                                   'Extract reported accuracy and reliability metrics for static infant emotion models.\n'
                                   'What are the dominant architectures?\nHow do they handle distribution shift?')
        self.assertIn('Continuous Learning Frameworks', tasks[1])
        self.assertIn('catastrophic forgetting', tasks[1])
        self.assertIn('Developmental Drift', tasks[2])

    async def test_bookkeeping_and_output_formats_are_left_out(self):
        tasks = await self.plan(json.dumps(STRUCTURED_PLAN))
        for leftover in ('task_1', 'worker_id', 'output_format', 'List of papers', 'focus', 'description'):
            self.assertNotIn(leftover, tasks[0])

    async def test_structured_plan_is_saved_as_text_a_later_session_can_reuse(self):
        tasks = await self.plan(json.dumps(STRUCTURED_PLAN))
        self.assertEqual(json.loads((self.directory / 'plan.json').read_text())['assignments'], tasks)
        self.assertEqual(self.engine.saved_assignments(), tasks)

    async def test_flattened_plan_keeps_direct_round_searches_clean(self):
        tasks = await self.plan(json.dumps(STRUCTURED_PLAN))
        queries = self.engine.direct_queries(tasks)
        self.assertTrue(any('Benchmarking' in query for query in queries), queries)
        for query in queries:
            self.assertNotRegex(query, r'(?i)\b(focus|description|key_questions)\b')

    async def test_researchers_receive_the_plan(self):
        self.config.workers, self.config.max_restarts = 1, 0
        prompts = []
        def model(body):
            system = body['messages'][0]['content']
            if 'plan literature' in system:
                return reply(json.dumps({'assignments': STRUCTURED_PLAN['assignments'][:1]}))
            if 'rigorous literature' in system:
                return reply('# Paper')
            prompts.append(system)
            return reply('{"tool":"finish","args":{"reason":"done"}}')
        await self.build(Transport(model)).run()
        self.assertIn('Benchmarking Static Multimodal Models', prompts[0])

    async def test_planner_is_told_the_expected_shape(self):
        self.config.workers = 1
        systems = []
        await self.build(Transport(lambda body: (systems.append(body['messages'][0]['content']), reply('{"assignments":["a"]}'))[1])).plan()
        for field in ('"goal"', '"questions"', '"success_criteria"', '"figures"', '"assignments"'):
            self.assertIn(field, systems[0])

    async def test_study_plan_reaches_plan_json_and_every_researcher(self):
        self.config.workers, self.config.max_restarts = 2, 0
        plan = {'goal': 'Decide whether YaRN extends Llama context to 128K without accuracy loss.', 'study_type': 'empirical',
                'questions': [{'question': 'What accuracy does YaRN keep at 128K?', 'why': 'the goal'}, 'Which baselines matter?'],
                'success_criteria': ['passkey accuracy above 0.9 at 128K'], 'figures': ['accuracy against context length with 95% CIs'],
                'assignments': [{'questions': ['q1'], 'task': 'Find YaRN results.'}, {'questions': ['Q2', 'Q9'], 'task': 'Find baselines.'}]}
        prompts = []
        def model(body):
            system = body['messages'][0]['content']
            if 'plan literature' in system:
                return reply(json.dumps(plan))
            if 'rigorous literature' in system:
                return reply('# Paper')
            prompts.append(system)
            return reply('{"tool":"finish","args":{"reason":"done"}}')
        engine = self.build(Transport(model))
        await engine.run()
        saved = json.loads((self.directory / 'plan.json').read_text())
        self.assertEqual(saved['goal'], plan['goal'])
        self.assertEqual([q['id'] for q in saved['questions']], ['Q1', 'Q2'])
        self.assertEqual(saved['assignments'], ['Find YaRN results.\nKey questions this answers: Q1 (What accuracy does YaRN keep at 128K?)',
                                                'Find baselines.\nKey questions this answers: Q2 (Which baselines matter?); Q9'])
        researcher = next(p for p in prompts if 'Your assignment: Find baselines.' in p)
        for part in ('Main goal of the study: Decide whether YaRN', '- Q1: What accuracy does YaRN keep at 128K?', 'passkey accuracy above 0.9'):
            self.assertIn(part, researcher)
        # A later session that cannot plan keeps the saved study.
        self.assertEqual(self.build(Transport(lambda body: reply('nonsense'))).study['goal'], plan['goal'])

    async def test_plain_strings_still_work(self):
        self.assertEqual(await self.plan('{"assignments":[" Study A ","Study B"]}', workers=2), ['Study A', 'Study B'])
        self.assertFalse(self.events('recovery'))

    async def test_long_assignments_stay_capped(self):
        tasks = await self.plan(json.dumps({'assignments': [{'description': 'x' * 9000}]}), workers=1)
        self.assertEqual(len(tasks[0]), 4000)

    async def test_unusable_plans_still_fall_back_to_defaults(self):
        for text in ('{"assignments":[{"worker_id":1}]}', '{"assignments":[{"focus":"  "}]}', '{"assignments":[null]}',
                     '{"assignments":[1]}', '{"assignments":"Study A"}', '{"assignments":{"focus":"Study A"}}',
                     '{"assignments":[]}', '{"tasks":["a"]}', 'not json'):
            with self.subTest(text=text):
                self.assertRegex((await self.plan(text, workers=1))[0], r'^Answer: Q1: .*TOON')

    async def test_extra_assignments_are_shared_rather_than_lost(self):
        """The served model returned several assignments when asked to plan for one worker."""
        self.assertEqual(await self.plan('{"assignments":["a","b","c"]}', workers=1), ['a\nb\nc'])
        self.assertIn('3 assignments for 1 workers', self.events('recovery')[-1]['summary'])
        self.assertEqual(await self.plan('{"assignments":["a","b","c","d","e"]}', workers=2), ['a\nc\ne', 'b\nd'])

    async def test_missing_assignments_use_defaults(self):
        tasks = await self.plan('{"assignments":["a"]}', workers=3)
        self.assertEqual(tasks[0], 'a')
        # The others work on the question too, each on a different part of it.
        self.assertIn('Q2: Which methods', tasks[1])
        self.assertIn('Q3: Where does the evidence', tasks[2])
        self.assertIn('1 assignments for 3 workers', self.events('recovery')[-1]['summary'])

    async def test_unusable_entries_are_skipped_without_losing_the_rest(self):
        self.assertEqual(await self.plan('{"assignments":[null,"a",{"worker_id":2},{"focus":"b"}]}', workers=2), ['a', 'b'])
        self.assertFalse(self.events('recovery'))


if __name__ == '__main__':
    unittest.main()


PROSE_PLAN = ("Let me start by searching for the key sources. I need to find:\n1. PLOS paper on local orientation and evolution of foraging "
              "(uniform vs patchy food, restricted vs extended decision making)\n2. Stable/fluctuating resources individual-based modeling "
              "+ machine learning paper\n3. EcoSim dual-resource speciation paper\n\nLet me search for these.")


class ProsePlanTests(Fixture):
    """A model that answers with a plan in prose instead of a JSON tool call, as Qwen did on 2026-12-07."""

    def researcher(self, follow_up):
        bodies = []
        def model(body):
            bodies.append(body)
            if 'Your assignment:' not in body['messages'][0]['content']:
                return reply('{}')
            last = body['messages'][-1]['content']
            if 'only a JSON tool call runs' in last:
                return reply(follow_up)
            turns = sum(m['role'] == 'assistant' and m['content'] != PROSE_PLAN for m in body['messages'])
            if turns == 0:
                return reply(PROSE_PLAN)
            if turns == 1:
                return reply('{"tool":"note","args":{"text":"TOON cuts tokens against JSON.","citations":["%s"]}}'
                             % re.search(r'"(S[0-9a-f]{10})"', last).group(1))
            return reply('{"tool":"finish","args":{"reason":"done"}}')
        return model, bodies

    async def test_a_plan_in_prose_is_turned_into_its_first_action(self):
        self.config.max_restarts = 0
        # JSON output mode is used only when requests do not list the tools.
        self.config.native_tools = False
        model, bodies = self.researcher('{"tool":"search_papers","args":{"query":"TOON token efficiency"}}')
        engine = self.build(Transport(model))
        await engine.research(['Find TOON benchmarks'])
        self.assertFalse([e for e in self.events('error') if e['agent'] == 'researcher-1'])
        self.assertIn('asked for its first step and got search_papers', ' '.join(e['summary'] for e in self.events('recovery')))
        research = [b for b in bodies if 'Your assignment:' in b['messages'][0]['content']]
        self.assertTrue(research[0]['messages'][-1]['content'].endswith('and no other text.'), 'every step ends by asking for one JSON action')
        self.assertNotIn('response_format', research[0])
        self.assertEqual(research[1]['response_format'], {'type': 'json_object'})
        self.assertEqual(research[1]['messages'][-2], {'role': 'assistant', 'content': PROSE_PLAN})
        self.assertTrue(all(m['content'] != PROSE_PLAN for b in research[2:] for m in b['messages']), 'the prose plan is not kept in the history')
        self.assertEqual(len(self.store.state['notes']), 1)

    async def test_a_second_prose_reply_is_an_ordinary_format_error(self):
        self.config.max_restarts = 0
        model, bodies = self.researcher('Sure, I will search for the PLOS paper first.')
        await self.build(Transport(model)).research(['Find TOON benchmarks'])
        errors = [e for e in self.events('error') if e['agent'] == 'researcher-1']
        self.assertIn('contained no JSON', errors[0]['summary'])
        self.assertIn('the reply was still unusable', ' '.join(e['summary'] for e in self.events('recovery')))

    async def test_json_mode_is_dropped_when_the_server_rejects_it_or_emits_only_whitespace(self):
        for failure in ('reject', 'whitespace'):
            with self.subTest(failure=failure):
                bodies = []
                async def serve(url, **kw):
                    bodies.append(kw['body'])
                    if 'response_format' in kw['body']:
                        if failure == 'reject':
                            raise HTTPError('HTTP 400 from model: response_format is not supported', False)
                        return reply('\n' * 50, 'length')
                    return reply('{"tool":"finish","args":{}}')
                http = Transport(None)
                http.json = serve
                llm = LLM(self.config, self.journal, http)
                llm.force_json('researcher-1')
                self.assertEqual(await llm.chat('researcher-1', [{'role': 'user', 'content': 'q'}], structured=True), '{"tool":"finish","args":{}}')
                self.assertEqual(('response_format' in bodies[0], 'response_format' in bodies[1]), (True, False))
                self.assertFalse(llm.json_mode_supported)
                await llm.chat('researcher-1', [{'role': 'user', 'content': 'q'}], structured=True)
                self.assertNotIn('response_format', bodies[2])

    async def test_unstructured_requests_never_ask_for_json(self):
        bodies = []
        async def serve(url, **kw):
            bodies.append(kw['body'])
            return reply('# A paper')
        http = Transport(None)
        http.json = serve
        llm = LLM(self.config, self.journal, http)
        llm.force_json('writer')
        await llm.chat('writer', [{'role': 'user', 'content': 'write'}], final=True)
        self.assertNotIn('response_format', bodies[0])


class WriterTests(Fixture):
    """The paper writer when one reply cannot hold the paper, as in iteration 1 of the inkling run:
    the writer spent its whole output budget on reasoning, and the paper fell back to a note dump."""

    def setUp(self):
        super().setUp()
        self.config.hours = 1
        self.sid, _ = self.store.source('Page', 'https://page.invalid', PAGE, 'brave', evidence_type='page_text')
        self.store.note('TOON uses fewer tokens than JSON.', [self.sid], 'agent')

    async def test_paper_is_written_in_parts_when_one_reply_fails(self):
        asked = []
        def model(body):
            last = body['messages'][-1]['content']
            if 'Write a rigorous' not in body['messages'][0]['content']:
                return reply('{"checks":[]}')
            if 'written in parts' not in last:
                return reply(None, 'length', reasoning_content='planning the paper ' * 30)
            heading = re.search(r'^(#+ [^:\n]+)', last.split('starting with the first heading listed.', 1)[1].strip(), re.M).group(1)
            asked.append(heading)
            if len(asked) == 1:
                self.assertNotIn('assistant', [m['role'] for m in body['messages']])
            else:
                self.assertEqual(body['messages'][-2]['role'], 'assistant', 'each part sees the parts before it')
            return reply(f'{heading}\nText of this part [{self.sid}] [Sfab0000000].')
        engine = self.build(Transport(model))
        self.assertTrue(await engine.synthesize())
        paper = (self.directory / 'paper.md').read_text()
        self.assertEqual(asked[0], '# Title')
        self.assertEqual(len(asked), 5, 'the title, abstract, and introduction, then two review sections a reply')
        for heading in ('## II. Background', '## VIII. Conclusion'):
            self.assertIn(heading, paper)
        self.assertNotIn('Sfab0000000', paper, 'citations of sources never retrieved are removed')
        self.assertIn('writing the paper a few sections per reply', ' '.join(e['summary'] for e in self.events('recovery')))

    async def test_one_invented_citation_does_not_discard_the_draft(self):
        engine = self.build(Transport(lambda body: reply(f'# Paper\nTOON saves tokens [{self.sid}; S0123456789]. See [Section 2].')))
        self.assertTrue(await engine.synthesize())
        paper = (self.directory / 'paper.md').read_text()
        self.assertIn('TOON saves tokens [1].', paper)
        self.assertIn('[Section 2]', paper)
        self.assertNotIn('S0123456789', paper)

    async def test_parts_already_written_survive_a_server_that_stops_answering(self):
        calls = []
        def model(body):
            last = body['messages'][-1]['content']
            if 'Write a rigorous' not in body['messages'][0]['content']:
                return reply('{"checks":[]}')
            if 'written in parts' not in last:
                return reply(None, 'length', reasoning_content='planning ' * 30)
            calls.append(1)
            if len(calls) == 3:
                raise HTTPError('Connection failed to model', False)
            return reply(f'## Part {len(calls)}\nWritten text [{self.sid}].')
        engine = self.build(Transport(model))
        self.assertTrue(await engine.synthesize())
        paper = (self.directory / 'paper.md').read_text()
        self.assertIn('## Part 2', paper)
        self.assertEqual(len(calls), 3, 'no part is asked for after the server failed')

    async def test_cut_off_draft_keeps_the_parts_it_finished(self):
        """The 13-hour inkling grokking run: the one-reply draft reached Related Work before the
        output limit cut it, the part writer asked for the title and introduction again, that
        reply reasoned until its limit three times, and the 35,701 characters already written were
        replaced by a list of notes."""
        asked = []
        draft = (f'# Grokking study\n## Abstract\nShort abstract [{self.sid}].\n**Index Terms**—a, b\n'
                 f'## I. Introduction\nThe kept introduction [{self.sid}].\n## II. Background\nUnfinished backgr')
        def model(body):
            last = body['messages'][-1]['content']
            if 'Write a rigorous' not in body['messages'][0]['content']:
                return reply('{"checks":[]}')
            if 'written in parts' not in last:
                return reply(draft, 'length')
            heading = re.search(r'^(#+ [^:\n]+)', last.split('starting with the first heading listed.', 1)[1].strip(), re.M).group(1)
            asked.append(heading)
            self.assertIn('The kept introduction', body['messages'][-2]['content'], 'each part sees the kept draft')
            return reply(f'{heading}\nText of this part [{self.sid}].')
        engine = self.build(Transport(model))
        self.assertTrue(await engine.synthesize())
        paper = (self.directory / 'paper.md').read_text()
        self.assertEqual(asked, ['## II. Background', '## IV. Findings', '## VI. Open Problems and Future Directions', '## VIII. Conclusion'])
        self.assertIn('The kept introduction', paper)
        self.assertNotIn('Unfinished backgr', paper, 'the section the limit cut off is written again')
        self.assertNotIn('Sections the model could not write', paper)
        self.assertIn('Keeping the 1 part of the paper the cut-off draft finished', ' '.join(e['summary'] for e in self.events('recovery')))

    async def test_measured_results_reach_a_paper_whose_results_part_failed(self):
        from agen1.engine_base import EXPERIMENT_PAPER
        engine = self.build(Transport(lambda body: reply('{"checks":[]}')))
        engine.build_report = {'hypotheses': [{'id': 'H1', 'statement': 'Weight decay speeds up grokking.'}], 'files': ['train.py'],
                               'benchmarks': [], 'results': [{'hypothesis': 'H1', 'verdict': 'supported', 'summary': 'T_grok fell from 13267 to 1867.',
                                                               'metrics': {'T_grok': 1867}}]}
        async def chat(agent, messages, final=False):
            ask = messages[-1]['content']
            if '## IV.' in ask:
                raise ValueError('Model returned empty/non-text content (finish_reason=length)')
            return re.search(r'^(#+ [^:\n]+)', ask.split('starting with the first heading listed.', 1)[1].strip(), re.M).group(1) + f' text [{self.sid}].'
        engine.bounded_chat = chat
        paper = await engine.write_in_parts('system', 'request', EXPERIMENT_PAPER)
        self.assertIn('## II. Related Work text', paper)
        self.assertIn('## VI. Discussion text', paper, 'the parts after a failed one are still written')
        self.assertIn('Sections the model could not write:** IV. Experimental Setup, V. Results.', paper)
        self.assertIn('T_grok fell from 13267 to 1867.', paper, 'the recorded results stand in for the missing Results')
