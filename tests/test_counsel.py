"""Other models the lab asks: which ones, what they are told and with whose key, and what happens when they do not answer."""
import asyncio
import json
import os
import unittest
from unittest.mock import patch

from agen1 import counsel
from agen1.builder import BuildTools
from agen1.config import Config, parse_advisors
from agen1.network import HTTPError
from tests.test_mind import Lab


FAR = 'far-model@https://far.example/v1#FAR_API_KEY'


class ChoosingTests(unittest.TestCase):
    def test_other_families_come_first_and_the_larger_ones_before_the_smaller(self):
        listed = ['qwen2.5:14b', 'llama3.1:8b', 'llama3.2:3b', 'mistral:7b', 'gemma2:9b', 'qwen3:32b', 'nomic-embed-text:latest', 'bge-m3', 'whisper-large', 'llama-guard3:8b']
        self.assertEqual(counsel.choose(listed, 'qwen2.5:14b'), ['gemma2:9b', 'llama3.1:8b', 'mistral:7b'])
        self.assertEqual(counsel.choose(['qwen2.5:14b', 'qwen2.5:32b', 'qwen3:14b', 'nomic-embed-text'], 'qwen2.5:14b'), ['qwen2.5:32b', 'qwen3:14b'])

    def test_one_model_under_several_names_does_not_agree_with_itself(self):
        # A server that offers one model for several efforts and windows, and another one.
        presets = ['other1', 'house-max', 'house-high', 'house-low', 'house-fast', 'house-200k', 'house-200k-low']
        self.assertEqual(counsel.choose(presets, 'house-200k'), ['other1'])
        for name, other, same in (('qwen2.5:14b', 'qwen2.5:14b-instruct-q8_0', True), ('qwen2.5:latest', 'Qwen/Qwen2.5', True), ('qwen2.5:14b', 'qwen2.5:7b', False), ('gemma-2-9b', 'gemma-3-9b', False), ('llama3.1:8b', 'mistral:8b', False)):
            self.assertEqual(counsel.one_model(name, other), same, (name, other))

    def test_a_service_paid_for_by_use_waits_until_you_name_its_models(self):
        for url, count, words in (('https://api.openai.com/v1', 3, 'paid for by use'), ('https://openrouter.ai/api/v1', 3, 'paid for by use'), ('http://127.0.0.1:4000/v1', 40, 'too many')):
            models, note = counsel.automatic(url, [f'family{chr(97 + i % 26)}{i}:{i + 1}b' for i in range(count)], 'own')
            self.assertEqual((models, words in note), ([], True), url)
        self.assertEqual(counsel.automatic('http://127.0.0.1:11434/v1', ['own', 'mistral:7b'], 'own'), (['mistral:7b'], ''))
        # A gateway on this computer may pass questions on to such a service.
        hosted = ['gpt-5', 'openai/gpt-4o-mini', 'claude-sonnet-5-6', 'gemini/gemini-pro', 'o3-mini', 'xai/grok-4', 'deepseek-chat']
        models, note = counsel.automatic('http://127.0.0.1:4000/v1', ['own', *hosted], 'own')
        self.assertEqual((models, 'paid for by use' in note), ([], True))
        open_ones = ['gpt-oss:20b', 'gemma2:9b', 'deepseek-r1:14b', 'mistral-small:24b', 'olmo2:7b', 'phi4']
        self.assertEqual([counsel.automatic('http://127.0.0.1:4000/v1', ['own', name, *hosted], 'own')[0] for name in open_ones], [[name] for name in open_ones])
        self.assertEqual(counsel.automatic('http://127.0.0.1:11434/v1', [], 'own'), ([], ''))

    def test_advisers_are_named_with_their_server_and_the_variable_that_holds_their_key(self):
        self.assertEqual(parse_advisors(f'qwen3:8b, {FAR}'), [{'model': 'qwen3:8b', 'url': '', 'key': ''}, {'model': 'far-model', 'url': 'https://far.example/v1', 'key': 'FAR_API_KEY'}])
        self.assertEqual([m['model'] for m in parse_advisors('@cf/meta/llama-3-8b,qwen3-8b@q4_k_m')], ['@cf/meta/llama-3-8b', 'qwen3-8b@q4_k_m'], 'some names have an @ of their own')
        self.assertEqual([parse_advisors(text) for text in ('AUTO', '', None)], ['auto', 'none', 'none'])
        for text in ('a b', 'x#KEY', 'x@api.example.com/v1#KEY', 'x@localhost:8000/v1', 'a,b,c,d,e,f', ' , '):
            with self.assertRaises(ValueError, msg=text):
                parse_advisors(text)
        with self.assertRaisesRegex(ValueError, 'MINE_API_KEY'):
            # A variable that does not look like a key would reach the commands that engineers run.
            Config('x', '/tmp/x', advisors='x@https://far.example/v1#MINE').validate()


class AskingTests(Lab):
    def said(self, agent='counsel', kind='status'):
        found = [json.loads(line) for line in (self.run_dir / 'events.jsonl').read_text().splitlines()]
        return [e['summary'] for e in found if e['agent'] == agent and e['kind'] == kind]

    async def test_it_says_whom_it_asks_and_doubts_itself_when_that_is_few(self):
        for others, voices, words in (({}, ['qwen2.5:14b as its own doubter'], 'No other model to ask'), ({'mistral:7b': {}}, ['mistral:7b', 'qwen2.5:14b as its own doubter'], 'also asks mistral:7b, and its own model once more'),
                                      ({'mistral:7b': {}, 'gemma2:9b': {}}, ['gemma2:9b', 'mistral:7b'], 'also asks gemma2:9b, mistral:7b: each alone')):
            with self.subTest(others=list(others)):
                await self.lab(others=others, advisors='auto', model='qwen2.5:14b')
                self.assertEqual([v.name for v in self.engine.counsel.voices], voices)
                self.assertIn(words, self.said()[-1])
        await self.lab(others={'mistral:7b': {}}, advisors='mistral:7b', model='qwen2.5:14b')
        self.assertEqual([v.name for v in self.engine.counsel.voices], ['mistral:7b'], 'you named whom to ask')
        await self.lab(others={'mistral:7b': {}}, advisors='none')
        self.assertEqual(self.engine.counsel.voices, [])

    async def test_every_server_gets_its_own_key_and_yours_goes_to_no_other(self):
        with patch.dict(os.environ, {'LOCAL_LLM_API_KEY': 'home-secret-key', 'FAR_API_KEY': 'far-secret-key'}):
            await self.lab(others={'far-model': {'answer': 'Yes, says far-secret-key.'}, 'near': {'answer': 'No.'}}, advisors=f'near,{FAR}')
            answers = await self.engine.counsel.ask(counsel.VIEW, 'Is it so?', 5, private='\nFrom your file: our sales fell.')
        keys = {r['who']: (r['url'], r['headers'].get('Authorization'), 'our sales fell' in r['user'], 'temperature' in r['body']) for r in self.model.requests}
        self.assertEqual(keys, {'near': (self.engine.config.base_url + '/chat/completions', 'Bearer home-secret-key', True, True), 'far-model': ('https://far.example/v1/chat/completions', 'Bearer far-secret-key', False, False)})
        self.assertEqual([a['by'] for a in answers], ['near', 'far-model'])
        self.assertNotIn('far-secret-key', (self.run_dir / 'events.jsonl').read_text())

    async def test_an_adviser_without_its_key_is_left_out_and_named(self):
        with patch.dict(os.environ):
            os.environ.pop('FAR_API_KEY', None)
            await self.lab(others={'near': {'answer': 'No.'}}, advisors=f'near,{FAR}')
        self.assertEqual(([v.name for v in self.engine.counsel.voices], self.said(kind='error')), (['near'], ['far-model is not asked: the environment variable FAR_API_KEY is not set']))

    async def test_who_does_not_answer_is_soon_asked_no_more(self):
        async def slow():
            await asyncio.sleep(30)
        await self.lab(others={'good': 'Plain words, no JSON.', 'broken': HTTPError('HTTP 500: broken'), 'slow': slow})
        ask = lambda: self.engine.counsel.ask(counsel.VIEW, 'Is it so?', 1.05)
        self.assertEqual(await ask(), [{'by': 'good', 'data': {'text': 'Plain words, no JSON.'}}])
        await ask()
        self.assertEqual([v.name for v in self.engine.counsel.voices], ['good'])
        self.assertEqual([s for s in self.said() if 'no more' in s], ['broken is asked no more: it failed 2 times in a row', 'slow is asked no more: it failed 2 times in a row'])
        self.assertIn('slow did not answer within 1s', self.said('counsel-3', 'error'))
        # Everything that was answered counts toward the session's limit, once.
        self.assertEqual(self.engine.llm.tokens, 100)

    async def test_a_hosted_model_that_takes_no_max_tokens_is_asked_in_its_own_words(self):
        await self.lab(others={'far-model': [HTTPError("HTTP 400: Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."), {'answer': 'Yes.'}, {'answer': 'Still.'}]}, advisors='far-model@https://far.example/v1')
        self.assertEqual([(await self.engine.counsel.ask(counsel.VIEW, 'Is it so?', 5))[0]['data'] for _ in range(2)], [{'answer': 'Yes.'}, {'answer': 'Still.'}])
        self.assertEqual([('max_tokens' in r['body'], 'max_completion_tokens' in r['body']) for r in self.model.requests], [(True, False), (False, True), (False, True)])

    async def test_a_model_that_takes_no_temperature_is_asked_without_one(self):
        await self.lab(others={'near': [HTTPError('HTTP 400: temperature may not be set for this model'), {'answer': 'Yes.'}]})
        self.assertEqual((await self.engine.counsel.ask(counsel.VIEW, 'Is it so?', 5))[0]['data'], {'answer': 'Yes.'})
        self.assertEqual(['temperature' in r['body'] for r in self.model.requests], [True, False])


class AgentTests(Lab):
    QUESTION = 'The loss is flat from step 1 on. The learning rate is 0.001. What should I look at first?'

    async def test_an_engineer_gets_opinions_and_no_evidence(self):
        await self.lab(others={'near': 'Look at the data loader. The accuracy will be 0.7315.', 'other': 'The labels.'})
        self.engine.phase_deadline = self.engine.build_deadline
        tools = BuildTools(self.engine)
        self.assertIn('ask', tools.known)
        said = await tools.execute('engineer-1', 'ask', {'question': self.QUESTION})
        self.assertEqual([a['by'] for a in said['answers']], ['near', 'other'])
        self.assertIn('not evidence', said['note'])
        self.assertIn('The learning rate is 0.001', self.model.requests[0]['user'])
        self.assertNotIn(self.engine.config.topic, self.model.requests[0]['user'], 'they know only what they are told')
        # A number somebody named was not measured.
        tools.hypotheses = [{'id': 'M1', 'kind': 'measurement', 'statement': 'The accuracy.', 'metric': 'accuracy', 'conditions': [], 'revision': 1}]
        tools.benchmarks.registry.register_hypotheses(tools.hypotheses)
        with self.assertRaisesRegex(ValueError, '0.7315'):
            await tools.execute('engineer-1', 'record_result', {'hypothesis': 'M1', 'verdict': 'answered', 'summary': 'The accuracy is 0.7315, as the others say, on the whole data.', 'metrics': {'accuracy': .7315}})

    async def test_asking_has_an_end_and_needs_facts(self):
        await self.lab(others={'near': 'Try it.'})
        ask = lambda question=self.QUESTION, task='engineer-1': self.engine.counsel.consult(task, task, question, 5)
        with self.assertRaisesRegex(ValueError, 'the facts'):
            await ask('Why?')
        for _ in range(counsel.PER_TASK):
            await ask()
        with self.assertRaisesRegex(ValueError, 'enough in this task'):
            await ask()
        await ask(task='engineer-2')
        self.engine.counsel.asked = counsel.PER_SESSION
        with self.assertRaisesRegex(ValueError, 'enough in this session'):
            await ask(task='engineer-3')

    async def test_nobody_else_no_tool(self):
        await self.lab()
        self.assertNotIn('ask', BuildTools(self.engine).known)
        with self.assertRaisesRegex(ValueError, 'no other model'):
            await self.engine.counsel.consult('engineer-1', 'engineer-1', self.QUESTION, 5)

    async def test_with_files_of_yours_agents_ask_only_models_on_your_own_server(self):
        await self.lab(others={'near': 'Near.', 'far-model': 'Far.'}, advisors='near,far-model@https://far.example/v1')
        names = lambda: [v.name for v in self.engine.counsel.for_agents]
        self.assertEqual(names(), ['near', 'far-model'])
        self.engine.store.source('sales.csv', 'file:///sales.csv', 'Our sales fell.', 'user', evidence_type='file')
        self.assertEqual(names(), ['near'], 'an agent that has read them may quote them')


if __name__ == '__main__':
    unittest.main()
