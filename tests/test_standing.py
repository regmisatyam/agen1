"""Which kind of source a finding rests on, and what happens when it is only blogs and forums."""
import unittest

from agen1 import standing
from tests.test_build import Fixture
from tests.test_decisions import Planner, study


class KindTests(unittest.TestCase):
    def test_kinds(self):
        for url, expected in {
                'https://arxiv.org/abs/2401.00001': 'preprint', 'https://doi.org/10.48550/arXiv.2401.1': 'preprint', 'https://doi.org/10.1038/s41586-020-1': 'published paper',
                'https://www.biorxiv.org/content/10.1101/2020.01.01v2': 'preprint', 'https://link.springer.com/article/10.1007/x': 'published paper', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC1': 'published paper',
                'https://docs.python.org/3/faq/programming.html': 'official documentation', 'https://peps.python.org/pep-0008/': 'official documentation', 'https://pyperf.readthedocs.io/en/latest/': 'official documentation',
                'https://docs.github.com/en': 'official documentation', 'https://discuss.python.org/t/1': 'forum', 'https://stackoverflow.com/q/1': 'forum', 'https://codereview.stackexchange.com/q/1': 'forum',
                'https://github.com/python/cpython': 'source code or model page', 'https://someone.github.io/post': 'website', 'https://dev.to/a/b': 'website', 'https://medium.com/@a/b': 'website',
                'https://blog.python.org/x': 'website', 'https://en.wikipedia.org/wiki/X': 'encyclopedia', 'https://www.cdc.gov/flu': 'public institution', 'https://www.cs.cmu.edu/~x': 'public institution',
                'https://example.com': 'website', '': 'website'}.items():
            with self.subTest(url=url):
                self.assertEqual(standing.kind({'url': url, 'provider': 'web'}), expected)
        self.assertEqual(standing.kind({'url': 'https://www.semanticscholar.org/paper/1', 'provider': 'semantic_scholar'}), 'published paper')
        self.assertEqual(standing.kind({'url': 'materials/S1.txt', 'provider': 'user'}), 'supplied material')

    def test_one_strong_source_is_enough(self):
        sources = {'a': {'url': 'https://stackoverflow.com/q/1'}, 'b': {'url': 'https://dev.to/x'}, 'c': {'url': 'https://docs.python.org/3'}}
        self.assertEqual(standing.weak_kinds(['a', 'b'], sources), ['forum', 'website'])
        self.assertEqual(standing.weak_kinds(['a', 'c'], sources), [])
        self.assertEqual(standing.counted(sources.values()), '1 page of official documentation, 1 forum post and 1 other website')


class ResearchTests(Fixture):
    async def test_a_researcher_with_only_blogs_is_asked_once_for_something_stronger(self):
        engine = self.engine(Planner([study()]), build=False, seconds=3600)
        forum, _ = engine.store.source('An answer', 'https://stackoverflow.com/q/1', 'join is faster from 10 parts', 'web', evidence_type='page_text')
        docs, _ = engine.store.source('The docs', 'https://docs.python.org/3/faq/', 'use str.join for many strings', 'web', evidence_type='page_text')
        state = self.worker(engine)
        history = []
        await engine.perform(state, {'tool': 'note', 'args': {'text': 'join is faster from 10 parts', 'citations': [forum]}}, history)
        self.assertIn('rests only on a forum', history[-1]['content'])
        self.assertEqual(engine.store.evidence()['notes'][-1]['rests_only_on'], ['forum'])
        await engine.perform(state, {'tool': 'finish', 'args': {}}, history)
        self.assertIn('1 of your 1 findings rest only on blogs', history[-1]['content'])
        self.assertEqual(state.stopped, '')
        await engine.perform(state, {'tool': 'note', 'args': {'text': 'The documentation recommends str.join.', 'citations': [docs]}}, history)
        self.assertNotIn('rests only', history[-1]['content'])
        await engine.perform(state, {'tool': 'finish', 'args': {'reason': 'done'}}, history)
        self.assertEqual(state.stopped, 'done')
        # The paper says what it rests on.
        self.assertIn('**Sources cited:** 1 page of official documentation and 1 forum', engine.appendix([forum, docs]))

    async def test_a_researcher_that_saved_nothing_is_asked_once_for_its_findings(self):
        engine = self.engine(Planner([study()]), build=False, seconds=3600)
        state, history = self.worker(engine), []
        await engine.perform(state, {'tool': 'finish', 'args': {}}, history)
        self.assertIn('you saved no finding', history[-1]['content'])
        self.assertEqual(state.stopped, '')
        await engine.perform(state, {'tool': 'finish', 'args': {'reason': 'no source mentions it'}}, history)
        self.assertEqual(state.stopped, 'no source mentions it')

    def worker(self, engine):
        from agen1.engine_base import Worker
        return Worker('researcher-9', 'find out')


if __name__ == '__main__':
    unittest.main()
