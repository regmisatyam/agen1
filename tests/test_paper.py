"""The paper: IEEE references, numbered citations, figures and tables, HTML, and source metadata."""
import json
from pathlib import Path
import tempfile
import unittest

from agen1.config import Config
from agen1.figures import line_chart, nice_ticks
from agen1.engine_base import bare_headings, paper_parts, writing_guide
from agen1.strategy import paper_structure
from agen1.paper import (cited_ids, ieee_reference, initials, number_citations, place_artifacts, references, roman, to_html)
from agen1.storage import Journal, Store
from agen1.tools import Tools


class ReferenceTests(unittest.TestCase):
    def test_author_names_become_initials(self):
        self.assertEqual(initials('Yukang Chen'), 'Y. Chen')
        self.assertEqual(initials('Jian-Guang Lou'), 'J.-G. Lou')
        self.assertEqual(initials('Chen, Yukang'), 'Y. Chen')
        self.assertEqual(initials('Ludwig van Beethoven'), 'L. van Beethoven')
        self.assertEqual(initials('Plato'), 'Plato')

    def test_ieee_references_for_each_kind_of_source(self):
        journal = {'title': 'Extending context windows. ', 'provider': 'semantic_scholar', 'authors': ['Yukang Chen', 'Shengju Qian', 'Haotian Tang'],
                   'venue': 'IEEE Trans. Pattern Anal. Mach. Intell.', 'volume': '46', 'issue': '3', 'pages': '120 - 135', 'year': 2024,
                   'doi': 'https://doi.org/10.1109/TPAMI.2024.1', 'url': 'https://www.semanticscholar.org/paper/x'}
        self.assertEqual(ieee_reference(journal), 'Y. Chen, S. Qian, and H. Tang, “Extending context windows,” *IEEE Trans. Pattern Anal. Mach. Intell.*, '
                                                  'vol. 46, no. 3, pp. 120–135, 2024, doi: 10.1109/TPAMI.2024.1.')
        preprint = {'title': 'Can models read 500K tokens?', 'provider': 'arxiv', 'authors': [f'Author Number{i}' for i in range(8)],
                    'venue': '', 'year': 2025, 'arxiv_id': '2501.00001', 'url': 'https://arxiv.org/abs/2501.00001'}
        self.assertEqual(ieee_reference(preprint), 'A. Number0 et al., “Can models read 500K tokens?” arXiv:2501.00001, 2025. '
                                                   '[Online]. Available: https://arxiv.org/abs/2501.00001')
        page = {'title': 'RoPE scaling guide', 'provider': 'brave', 'url': 'https://www.example.org/rope', 'retrieved': '2026-12-04T10:00:00+00:00'}
        self.assertEqual(ieee_reference(page), '“RoPE scaling guide,” example.org. Accessed: Dec. 4, 2026. [Online]. Available: https://www.example.org/rope')
        material = {'title': 'proposal.md', 'provider': 'user', 'material_role': 'proposal'}
        self.assertEqual(ieee_reference(material), '“proposal.md,” user-supplied proposal, unverified.')

    def test_citations_are_numbered_in_order_of_first_use(self):
        sources = {sid: {'title': sid, 'provider': 'brave', 'url': f'https://x.org/{sid}'} for sid in ('Saaaaaaaaaa', 'Sbbbbbbbbbb', 'Scccccccccc')}
        text = 'First [Sbbbbbbbbbb]. Both [Saaaaaaaaaa, Sbbbbbbbbbb][Scccccccccc]. Unknown [Szzzzzzzzzz]. Again [Sbbbbbbbbbb].'
        self.assertEqual(cited_ids(text), ['Sbbbbbbbbbb', 'Saaaaaaaaaa', 'Sbbbbbbbbbb', 'Scccccccccc', 'Szzzzzzzzzz', 'Sbbbbbbbbbb'])
        numbered, order = number_citations(text, sources)
        self.assertEqual(numbered, 'First [1]. Both [2], [1], [3]. Unknown [Szzzzzzzzzz]. Again [1].')
        self.assertEqual(order, {'Sbbbbbbbbbb': 1, 'Saaaaaaaaaa': 2, 'Scccccccccc': 3})
        listing = references(order, sources)
        self.assertLess(listing.index('[1] “Sbbbbbbbbbb,”'), listing.index('[2] “Saaaaaaaaaa,”'))
        self.assertIn('<!-- Sbbbbbbbbbb -->', listing)
        self.assertEqual([roman(n) for n in (1, 4, 9, 14, 40)], ['I', 'IV', 'IX', 'XIV', 'XL'])


class ArtifactTests(unittest.TestCase):
    def test_figures_go_where_the_writer_put_them_and_none_are_lost(self):
        blocks = {'F1': '![Fig. 1. A](figures/a.png)', 'F2': '![Fig. 2. B](figures/b.png)', 'T1': '**Table I.** *C*\n\n| a |\n| --- |\n| 1 |'}
        labels = {'F1': 'Fig. 1', 'F2': 'Fig. 2', 'T1': 'Table I'}
        draft = '# T\n\n## V. Results\nAs [[F2]] shows, it works.\n\n[[F2]]\n\n[[T1]]\n[[T1]]\n[[F9]]\n\n## VI. Discussion\nText.'
        paper = place_artifacts(draft, blocks, labels)
        self.assertIn('As Fig. 2 shows', paper)
        self.assertEqual(paper.count('![Fig. 2.'), 1)
        self.assertEqual(paper.count('**Table I.**'), 1, 'a second marker does not repeat the table')
        self.assertNotIn('[[', paper)
        # Fig. 1 was never placed: it goes before the Discussion.
        self.assertLess(paper.index('![Fig. 1.'), paper.index('## VI. Discussion'))

    def test_chart_ticks_and_svg(self):
        self.assertEqual(nice_ticks(0.42, 0.91), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        self.assertEqual(nice_ticks(3, 3), [2.6, 2.8, 3.0, 3.2, 3.4], 'a flat series gets room around it')
        svg = line_chart([0.5, 0.75, 0.8], title='accuracy <H1>', y_label='accuracy', target=0.9)
        self.assertIn('accuracy &lt;H1&gt;', svg)
        self.assertIn('target 0.9', svg)
        self.assertEqual(svg.count('<circle'), 3)


    def test_a_figure_mentioned_in_a_sentence_follows_its_paragraph(self):
        draft = '# T\n\n## I. Evidence\nRates fell. [[F1]] Fig. 1 shows this.\n\nMore text with [[F1]].\n\n## II. Discussion\nSo.'
        paper = place_artifacts(draft, {'F1': '![Fig. 1. Rates](a.svg)'}, {'F1': 'Fig. 1'})
        self.assertIn('Rates fell. Fig. 1 shows this.\n\n![Fig. 1. Rates](a.svg)\n\nMore text with Fig. 1.', paper)
        self.assertEqual(paper.count('a.svg'), 1)


class HeadingTests(unittest.TestCase):
    def test_instructions_copied_into_headings_are_removed(self):
        """A live run's paper had headings like "## V. Results: Report total time and ns/query with 95% CIs"."""
        structure = paper_structure([{'heading': 'Cost model: the trade-off', 'purpose': 'explain the trade-off'},
                                     {'heading': 'Results', 'purpose': 'Report total time and the crossover'}], True)
        guide = writing_guide(structure)
        self.assertNotRegex(guide, r'(?m)^## .*: ')
        self.assertIn('## II. Cost model – the trade-off\n(To write here, not to copy: explain the trade-off', guide)
        self.assertEqual(sum(map(len, paper_parts(guide))), sum(map(len, paper_parts(structure))))
        # Copied whole, as that model did, the instructions go; a sentence of the writer's own stays.
        copied = '\n\nBody text.\n\n'.join(line for line in structure.splitlines() if line.startswith('## '))
        cleaned = bare_headings(copied, structure)
        self.assertIn('## I. Introduction\n\nBody text.', cleaned)
        self.assertRegex(cleaned, r'(?m)^## III?I?\. Results$')
        self.assertNotRegex(cleaned, r'(?m)^## .*: ')
        self.assertNotIn('crossover', cleaned)
        own = bare_headings('## Abstract: Sorting keys first saved 2% at one million keys.\n\n### A. Setup: timing\n\nText.', structure)
        self.assertEqual(own, '## Abstract\n\nSorting keys first saved 2% at one million keys.\n\n### A. Setup: timing\n\nText.')


class HtmlTests(unittest.TestCase):
    def test_html_is_self_contained_and_escapes_model_text(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / 'run'
            (run / 'figures').mkdir(parents=True)
            (run / 'figures' / 'f.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>')
            (Path(temp) / 'secret.png').write_bytes(b'\x89PNG secret')
            markdown = ('<!-- hidden -->\n# Title\n\n*byline*\n\n## Abstract\nText with <script>alert(1)</script> and **bold** and `code`.\n\n'
                        '![Fig. 1. A chart](figures/f.svg)\n\n*Fig. 1. A chart*\n\n![x](../secret.png)\n\n'
                        '[click](javascript:alert(1)) and [ok](https://example.org/a?b=1&c=2) and https://example.org/raw.\n\n'
                        '| a | b |\n| --- | --- |\n| 1 \\| 2 | <b>3</b> |\n\n- one\n- two\n\n## References\n\n[1] “A,” 2024.\n')
            html = to_html(markdown, run, 'Title & more')
        self.assertIn('<title>Title &amp; more</title>', html)
        self.assertIn('&lt;script&gt;', html)
        self.assertNotIn('<script>', html)
        self.assertIn('<img src="data:image/svg+xml;base64,', html)
        self.assertNotIn('secret', html.split('<style>')[1].split('</style>')[1].replace('../secret.png', ''), 'files outside the run are not embedded')
        self.assertNotIn('href="javascript', html)
        self.assertIn('<a href="https://example.org/a?b=1&amp;c=2">ok</a>', html)
        self.assertIn('<a href="https://example.org/raw">https://example.org/raw</a>.', html)
        self.assertIn('<td>1 | 2</td><td>&lt;b&gt;3&lt;/b&gt;</td>', html)
        self.assertIn('<p class="caption"><em>Fig. 1. A chart</em></p>', html)
        self.assertIn('<div class="references">', html)
        self.assertNotIn('hidden', html)


ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2309.12307v3</id>
    <published>2023-09-21T17:59:48Z</published>
    <title>LongLoRA: Efficient Fine-tuning of
      Long-Context Large Language Models</title>
    <summary>We present LongLoRA, extending Llama2 7B from 4k context to 100k.</summary>
    <author><name>Yukang Chen</name></author>
    <author><name>Shengju Qian</name></author>
    <arxiv:journal_ref>ICLR 2024</arxiv:journal_ref>
  </entry>
</feed>"""


class ArxivHTTP:
    def __init__(self):
        self.urls = []

    async def request(self, url, **kwargs):
        self.urls.append(url)
        return ARXIV_FEED.encode()


class SourceMetadataTests(unittest.IsolatedAsyncioTestCase):
    async def test_arxiv_search_saves_full_text_links_and_reference_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Config('Long context', Path(temp))
            journal = Journal(Path(temp), quiet=True)
            store = Store(Path(temp), config.topic, journal)
            http = ArxivHTTP()
            tools = Tools(config, store, journal, http)
            result = await tools.execute('researcher-1', 'search_arxiv', {'query': 'long context fine-tuning'})
        self.assertIn('export.arxiv.org/api/query', http.urls[0])
        source = result['results'][0]
        self.assertEqual(source['title'], 'LongLoRA: Efficient Fine-tuning of Long-Context Large Language Models')
        self.assertEqual((source['arxiv_id'], source['pdf_url'], source['year']), ('2309.12307', 'https://arxiv.org/pdf/2309.12307', 2023))
        self.assertTrue(source['retrieved'])
        self.assertEqual(ieee_reference(source), 'Y. Chen and S. Qian, “LongLoRA: Efficient Fine-tuning of Long-Context Large Language Models,” '
                                                 '*ICLR 2024*, 2023. [Online]. Available: https://arxiv.org/abs/2309.12307')
        self.assertTrue(result['progress'])


if __name__ == '__main__':
    unittest.main()
