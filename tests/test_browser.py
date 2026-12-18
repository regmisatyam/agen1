"""agen1's own browser: the client, the agents' tools, and, where Electron is installed, the app itself."""
import asyncio
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from agen1.browser import Browser, BrowserError, electron_path, for_run, search_url
from agen1.config import Config
from agen1.network import HTTPError, tool_definitions
from agen1.storage import Journal, Store
from agen1.tools import BROWSER_HELP, BROWSER_TOOLS, TOOL_ARGS, TOOL_HELP, Tools
from tests.browser_site import Site, serve


FAKE = Path(__file__).with_name('fake_electron.py')


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.browser = Browser(electron=FAKE)
        self.addAsyncCleanup(self.browser.close)

    async def test_agents_share_one_browser_and_keep_their_tabs(self):
        first, second = await asyncio.gather(self.browser.request('open', 'a', url='https://example.org/1'), self.browser.request('open', 'b', url='https://example.org/2'))
        self.assertEqual((first['url'], second['url']), ('https://example.org/1', 'https://example.org/2'))
        with self.assertRaisesRegex(BrowserError, 'No page is open'):
            await self.browser.request('click', 'c', element=1)

    async def test_the_browser_never_gets_the_keys_in_the_environment(self):
        with patch.dict(os.environ, {'LOCAL_LLM_API_KEY': 'secret', 'BRAVE_SEARCH_API_KEY': 'secret', 'ELECTRON_RUN_AS_NODE': '1'}):
            environment = (await self.browser.request('ping'))['environment']
        self.assertFalse([name for name in environment if 'KEY' in name or name.startswith('ELECTRON')])

    async def test_a_crash_is_reported_and_the_next_request_starts_it_again(self):
        with self.assertRaisesRegex(BrowserError, 'closed'):
            await self.browser.request('open', 'a', url='https://example.org/crash')
        self.assertEqual((await self.browser.request('open', 'a', url='https://example.org/1'))['status'], 200)
        profile = self.browser.profile
        await self.browser.close()
        self.assertFalse(Path(profile).exists(), 'nothing a page stored is kept')
        with self.assertRaisesRegex(BrowserError, 'closed'):
            await self.browser.request('ping')

    async def test_it_is_used_only_when_wanted_and_installed(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'AGEN1_HOME': folder, 'PATH': '/nowhere', 'DISPLAY': ':0'}):
            os.environ.pop('AGEN1_ELECTRON', None)
            journal = Journal(Path(folder) / 'run', quiet=True)
            self.assertIsNone(for_run(Config('t', Path(folder), browser='auto'), journal))
            self.assertIn('agen1 browser install', (Path(folder) / 'run' / 'events.jsonl').read_text())
            with self.assertRaisesRegex(ValueError, 'agen1 browser install'):
                for_run(Config('t', Path(folder), browser='show'), journal)
            os.environ['AGEN1_ELECTRON'] = str(FAKE)
            found = for_run(Config('t', Path(folder), browser='auto', base_url='http://model.example/v1'), journal)
            self.assertEqual(found.options['blockedHosts'], ['model.example'])
            self.assertIsNone(for_run(Config('t', Path(folder), browser='off'), journal))

    async def test_a_request_right_after_a_crash_starts_it_again(self):
        """The reply stream ends first; the exit status may come later, and the request must not go to the dead one."""
        with self.assertRaisesRegex(BrowserError, 'closed'):
            await self.browser.request('open', 'a', url='https://example.org/crash')
        dead = self.browser.process
        await dead.wait()

        class Unnoticed:
            returncode = None

            def __getattr__(self, name):
                return getattr(dead, name)
        self.browser.process = Unnoticed()
        self.assertEqual((await self.browser.request('open', 'a', url='https://example.org/1'))['status'], 200)

    def test_a_linux_computer_without_a_display_is_told_so(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'AGEN1_ELECTRON': str(FAKE)}), patch('agen1.browser.platform.system', return_value='Linux'):
            for name in ('DISPLAY', 'WAYLAND_DISPLAY'):
                os.environ.pop(name, None)
            journal = Journal(Path(folder) / 'run', quiet=True)
            self.assertIsNone(for_run(Config('t', Path(folder), browser='auto'), journal))
            self.assertIn('xvfb-run', (Path(folder) / 'run' / 'events.jsonl').read_text())
            with self.assertRaisesRegex(ValueError, 'display'):
                for_run(Config('t', Path(folder), browser='show'), journal)
            os.environ['DISPLAY'] = ':99'
            self.assertIsNotNone(for_run(Config('t', Path(folder), browser='auto'), journal))

    def test_the_search_page_can_be_changed(self):
        with patch.dict(os.environ, {'AGEN1_SEARCH_URL': 'https://search.example/?q={query}'}):
            self.assertEqual(search_url(), 'https://search.example/?q={query}')
        with patch.dict(os.environ, {'AGEN1_SEARCH_URL': 'https://search.example/'}), self.assertRaisesRegex(ValueError, 'query'):
            search_url()


class ToolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        config = Config('t', Path(temp.name))
        journal = Journal(config.run_dir, quiet=True)
        self.store = Store(config.run_dir, 't', journal)
        self.tools = Tools(config, self.store, journal, AsyncMock())
        self.tools.browser = Browser(electron=FAKE)
        self.addAsyncCleanup(self.tools.close)

    async def test_a_page_becomes_a_source_with_numbered_elements(self):
        page = await self.tools.execute('r1', 'browse', {'url': 'example.org/a'})
        self.assertIn('13 cells per gram', page['text'])
        self.assertEqual(page['elements'], ['[1] link: Next (/b)'])
        self.assertEqual(self.store.state['sources'][page['source_id']]['evidence_type'], 'page_text')
        followed = await self.tools.execute('r1', 'click', {'element': '[1]'})
        self.assertEqual((followed['url'], followed['text']), ('https://example.org/b', 'click {"element": 1}'))
        typed = await self.tools.execute('r1', 'type_text', {'element': 1, 'text': 'cells'})
        self.assertIn('"submit": true', typed['text'])

    async def test_scrolling_on_is_not_the_same_place_but_the_text_is_not_repeated(self):
        await self.tools.execute('r1', 'browse', {'url': 'https://example.org/a'})
        before = self.tools.tabs['r1']
        page = await self.tools.execute('r1', 'scroll', {'direction': 'down'})
        self.assertNotEqual(self.tools.tabs['r1'], before)
        self.assertEqual((page['text'], page['progress']), ('(the text is the same as before)', False))
        with self.assertRaisesRegex(ValueError, 'up, down, top, or bottom'):
            await self.tools.execute('r1', 'scroll', {'direction': 'sideways'})

    async def test_a_site_that_turns_agents_away_is_left_alone(self):
        for url in ('https://robot.example/a', 'https://refused.example/a'):
            with self.subTest(url=url):
                with self.assertRaisesRegex(ValueError, 'does not get past'):
                    await self.tools.execute('r1', 'browse', {'url': url})
                with patch.object(self.tools.browser, 'request', AsyncMock(side_effect=AssertionError('opened again'))), self.assertRaisesRegex(ValueError, 'does not open it again'):
                    await self.tools.execute('r1', 'browse', {'url': url})
        self.assertEqual(self.store.state['sources'], {}, 'a bot check is not evidence')

    async def test_a_refused_request_is_not_repeated_with_the_browser(self):
        self.tools.http.request.side_effect = HTTPError('HTTP 403 from paper.example', False)
        with self.assertRaises(HTTPError):
            await self.tools.execute('r1', 'fetch_page', {'url': 'https://paper.example/a'})
        with self.assertRaisesRegex(ValueError, 'HTTP 403'):
            await self.tools.execute('r1', 'browse', {'url': 'https://paper.example/a'})

    async def test_a_site_that_refused_twice_is_not_asked_again(self):
        """One live run asked the same site seven times for pages it had refused."""
        self.tools.http.request.side_effect = HTTPError('HTTP 403 from paper.example', False)
        for page in 'ab':
            with self.assertRaises(HTTPError):
                await self.tools.execute('r1', 'fetch_page', {'url': f'https://paper.example/{page}'})
        asked = self.tools.http.request.await_count
        with self.assertRaisesRegex(ValueError, 'turned an automated visit away earlier'):
            await self.tools.execute('r1', 'fetch_page', {'url': 'https://paper.example/c'})
        self.assertEqual(self.tools.http.request.await_count, asked)

    async def test_links_to_a_site_that_refused_are_not_followed(self):
        await self.tools.execute('r1', 'browse', {'url': 'https://start.example/a'})
        self.tools.refusals['example.org'] = 'HTTP 403'
        with patch.object(self.tools.browser, 'request', AsyncMock(side_effect=AssertionError('opened again'))), self.assertRaisesRegex(ValueError, 'does not open it again'):
            await self.tools.execute('r1', 'click', {'element': 1})

    async def test_a_page_that_needs_javascript_is_read_in_the_browser(self):
        self.tools.http.request.return_value = b'<html><body><div id="root"></div><script src="app.js"></script><noscript>Please enable JavaScript</noscript></body></html>'
        page = await self.tools.execute('r1', 'fetch_page', {'url': 'https://scripted.example/a'})
        self.assertIn('0.91 over 5 seeds', page['text'])
        self.tools.http.request.return_value = b'<html><body>Just a moment... verify you are human. Enable JavaScript.</body></html>'
        with self.assertRaisesRegex(ValueError, 'bot check'):
            await self.tools.execute('r1', 'fetch_page', {'url': 'https://scripted2.example/a'})

    async def test_files_and_missing_pages(self):
        archive = await self.tools.execute('r1', 'browse', {'url': 'https://example.org/data.zip'})
        self.assertIn('application/zip', archive['message'])
        with patch.object(self.tools, 'fetch_page', AsyncMock(return_value={'source_id': 'S1'})) as fetch:
            await self.tools.execute('r1', 'browse', {'url': 'https://example.org/paper.pdf'})
        fetch.assert_awaited_once_with('https://example.org/paper.pdf')
        with self.assertRaisesRegex(ValueError, 'HTTP 404'):
            await self.tools.execute('r1', 'browse', {'url': 'https://example.org/missing'})

    async def test_search_without_a_key_uses_the_browser_and_respects_a_bot_check(self):
        with patch.dict(os.environ):
            os.environ.pop('BRAVE_SEARCH_API_KEY', None)
            found = await self.tools.execute('r1', 'search_web', {'query': 'cells'})
            self.assertEqual([s['url'] for s in found['results']], ['https://example.org/cells'])
            self.tools.last_web_call = 0
            with self.assertRaisesRegex(ValueError, 'asked for a human'):
                await self.tools.execute('r1', 'search_web', {'query': 'robot'})
            with self.assertRaisesRegex(ValueError, 'paused'):
                await self.tools.execute('r1', 'search_web', {'query': 'cells'})

    async def test_agents_hear_of_the_browser_only_when_there_is_one(self):
        offered = lambda text: [d['function']['name'] for d in tool_definitions(TOOL_ARGS, [{'role': 'system', 'content': text}])]
        self.assertFalse(set(BROWSER_TOOLS) & set(offered(TOOL_HELP)))
        self.assertLessEqual(set(BROWSER_TOOLS), set(offered(TOOL_HELP + BROWSER_HELP)))
        self.tools.browser = None
        with self.assertRaisesRegex(ValueError, 'not available'):
            await self.tools.execute('r1', 'browse', {'url': 'https://example.org'})


@unittest.skipUnless(electron_path() or os.getenv('AGEN1_TEST_ALL'), 'Electron is not installed (agen1 browser install)')
class ElectronTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        server, self.site = serve()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        Site.posted.clear()
        self.browser = Browser(allow_local=True, search=self.site + '/results?q={query}')
        self.addAsyncCleanup(self.browser.close)

    async def open(self, path):
        return await self.browser.request('open', 'r1', url=self.site + path)

    async def test_reading_following_and_going_back(self):
        page = await self.open('/')
        self.assertIn('how they bend under load', page['text'])
        self.assertNotIn('HIDDEN', page['text'])
        self.assertIn('42 trials', (await self.browser.request('click', 'r1', element=1))['text'])
        self.assertEqual((await self.browser.request('back', 'r1'))['title'], 'Field notes')
        self.assertIn('42 trials', (await self.browser.request('click', 'r1', element=2))['text'], 'a new window opens in the same tab')
        self.assertIn('0.91 over 5 seeds', (await self.open('/scripted'))['text'])
        self.assertEqual((await self.open('/paper.pdf'))['type'], 'application/pdf')

    async def test_searching(self):
        await self.open('/form')
        self.assertIn('Results for bent cells', (await self.browser.request('type', 'r1', element=1, text='bent cells', submit=True))['text'])
        found = await self.browser.request('search', 'search', query='membranes')
        self.assertEqual([r['url'] for r in found['results']], ['https://example.org/membranes', 'https://example.net/cells'])

    async def test_agents_do_not_sign_in_post_or_pass_bot_checks(self):
        numbers = {e['text']: e['n'] for e in (await self.open('/form'))['elements']}
        for op, args, problem in (('click', {'element': numbers['Sign in']}, 'never signs in'), ('type', {'element': numbers['Password'], 'text': 'x'}, 'never fills in passwords'),
                                  ('click', {'element': numbers['Send comment']}, 'only reads')):
            with self.subTest(op=op, problem=problem), self.assertRaisesRegex(BrowserError, problem):
                await self.browser.request(op, 'r1', **args)
        self.assertEqual(Site.posted, [])
        self.assertTrue((await self.open('/robot'))['blocked'])
        with self.assertRaisesRegex(BrowserError, 'does not get past'):
            await self.browser.request('click', 'r1', element=1)
        self.assertTrue((await self.open('/refused'))['blocked'])

    async def test_private_addresses_are_not_opened(self):
        browser = Browser(blocked_hosts=['model.example'])
        self.addAsyncCleanup(browser.close)
        for url in (self.site, 'http://localhost/', 'http://2130706433/', 'http://[::ffff:127.0.0.1]/', 'http://192.168.1.1/', 'http://router/', 'http://model.example/', 'file:///etc/hosts'):
            with self.subTest(url=url), self.assertRaisesRegex(BrowserError, 'private network|own services|full http'):
                await browser.request('open', 'r1', url=url)


if __name__ == '__main__':
    unittest.main()
