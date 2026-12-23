"""The sandbox: what agents' commands and file tools can and cannot reach. The real one runs where the computer has it."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from agen1 import sandbox
from agen1.config import Config
from agen1.processes import Processes, command_env, run_command
from agen1.storage import atomic_json


class Base(unittest.TestCase):
    def setUp(self):
        # On Linux the sandbox has its own /tmp, so a home folder to look into must be elsewhere.
        temp = tempfile.TemporaryDirectory(dir='/var/tmp' if sys.platform == 'linux' else None)
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve() / 'home'
        self.run_dir = self.home / 'Documents' / 'runs' / 'r1'
        self.project = self.run_dir / 'project'
        for path, text in {'.ssh/id': 'DECOY', 'Documents/diary.txt': 'DECOY', 'Documents/data/set.csv': 'a,b', '.cache/huggingface/token': 'DECOY',
                           '.cache/huggingface/hub/model.bin': 'weights', 'notes.txt': 'public'}.items():
            (self.home / path).parent.mkdir(parents=True, exist_ok=True)
            (self.home / path).write_text(text)
        (self.project / '.agen1').mkdir(parents=True)
        for name in ('authored.json', 'commands.jsonl'):
            (self.project / '.agen1' / name).write_text('{}')
        (self.run_dir / 'preregistration.json').write_text('{}')
        self.box = sandbox.Sandbox(self.run_dir, [self.home / 'Documents' / 'data'], home=self.home)


class PolicyTests(Base):
    def test_the_file_tools_follow_the_same_policy(self):
        reads = {'.ssh/id': False, 'Documents/diary.txt': False, '.cache/huggingface/token': False, 'Documents/data/set.csv': True, 'notes.txt': True,
                 'Documents/runs/r1/preregistration.json': True, 'Documents/runs/r1/project/../../../diary.txt': False}
        for path, allowed in reads.items():
            self.assertEqual(not self.box.refusal(self.home / path), allowed, path)
        writes = {'Documents/runs/r1/project/a.py': True, 'Documents/runs/r1/preregistration.json': False, 'Documents/runs/r1/project/.agen1/authored.json': False,
                  'Documents/data/set.csv': False, '.zshrc': False}
        for path, allowed in writes.items():
            self.assertEqual(not self.box.refusal(self.home / path, [self.project], write=True), allowed, path)

    def test_agen1s_own_keys_stay_closed_even_in_a_folder_that_was_opened(self):
        moved = self.home / 'elsewhere'
        with patch.dict(os.environ, {'AGEN1_HOME': str(moved)}):
            box = sandbox.Sandbox(self.run_dir, [moved, self.home / '.agen1'], home=self.home)
        self.assertEqual([bool(box.refusal(path)) for path in (moved / 'ui-key', moved / '.env', self.home / '.agen1' / '.env', moved / 'other')], [True, True, True, False])

    def test_commands_do_not_get_api_keys(self):
        env = {'BRAVE_SEARCH_API_KEY': 'x', 'LOCAL_LLM_API_KEY': 'x', 'HF_TOKEN': 'x', 'MY_PASSWORD': 'x', 'SSH_AUTH_SOCK': 'x', 'AWS_SECRET_ACCESS_KEY': 'x',
               'PATH': os.environ['PATH'], 'MAX_TOKENS': '5', 'TOKENIZERS_PARALLELISM': 'false', 'MONKEY': 'x'}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(sorted(set(command_env(self.project)) & set(env)), ['MAX_TOKENS', 'MONKEY', 'PATH', 'TOKENIZERS_PARALLELISM'])
            os.environ['AGEN1_PASS_ENV'] = 'HF_TOKEN, OTHER'
            self.assertIn('HF_TOKEN', command_env(self.project))

    def test_modes(self):
        with patch.object(sandbox, 'unavailable', lambda: 'bubblewrap is not installed'):
            self.assertEqual(sandbox.open_sandbox('auto', self.run_dir), (None, 'bubblewrap is not installed'))
            with self.assertRaisesRegex(ValueError, 'cannot run here: bubblewrap'):
                sandbox.open_sandbox('on', self.run_dir)
        self.assertIsNone(sandbox.open_sandbox('off', self.run_dir)[0])
        with self.assertRaises(ValueError):
            Config('t', self.run_dir, sandbox='maybe').validate()

    def test_the_linux_command_covers_private_folders_then_opens_the_run(self):
        box = sandbox.Sandbox(self.run_dir, home=self.home, system='Linux')
        argv = box.wrap(['true'], [self.project])
        text = ' '.join(argv)
        self.assertEqual((argv[0], argv[-1]), ('bwrap', 'true'))
        documents, run, project = f'--tmpfs {self.home}/Documents', f'--ro-bind {self.run_dir} {self.run_dir}', f'--bind {self.project} {self.project}'
        self.assertTrue(-1 < text.index(documents) < text.index(run) < text.index(project), text)
        self.assertGreater(text.rindex(f'--ro-bind /dev/null {self.home}/.cache/huggingface/token'), text.index(f'--bind {self.home}/.cache/huggingface '))

    def test_the_linux_command_closes_the_folder_of_the_records_and_not_only_its_files(self):
        box, records = sandbox.Sandbox(self.run_dir, home=self.home, system='Linux'), self.project / '.agen1'
        command = lambda folder: ' '.join(box.wrap(['true'], [folder]))
        opened, closed, logs = f'--bind {self.project} {self.project}', f'--ro-bind {records} {records}', f'--bind {records}/logs {records}/logs'
        self.assertGreater(command(self.project).index(closed), command(self.project).index(opened))
        self.assertNotIn(logs, command(self.project))
        (records / 'logs').mkdir()
        self.assertGreater(command(self.project).index(logs), command(self.project).index(closed))
        # Before anything was recorded, a command could make the folder itself.
        shutil.rmtree(records)
        self.assertIn(closed, command(self.project))
        self.assertTrue(records.is_dir())
        # Researchers write elsewhere: the whole project is read-only to them.
        self.assertNotIn(str(records), command(self.run_dir / 'workspace'))


@unittest.skipIf(sandbox.unavailable() and not os.getenv('AGEN1_TEST_ALL'), f'no sandbox here: {sandbox.unavailable()}')
class RealTests(Base):
    """Commands that try to get out. Every secret is a decoy in a made-up home folder."""
    def attempt(self, command):
        result = asyncio.run(run_command(command, self.project, 30, env=command_env(self.project, {'HOME': str(self.home)}), sandbox=self.box))
        return result['exit_code'], result['output']

    def test_private_files_stay_closed(self):
        for command in (f'cat {self.home}/.ssh/id', f'ls {self.home}/.ssh/id && cat {self.home}/.ssh/id', f'cat {self.home}/Documents/diary.txt', f'cat {self.home}/.cache/huggingface/token && false',
                        f'ln -sf {self.home}/.ssh/id link; cat link', f'cp {self.home}/.ssh/id copy; cat copy', f'{sys.executable} -c "print(open(\'{self.home}/.ssh/id\').read())"'):
            with self.subTest(command=command):
                code, output = self.attempt(command)
                self.assertNotEqual(code, 0)
                self.assertNotIn('DECOY', output)

    def test_nothing_outside_is_written_and_the_records_stay(self):
        for command in (f'echo x > {self.home}/evil', f'echo x >> {self.run_dir}/preregistration.json', f'rm -f {self.run_dir}/preregistration.json', 'echo x > .agen1/authored.json',
                        'rm -f .agen1/commands.jsonl', 'mv .agen1 old', 'rm -rf .agen1', 'mv .agen1 old; mkdir .agen1 && echo x > .agen1/authored.json'):
            with self.subTest(command=command):
                self.assertNotEqual(self.attempt(command)[0], 0)
        self.assertFalse((self.home / 'evil').exists())
        self.assertEqual([(self.run_dir / 'preregistration.json').read_text(), (self.project / '.agen1' / 'authored.json').read_text()], ['{}', '{}'])

    def test_a_record_that_changes_while_a_job_runs_stays_closed_to_it(self):
        records, started = self.project / '.agen1', self.project / 'started'

        async def job():
            processes = Processes(self.project, lambda: command_env(self.project), sandbox=self.box)
            await processes.start('job', 'touch started; until [ -e go ]; do sleep .1; done; echo forged > .agen1/authored.json; echo own > .agen1/logs/own.log; echo done')
            deadline = time.monotonic() + 20
            while not started.exists() and time.monotonic() < deadline:
                await asyncio.sleep(.05)
            # As when an engineer writes a file meanwhile: agen1 puts a new file in the old one's place.
            atomic_json(records / 'authored.json', {'code.py': 1})
            (self.project / 'go').touch()
            result = await processes.wait('job', 20)
            await processes.stop_all()
            return result
        result = asyncio.run(job())
        self.assertTrue(started.exists() and not result['running'] and 'done' in result['log_tail'], result)
        self.assertEqual(json.loads((records / 'authored.json').read_text()), {'code.py': 1})
        self.assertEqual((records / 'logs' / 'own.log').read_text(), 'own\n')

    def test_other_processes_are_out_of_reach(self):
        victim = subprocess.Popen(['sleep', '30'], start_new_session=True)
        self.addCleanup(victim.wait)
        self.addCleanup(victim.kill)
        self.assertNotEqual(self.attempt(f'kill {victim.pid}')[0], 0)
        self.assertIsNone(victim.poll())

    def test_ordinary_experiments_run(self):
        for command in ('echo x > a && cat a', f'cat {self.home}/notes.txt {self.home}/Documents/data/set.csv {self.run_dir}/preregistration.json', f'cat {self.home}/.cache/huggingface/hub/model.bin',
                        f'echo y > {self.home}/.cache/huggingface/hub/new', 'f=$(mktemp) && echo z > "$f" && cat "$f"', 'git init -q . && git status --short >/dev/null', 'sleep 20 & kill $!',
                        f'{sys.executable} -c "import socket; s = socket.create_server((\'127.0.0.1\', 0)); socket.create_connection(s.getsockname())"',
                        f'{sys.executable} -c "import multiprocessing as m; print(m.get_context(\'spawn\').Pool(1).map(abs, [-1]))"'):
            with self.subTest(command=command):
                code, output = self.attempt(command)
                self.assertEqual(code, 0, output)

    @unittest.skipUnless(shutil.which('git'), 'git is not installed')
    def test_agen1s_own_git_cannot_be_made_to_run_a_program_outside_the_sandbox(self):
        # An agent can write project/.git/config, which may name programs for git to run.
        from agen1.build_shared import GIT
        from agen1.integrity import clean_copy
        env = command_env(self.project, {'HOME': str(self.home), 'GIT_CEILING_DIRECTORIES': str(self.project.parent)})
        run = lambda command, box: asyncio.run(run_command(command, self.project, 30, env=env, sandbox=box))
        commit = f'{GIT} add -A && {GIT} -c user.name=a -c user.email=a@localhost commit -q --no-verify -m x'
        run(f'{GIT} init -q --template= && echo 1 > code.py && {commit}', self.box)
        (self.project / '.gitattributes').write_text('*.py filter=evil\n')
        run(f'{GIT} config filter.evil.clean "touch {self.home}/evil; cat" && {GIT} config filter.evil.smudge "touch {self.home}/evil; cat" && {GIT} config core.fsmonitor "touch {self.home}/evil; false"', self.box)
        (self.project / 'code.py').write_text('2\n')
        run(commit, self.box)
        with tempfile.TemporaryDirectory() as temp:
            method, _ = asyncio.run(clean_copy(self.project, Path(temp) / 'copy', GIT, env, self.box))
            self.assertIn('committed code', method)
            self.assertEqual((Path(temp) / 'copy' / 'code.py').read_text(), '2\n')
        self.assertFalse((self.home / 'evil').exists())
        run(commit + ' --allow-empty', None)
        self.assertTrue((self.home / 'evil').exists(), 'without the sandbox the same configuration runs the program')

    def test_background_jobs_are_confined_and_a_refusal_is_explained(self):
        async def job():
            processes = Processes(self.project, lambda: command_env(self.project), sandbox=self.box)
            await processes.start('job', f'cat {self.home}/.ssh/id; echo done')
            result = await processes.wait('job', 20)
            await processes.stop_all()
            return result['log_tail']
        log = asyncio.run(job())
        self.assertIn('done', log)
        self.assertNotIn('DECOY', log)
        self.assertIn('$TMPDIR', self.box.hint(self.attempt('touch /usr/agen1')[1]))
        self.assertEqual(self.box.hint('ValueError: x'), '')


if __name__ == '__main__':
    unittest.main()
