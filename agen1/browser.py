"""agen1's own browser: an Electron app (browser_app/) that its agents search and read the web with.

It renders pages that need JavaScript, follows links, and uses a site's own search. Every agent has
its own tab. It is a guest everywhere: its own empty profile, no sign-ins, no forms that change
anything, no downloads, no private addresses, its true name in the user agent, and it stops at
pages that ask for a human. Electron is not bundled; `agen1 browser install` fetches it."""
import asyncio
import contextlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from urllib.parse import urlsplit


APP = Path(__file__).with_name("browser_app")
# The version the app was tested with. Electron's installer checks the download's checksum.
ELECTRON = "45.8.1"
INSTALL_HINT = "agen1 browser install"
MODES = ("auto", "show", "off")
SEARCH_URL = "https://duckduckgo.com/?q={query}"
START_TIMEOUT = 40
# Longer than any one request takes in main.js: loading, settling, and waiting for a turn.
REQUEST_TIMEOUT = 75
# The browser shows pages strangers wrote, so it starts without the API keys in the environment.
PASSED_ON = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "TZ", "DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR", "XDG_SESSION_TYPE",
             "DBUS_SESSION_BUS_ADDRESS", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")


class BrowserError(RuntimeError):
    """The browser could not do what was asked; the message says why, for the agent."""


def home():
    return Path(os.getenv("AGEN1_HOME") or Path.home() / ".agen1").expanduser() / "browser"


def electron_path():
    """The Electron program: AGEN1_ELECTRON, the one agen1 installed, or one on PATH. None when there is none."""
    if chosen := os.getenv("AGEN1_ELECTRON"):
        path = Path(chosen).expanduser()
        return path if path.is_file() else None
    package = home() / "node_modules" / "electron"
    with contextlib.suppress(OSError):
        path = package / "dist" / (package / "path.txt").read_text(encoding="utf-8").strip()
        if path.is_file():
            return path
    found = shutil.which("electron")
    return Path(found) if found else None


def no_display():
    """Why the browser cannot start here although it is installed, or "". On Linux even a hidden window needs a display."""
    if platform.system() == "Linux" and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        return "it needs a display, and this computer has none; on a server, install xvfb and start agen1 with: xvfb-run --auto-servernum agen1 ..."
    return ""


def search_url():
    """The search page, with {query} where the words go (AGEN1_SEARCH_URL)."""
    value = os.getenv("AGEN1_SEARCH_URL") or SEARCH_URL
    if "{query}" not in value or not value.startswith(("http://", "https://")):
        raise ValueError("AGEN1_SEARCH_URL must be an http(s) address with {query} where the search words go")
    return value


async def install(show=print):
    """Install Electron into AGEN1_HOME/browser with npm. Returns the program's path."""
    npm, node = shutil.which("npm"), shutil.which("node")
    if not npm or not node:
        raise ValueError("Installing the browser needs Node.js with npm (https://nodejs.org). Or set AGEN1_ELECTRON to an Electron program you already have")
    folder = home()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "package.json").write_text(json.dumps({"name": "agen1-browser-runtime", "private": True, "dependencies": {"electron": ELECTRON}}, indent=2), encoding="utf-8")
    show(f"Installing Electron {ELECTRON} into {folder} ...")
    steps = [[npm, "install", "--no-audit", "--no-fund", "--loglevel=error"]]
    for command in steps:
        process = await asyncio.create_subprocess_exec(*command, cwd=folder)
        if await process.wait():
            raise ValueError("npm could not install Electron; its message is above")
    if electron_path() is None:
        # Recent versions download the program on first use instead of while installing.
        process = await asyncio.create_subprocess_exec(node, str(folder / "node_modules" / "electron" / "install.js"), cwd=folder)
        await process.wait()
    path = electron_path()
    if path is None:
        raise ValueError(f"Electron was installed in {folder}, but its program is missing; delete that folder and try again")
    return path


class Browser:
    """A running browser, started at the first request. Requests of different agents run side by side."""

    def __init__(self, show=False, *, electron=None, allow_local=False, blocked_hosts=(), home_page="", search=None):
        self.electron = electron or electron_path()
        self.options = {"show": show, "allowLocal": allow_local, "blockedHosts": [h for h in blocked_hosts if h], "home": home_page, "search": search or search_url()}
        self.process, self.reader, self.profile = None, None, None
        self.waiting, self.last_id = {}, 0
        self.starting = asyncio.Lock()
        self.ready = None
        self.closed = False

    @property
    def available(self):
        return self.electron is not None and not self.closed

    async def start(self):
        async with self.starting:
            # The reader ends when the browser dies, which can be noticed before its exit is.
            if self.process and self.process.returncode is None and not self.reader.done():
                return
            if self.closed:
                raise BrowserError("The browser is closed")
            if not self.electron:
                raise BrowserError(f"agen1's browser is not installed ({INSTALL_HINT})")
            if self.process:
                await self.stop()
            self.clean_profile()
            # A new profile each time: nothing a page stores outlives the run.
            self.profile = tempfile.mkdtemp(prefix="agen1-browser-")
            env = {name: os.environ[name] for name in PASSED_ON if name in os.environ}
            env["AGEN1_BROWSER_OPTIONS"] = json.dumps({**self.options, "profile": self.profile})
            self.ready = asyncio.get_running_loop().create_future()
            command = [sys.executable, str(self.electron)] if str(self.electron).endswith(".py") else [str(self.electron)]
            self.process = await asyncio.create_subprocess_exec(*command, str(APP), env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                                stderr=asyncio.subprocess.DEVNULL, limit=16_000_000, start_new_session=True)
            self.reader = asyncio.create_task(self.read())
            try:
                await asyncio.wait_for(asyncio.shield(self.ready), START_TIMEOUT)
            except (TimeoutError, BrowserError) as error:
                await self.stop()
                raise BrowserError(f"agen1's browser did not start: {no_display() or error or 'no answer'}") from None

    async def read(self):
        """Hand each reply to the request it belongs to."""
        process = self.process
        while True:
            try:
                line = await process.stdout.readline()
            except ValueError:
                continue
            if not line:
                break
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if not isinstance(message, dict):
                continue
            if message.get("ready") and not self.ready.done():
                self.ready.set_result(True)
            future = self.waiting.pop(message.get("id"), None)
            if future and not future.done():
                if message.get("ok"):
                    future.set_result(message.get("result") or {})
                else:
                    future.set_exception(BrowserError(str(message.get("error") or "unknown error")[:500]))
        gone = BrowserError("The browser closed")
        for future in [self.ready, *self.waiting.values()]:
            if not future.done():
                future.set_exception(gone)
                # Nobody may be waiting for it any more.
                future.exception()
        self.waiting.clear()

    async def request(self, op, tab="agen1", **args):
        for attempt in range(2):
            await self.start()
            self.last_id += 1
            number, future = self.last_id, asyncio.get_running_loop().create_future()
            self.waiting[number] = future
            try:
                self.process.stdin.write((json.dumps({"id": number, "op": op, "tab": tab, "args": args}) + "\n").encode())
                await self.process.stdin.drain()
                return await asyncio.wait_for(future, REQUEST_TIMEOUT)
            except TimeoutError:
                # A page that hangs takes its own tab with it, not the browser.
                with contextlib.suppress(OSError):
                    self.process.stdin.write((json.dumps({"id": 0, "op": "close", "tab": tab}) + "\n").encode())
                raise BrowserError(f"The page did not answer within {REQUEST_TIMEOUT}s; its tab was closed") from None
            except OSError:
                # The browser died before it got the request: start it once more.
                if attempt:
                    raise BrowserError("The browser keeps closing") from None
            finally:
                self.waiting.pop(number, None)

    async def stop(self):
        process, self.process = self.process, None
        if process and process.returncode is None:
            with contextlib.suppress(OSError, RuntimeError):
                process.stdin.write(b'{"op":"quit"}\n')
                process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 5)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, 9)
                await process.wait()
        if self.reader:
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
            self.reader = None
        self.clean_profile()

    def clean_profile(self):
        if self.profile:
            shutil.rmtree(self.profile, ignore_errors=True)
            self.profile = None

    async def close(self):
        self.closed = True
        await self.stop()

    async def wait(self):
        """Until the user closes the window."""
        if self.process:
            await self.process.wait()


def for_run(config, journal):
    """The browser a run's agents share, or None. Nothing starts before an agent uses it."""
    if config.browser == "off" or config.demo:
        return None
    if electron_path() is None:
        if config.browser == "show":
            raise ValueError(f"--browser show needs agen1's browser. Install it with: {INSTALL_HINT}")
        journal.event("coordinator", "browser", f"agen1's browser is not installed: pages are read without JavaScript ({INSTALL_HINT})")
        return None
    if reason := no_display():
        if config.browser == "show":
            raise ValueError(f"--browser show cannot open a window: {reason}")
        journal.event("coordinator", "browser", f"agen1's browser cannot start, so pages are read without JavaScript: {reason}")
        return None
    journal.event("coordinator", "browser", "Agents may search and read the web in agen1's own browser" + ("; its window opens when they first use it" if config.browser == "show" else ""))
    return Browser(show=config.browser == "show", blocked_hosts=[urlsplit(config.base_url).hostname])


async def command(args):
    """`agen1 browser`: open the browser for the user, or install Electron for it."""
    if args.page == "install":
        path = await install()
        if reason := no_display():
            print(f"agen1's browser is installed, but it cannot start here: {reason}")
            return 0
        browser = Browser(electron=path)
        try:
            version = await browser.request("ping")
        finally:
            await browser.close()
        print(f"agen1's browser is ready: Electron {version['electron']}, Chromium {version['chrome']}")
        return 0
    if electron_path() is None:
        raise ValueError(f"agen1's browser is not installed yet. Install it with: {INSTALL_HINT}")
    browser = Browser(show=True, home_page=args.page or "")
    try:
        await browser.start()
        print("agen1's browser is open; close its window to return here.")
        await browser.wait()
    finally:
        await browser.close()
    return 0
