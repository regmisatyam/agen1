"""Commands and background processes for the build phase.

The limits on what they may reach come from sandbox.py; without a sandbox, commands run with the OS
user's permissions, and the working directory is only a convenience. API keys never reach them."""
import asyncio
import atexit
import contextlib
from functools import lru_cache
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import sys
import time

from .sandbox import without_secrets


NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
OMITTED = "\n...[{} bytes of output omitted]...\n"


@lru_cache(maxsize=1)
def python_shim():
    """A directory with a `python` command, for computers that only have python3. Most benchmarks
    agents write say `python`; there, every one of them failed at once. It is the Python agen1 runs
    in: that is what `python` meant when agen1 was started from its activated virtualenv."""
    folder = Path(tempfile.mkdtemp(prefix="agen1-bin-"))
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    script = folder / "python"
    script.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable or "python3")} "$@"\n')
    script.chmod(0o755)
    return str(folder)


def command_env(project, extra=None):
    """The user's environment without its API keys, with the project's virtualenv first on PATH when it
    exists, and a `python` command even where there is only python3."""
    env = without_secrets(dict(os.environ))
    venv = Path(project) / ".venv"
    if (venv / "bin").is_dir():
        env["VIRTUAL_ENV"] = str(venv)
        env["PATH"] = str(venv / "bin") + os.pathsep + env.get("PATH", "")
    if not shutil.which("python", path=env.get("PATH")):
        env["PATH"] = env.get("PATH", "") + os.pathsep + python_shim()
    env["PYTHONUNBUFFERED"] = "1"
    env["AGEN1_PROJECT"] = str(project)
    env.update(extra or {})
    return env


@lru_cache(maxsize=1)
def machine_summary():
    """The computer experiments run on: for planning feasible experiments, and for the paper."""
    system = f"macOS {platform.mac_ver()[0]}" if platform.system() == "Darwin" else f"{platform.system()} {platform.release()}"
    parts = [f"{system} ({platform.machine()})", f"{os.cpu_count() or 1} CPU cores"]
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        parts.append(f"{memory / 2 ** 30:.0f} GB RAM")
    except (ValueError, OSError, AttributeError):
        pass
    if shutil.which("nvidia-smi"):
        try:
            found = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
            parts += [f"GPU {line.strip()} (PyTorch device 'cuda')" for line in found[:8] if line.strip()]
        except (OSError, subprocess.SubprocessError):
            pass
    elif platform.system() == "Darwin" and platform.machine() == "arm64":
        parts.append("Apple silicon GPU (PyTorch device 'mps')")
    return ", ".join(parts)


def kill_group(proc, sig=signal.SIGKILL):
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def confined(command, cwd, env, sandbox=None, writable=()):
    """(argv, env) that runs a bash command, in the sandbox when there is one. It may write in cwd and `writable`."""
    argv = ["/bin/bash", "-c", command]
    return (sandbox.wrap(argv, [cwd, *writable]), sandbox.env(env or dict(os.environ))) if sandbox else (argv, env)


async def run_command(command, cwd, timeout, env=None, limit=16000, head=3000, sandbox=None, writable=()):
    """Run one bash command; return its exit code and output instead of raising on failure.

    Long output keeps its beginning and its end, where errors and final metrics appear.
    The whole process group is killed afterwards, so stray children cannot outlive it."""
    started = time.monotonic()
    argv, env = confined(command, cwd, env, sandbox, writable)
    proc = await asyncio.create_subprocess_exec(*argv, cwd=cwd, env=env,
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        start_new_session=True)
    first, last, total = bytearray(), bytearray(), 0
    tail = max(0, limit - head)

    async def drain():
        nonlocal total
        while chunk := await proc.stdout.read(65536):
            total += len(chunk)
            room = head - len(first)
            if room > 0:
                first.extend(chunk[:room])
                chunk = chunk[room:]
            last.extend(chunk)
            if len(last) > tail:
                del last[:len(last) - tail]

    reader = asyncio.create_task(drain())
    timed_out = False
    try:
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout)
        except TimeoutError:
            timed_out = True
        try:
            await asyncio.wait_for(asyncio.shield(reader), timeout=2)
        except TimeoutError:
            pass
    finally:
        kill_group(proc)
        await proc.wait()
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
    omitted = total - len(first) - len(last)
    output = bytes(first) + (OMITTED.format(omitted).encode() if omitted > 0 else b"") + bytes(last)
    return {"exit_code": None if timed_out else proc.returncode, "timed_out": timed_out,
            "seconds": round(time.monotonic() - started, 2), "output": output.decode("utf-8", "replace"),
            "output_bytes": total}


def read_tail(path, limit):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


class Processes:
    """Named background commands such as training jobs or servers, logged to files."""

    def __init__(self, project, env, limit=8, sandbox=None):
        self.project, self.env, self.limit, self.sandbox = Path(project), env, limit, sandbox
        self.logs = self.project / ".agen1" / "logs"
        self.running = {}

    def log_path(self, name):
        return self.logs / f"{name}.log"

    async def start(self, name, command):
        if not isinstance(name, str) or not NAME.match(name):
            raise ValueError("name must be 1-64 letters, digits, '.', '_' or '-'")
        if name in self.running and self.running[name]["proc"].returncode is None:
            raise ValueError(f"Process {name} is already running; stop it first or use another name")
        if sum(p["proc"].returncode is None for p in self.running.values()) >= self.limit:
            raise ValueError(f"At most {self.limit} background processes may run at once; stop one first")
        self.logs.mkdir(parents=True, exist_ok=True)
        log = self.log_path(name).open("wb")
        try:
            argv, env = confined(command, self.project, self.env(), self.sandbox)
            proc = await asyncio.create_subprocess_exec(*argv, cwd=self.project, env=env,
                stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        finally:
            log.close()
        self.running[name] = {"proc": proc, "command": command, "started": time.time()}
        return {"name": name, "pid": proc.pid, "log": str(self.log_path(name).relative_to(self.project)), "progress": True}

    def status(self, name, tail=4000):
        entry = self.running.get(name)
        if entry is None:
            raise ValueError(f"No background process named {name}; known: {', '.join(self.running) or 'none'}")
        if type(tail) is not int or not 1 <= tail <= 16000:
            raise ValueError("tail must be an integer between 1 and 16000")
        code = entry["proc"].returncode
        return {"name": name, "running": code is None, "exit_code": code, "command": entry["command"],
                "seconds": round(time.time() - entry["started"], 1), "log_tail": read_tail(self.log_path(name), tail),
                "progress": False}

    async def wait(self, name=None, seconds=600, until="", stop=None):
        """Wait until a process ends, its log matches `until`, the time is up, or stop is set. Without a
        name: until any process running now ends."""
        active = [n for n, p in self.running.items() if p["proc"].returncode is None]
        if name and name not in self.running:
            raise ValueError(f"No background process named {name}; known: {', '.join(self.running) or 'none'}")
        if not name and not active:
            raise ValueError("No background process is running, so there is nothing to wait for; known: " + (", ".join(self.summary()) or "none"))
        watched = [name] if name else active
        try:
            pattern = re.compile(until) if until else None
        except re.error as error:
            raise ValueError(f"until is not a valid regular expression: {error}") from None
        # Only new output counts, so a pattern that already matched does not end the wait at once.
        offsets = {n: self.log_path(n).stat().st_size if self.log_path(n).exists() else 0 for n in watched}
        started, why, hit, pace = time.monotonic(), "the time is up", "", .1
        while True:
            ended = [n for n in watched if self.running[n]["proc"].returncode is not None]
            if pattern:
                for n in watched:
                    with contextlib.suppress(OSError), open(self.log_path(n), "rb") as log:
                        log.seek(offsets[n])
                        if match := pattern.search(log.read(2_000_000).decode("utf-8", "replace")):
                            why, hit = f"the log of {n} matched {until!r}: {match[0][:200]}", n
            if ended:
                why, hit = f"{ended[0]} ended with exit code {self.running[ended[0]]['proc'].returncode}", ended[0]
            left = seconds - (time.monotonic() - started)
            if hit or left <= 0 or (stop and stop.is_set()):
                break
            waits = [asyncio.create_task(self.running[n]["proc"].wait()) for n in watched]
            # Logs are read again at least every two seconds; an ended process returns at once.
            await asyncio.wait(waits, timeout=min(left, pace), return_when=asyncio.FIRST_COMPLETED)
            pace = min(2, pace * 1.5)
            for task in waits:
                task.cancel()
            await asyncio.gather(*waits, return_exceptions=True)
        shown = hit or watched[0]
        return {**self.status(shown), "waited": round(time.monotonic() - started, 1), "ended_because": why}

    def growing(self):
        """Sizes of the running processes' logs: a job is getting somewhere while its log grows."""
        return {n: self.log_path(n).stat().st_size for n, p in self.running.items() if p["proc"].returncode is None and self.log_path(n).exists()}

    async def stop(self, name):
        entry = self.running.get(name)
        if entry is None:
            raise ValueError(f"No background process named {name}")
        proc = entry["proc"]
        if proc.returncode is None:
            kill_group(proc, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=3)
            except TimeoutError:
                pass
        kill_group(proc)
        await proc.wait()
        return {"name": name, "stopped": True, "exit_code": proc.returncode, "log_tail": read_tail(self.log_path(name), 2000), "progress": True}

    async def stop_all(self):
        for name in list(self.running):
            await self.stop(name)

    def summary(self):
        return {name: ("running" if p["proc"].returncode is None else f"exited {p['proc'].returncode}") for name, p in self.running.items()}
