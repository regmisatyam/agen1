"""Commands and background processes for the build phase.

Nothing here is a sandbox: commands run with the OS user's permissions. The working
directory and environment are conveniences, not isolation."""
import asyncio
from functools import lru_cache
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import time


NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
OMITTED = "\n...[{} bytes of output omitted]...\n"


def command_env(project, extra=None):
    """The user's environment, with the project's virtualenv first on PATH when it exists."""
    env = dict(os.environ)
    venv = Path(project) / ".venv"
    if (venv / "bin").is_dir():
        env["VIRTUAL_ENV"] = str(venv)
        env["PATH"] = str(venv / "bin") + os.pathsep + env.get("PATH", "")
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


async def run_command(command, cwd, timeout, env=None, limit=16000, head=3000):
    """Run one bash command; return its exit code and output instead of raising on failure.

    Long output keeps its beginning and its end, where errors and final metrics appear.
    The whole process group is killed afterwards, so stray children cannot outlive it."""
    started = time.monotonic()
    proc = await asyncio.create_subprocess_exec("/bin/bash", "-c", command, cwd=cwd, env=env,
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

    def __init__(self, project, env, limit=8):
        self.project, self.env, self.limit = Path(project), env, limit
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
            proc = await asyncio.create_subprocess_exec("/bin/bash", "-c", command, cwd=self.project, env=self.env(),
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
