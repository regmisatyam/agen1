"""The sandbox agents' commands run in.

Agents read pages and papers that strangers wrote, and then run commands. The sandbox keeps a
mistaken or misled command from reaching further than the run:

- it writes only in the agent's own folder, a temporary folder of the run, and package and model caches;
  so it cannot change the run's records either (the registered criteria, the benchmark history);
- it cannot read keys, browser data, mail, or the personal folders (Documents, Desktop, Downloads, ...),
  apart from the run itself, the files given with --material, and --allow-read;
- it cannot control other applications, reach Docker or an SSH agent, or stop processes it did not start.

macOS has the means built in (sandbox-exec); Linux needs bubblewrap (bwrap). The internet and the
services on this computer stay reachable, since experiments need them: this limits the damage a
command can do, it does not make hostile code safe to run."""
import atexit
from functools import lru_cache
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

MODES = ("auto", "on", "off")
INSTALL_HINT = "install bubblewrap (apt install bubblewrap, dnf install bubblewrap)"
# Variables with one of these words in their name are not passed to agents' commands.
SECRET = re.compile(r"(?i)(^|_)(api_?key|key|token|secret|password|passwd|passphrase|credentials?|auth|cookie|private)(_|$)")

# Relative to the home directory. Reading them is never part of an experiment.
PRIVATE = (".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".netrc", ".npmrc", ".pypirc", ".git-credentials", ".password-store", ".pgpass", ".my.cnf",
           ".config/gcloud", ".config/gh", ".config/op", ".config/rclone", ".claude", ".claude.json", ".codex", ".gemini", ".cursor", ".agen1",
           ".zsh_history", ".zsh_sessions", ".bash_history", ".python_history", ".node_repl_history", ".psql_history", ".cache/huggingface/token", ".cache/huggingface/stored_tokens",
           ".Xauthority", ".mozilla", ".thunderbird", ".config/google-chrome", ".config/chromium", ".local/share/keyrings",
           "Documents", "Desktop", "Downloads", "Pictures", "Movies", "Music", "Videos", "Library/Mobile Documents", "Library/CloudStorage",
           "Library/Keychains", "Library/Messages", "Library/Mail", "Library/Safari", "Library/Cookies", "Library/Calendars", "Library/Accounts",
           "Library/Containers", "Library/Group Containers", "Library/Application Support")
# Relative to the home directory. Packages and models are downloaded once, not once per run.
CACHES = (".cache/pip", ".cache/uv", ".cache/huggingface", ".cache/torch", ".cache/matplotlib", ".cache/datasets", ".cache/kagglehub", ".cache/fontconfig", ".cache/numba",
          "Library/Caches/pip", "Library/Caches/uv", "Library/Caches/torch", "Library/Caches/matplotlib", "Library/Caches/huggingface", "Library/Caches/go-build",
          "Library/Caches/Homebrew/downloads", ".matplotlib", ".keras", ".triton", "nltk_data", "scikit_learn_data", ".npm", ".cargo/registry", ".julia", "go/pkg")
# Programs that make something outside the sandbox act: other apps, launchd, cron, the keychain, Docker.
ESCAPES = ("/usr/bin/open", "/usr/bin/osascript", "/bin/launchctl", "/usr/bin/crontab", "/usr/bin/at", "/usr/bin/batch", "/usr/bin/security",
           "/usr/bin/automator", "/usr/bin/shortcuts", "/usr/bin/pbpaste", "/usr/sbin/screencapture")
# What a refused write or read looks like in a command's output.
REFUSED = re.compile(r"Operation not permitted|Permission denied|Read-only file system|PermissionError|EPERM|EACCES|EROFS")


def secret_names(env=None):
    """The variables of the environment that agents' commands do not get."""
    env = os.environ if env is None else env
    allowed = {name.strip() for name in env.get("AGEN1_PASS_ENV", "").split(",")}
    return sorted(name for name in env if SECRET.search(name) and name not in allowed)


def without_secrets(env):
    """The environment without API keys and other credentials: a page that misleads an agent must not
    be able to send them anywhere. AGEN1_PASS_ENV=HF_TOKEN,WANDB_API_KEY hands over the ones an experiment needs."""
    hidden = set(secret_names(env))
    return {name: value for name, value in env.items() if name not in hidden}


@lru_cache(maxsize=1)
def system_folders():
    """macOS's own cache and temporary folders of the user. The GPU runtime keeps compiled shaders there,
    and mktemp its files (tmp.XXXXXXXX), whatever TMPDIR says."""
    found = []
    for name in ("DARWIN_USER_CACHE_DIR", "DARWIN_USER_TEMP_DIR"):
        try:
            found.append(real(subprocess.run(["/usr/bin/getconf", name], capture_output=True, text=True, timeout=10).stdout.strip()))
        except (OSError, subprocess.SubprocessError):
            continue
    return [path for path in found if len(path.parts) > 3]


def real(path):
    return Path(path).expanduser().resolve()


def within(path, folders):
    return any(path.is_relative_to(folder) for folder in folders)


class Sandbox:
    def __init__(self, run_dir, readable=(), home=None, system=None):
        self.system = system or platform.system()
        self.home, self.run_dir = real(home or Path.home()), real(run_dir)
        self.temp = real(tempfile.mkdtemp(prefix="agen1-tmp-"))
        atexit.register(shutil.rmtree, self.temp, ignore_errors=True)
        self.private = [self.home / name for name in PRIVATE]
        self.caches = [self.home / name for name in CACHES]
        # The Python agen1 runs in is the one a command finds when the project has no environment.
        self.readable = [self.run_dir, self.temp, *self.caches, *{real(p) for p in (sys.prefix, sys.base_prefix)}, *(real(p) for p in readable)]
        # These stay closed even inside a readable folder: agen1's keys, and the records its checks rely on.
        here, own = Path.cwd(), Path(os.getenv("AGEN1_HOME") or self.home / ".agen1")
        self.closed = [real(p) for p in (os.getenv("AGEN1_ENV_FILE") or here / ".env", self.home / ".agen1" / ".env", own / ".env", own / "ui-key")]
        self.closed += [self.home / name for name in PRIVATE if name.startswith(".cache/")]
        self.records = [self.run_dir / "project" / ".agen1" / name for name in ("", "authored.json", "commands.jsonl")]
        if self.system == "Linux":
            # bwrap can only open folders that exist.
            for path in self.caches[:5]:
                path.mkdir(parents=True, exist_ok=True)

    # --- The policy ------------------------------------------------------------------------

    def refusal(self, path, writable=(), write=False):
        """Why agents may not use this path, or "": the same policy for the file tools, which need no command."""
        path = real(path)
        if path in self.closed or (write and path in self.records):
            return f"{path} is closed to agents"
        if write:
            return "" if within(path, [*(real(w) for w in writable), self.temp]) else f"agents write only in {' and '.join(str(w) for w in writable)} and {self.temp}"
        if within(path, self.readable) or not within(path, self.private):
            return ""
        return f"{path} is in a private folder of the user; --allow-read {path} opens it to agents"

    def env(self, env):
        """The command's environment: temporary files go to the run's own folder."""
        return {**env, "TMPDIR": str(self.temp), "TMP": str(self.temp), "TEMP": str(self.temp), "HF_TOKEN_PATH": str(self.temp / "no-token")}

    def wrap(self, argv, writable):
        """The command line that runs argv in the sandbox, writing only in `writable` and the shared places."""
        writable = list(dict.fromkeys([*(real(w) for w in writable), self.temp, *self.caches]))
        return ["/usr/bin/sandbox-exec", "-p", self.profile(writable), *argv] if self.system == "Darwin" else [*self.bubblewrap(writable), *argv]

    def rules(self):
        """What agents are told before they start."""
        return ("Access: shell runs in a sandbox on this computer. You have the internet (pip install, git clone of a paper's official code, Hugging Face models and datasets), every CPU "
                f"core, and the GPU listed below. Commands write only in the working directory, in {self.temp} ($TMPDIR; use it instead of /tmp), and in package and model caches; "
                "they cannot read the user's personal folders or keys, or control other programs. Install Python packages in the project's .venv.")

    def hint(self, output):
        """What to tell an agent whose command the sandbox may have stopped."""
        return (f"Commands run in a sandbox: they write only in the working directory, {self.temp} ($TMPDIR; use it instead of /tmp), and package caches, cannot read the user's "
                "personal folders or keys, and cannot control other programs. Install Python packages in the project's .venv. If this is what stopped the command, do it inside "
                "the working directory.") if REFUSED.search(output or "") else ""

    # --- macOS -----------------------------------------------------------------------------

    def profile(self, writable):
        """The sandbox-exec profile. Later rules win over earlier ones."""
        quoted = lambda path: '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'
        tree = lambda paths: " ".join(f"(subpath {quoted(p)})" for p in paths)
        files = lambda paths: " ".join(f"(literal {quoted(p)})" for p in paths)
        shared = " ".join(f'(regex #"^{re.escape(str(path))}/((.*/)?com\\.apple\\.(metal|MetalPerformanceShadersGraph|gpuarchiver)[^/]*|tmp\\.[A-Za-z0-9]+)(/|$)")'
                          for path in system_folders()) + ' (regex #"^/private/tmp/__KMP_REGISTERED_LIB_[0-9]+$")'  # OpenMP's lock file
        sockets = [*writable, Path("/private/var/run/mDNSResponder"), Path("/private/var/run/syslog")]
        return "\n".join((
            "(version 1)", "(allow default)",
            "(deny file-write*)",
            f'(allow file-write* {tree(writable)} (regex #"^/dev/(null|zero|tty.*|ptmx|fd/.*|stdout|stderr|dtracehelper|random|urandom)$") {shared})',
            f"(deny file-write* {files(self.records)})",
            f"(deny file-read-data {tree(self.private)})",
            f"(allow file-read-data {tree(dict.fromkeys([*self.readable, *writable]))})",
            # Programs started from a readable folder look at the folders above it.
            f"(allow file-read-data {files(self.parents())})",
            # file-read-data again, not file-read*: the rule for the narrower operation wins, whatever the order.
            f"(deny file-read-data {files(self.closed)})",
            f"(deny process-exec {files(ESCAPES)})",
            "(deny appleevent-send)",
            '(deny mach-lookup (global-name "com.apple.coreservices.launchservicesd") (global-name "com.apple.pasteboard.1") (global-name "com.apple.SecurityServer") '
            '(global-name-regex #"^com\\.apple\\.lsd\\.(open|modifydb)"))',
            "(deny signal)", "(allow signal (target self) (target pgrp) (target children) (target same-sandbox))",
            "(deny network-outbound (remote unix-socket))",
            f"(allow network-outbound {' '.join(f'(remote unix-socket (subpath {quoted(p)}))' for p in sockets)})"))

    def parents(self):
        return list(dict.fromkeys(parent for path in self.readable for parent in path.parents if within(parent, [self.home])
                                  and not any(parent == folder for folder in self.private)))

    # --- Linux -----------------------------------------------------------------------------

    def bubblewrap(self, writable):
        """The bwrap command. Later mounts cover earlier ones."""
        argv = ["bwrap", "--die-with-parent", "--unshare-pid", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc", "--bind", str(self.temp), "/tmp"]
        hide = lambda path: ["--ro-bind", "/dev/null", str(path)] if path.is_file() else ["--tmpfs", str(path)] if path.is_dir() else []
        for path in self.private:
            argv += hide(path)
        if os.path.isdir("/run/user"):
            # The session bus, through which a command could have the desktop or systemd start programs.
            argv += ["--tmpfs", "/run/user"]
        for socket in ("/var/run/docker.sock", "/run/docker.sock", "/run/containerd/containerd.sock"):
            if os.path.exists(socket) and not os.path.islink(os.path.dirname(socket)):
                argv += ["--ro-bind", "/dev/null", socket]
        for path in dict.fromkeys([*self.readable, *writable]):
            if path.exists():
                argv += ["--bind" if path in writable else "--ro-bind", str(path), str(path)]
        for path in self.closed:
            argv += hide(path)
        records = self.records[0]
        if within(records, writable):
            # Closing the files in it is not enough: a command could rename the folder and make another. A mount of
            # its own cannot be renamed, and a read-only one also covers files agen1 replaces while a job runs.
            records.mkdir(parents=True, exist_ok=True)
            argv += ["--ro-bind", str(records), str(records)]
            if (logs := records / "logs").is_dir():
                argv += ["--bind", str(logs), str(logs)]
        return argv


@lru_cache(maxsize=1)
def unavailable():
    """Why this computer cannot run the sandbox, or ""."""
    system = platform.system()
    if system not in ("Darwin", "Linux"):
        return f"there is no sandbox for {system}"
    if not shutil.which("sandbox-exec" if system == "Darwin" else "bwrap"):
        return "sandbox-exec is missing" if system == "Darwin" else "bubblewrap is not installed; " + INSTALL_HINT
    with tempfile.TemporaryDirectory(prefix="agen1-probe-") as folder:
        try:
            tried = subprocess.run(Sandbox(folder).wrap(["/bin/sh", "-c", "echo works"], [folder]), cwd=folder, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError) as error:
            return f"it does not start: {error}"
    return "" if tried.stdout.strip() == "works" else f"it does not start: {(tried.stderr or tried.stdout).strip()[-200:] or 'no output'}"


def open_sandbox(mode, run_dir, readable=()):
    """(Sandbox or None, why there is none). "on" raises when the sandbox cannot run; "auto" goes on without it."""
    if mode not in MODES:
        raise ValueError("sandbox must be auto, on, or off")
    if mode == "off":
        return None, "it is off"
    if reason := unavailable():
        if mode == "on":
            raise ValueError(f"The sandbox cannot run here: {reason}. --sandbox off runs agents' commands with your full permissions")
        return None, reason
    return Sandbox(run_dir, readable), ""


def for_run(config, journal):
    """The run's sandbox, or None, saying in the run's events which limits agents' commands have."""
    sandbox, reason = open_sandbox(config.sandbox, config.run_dir, [*config.allow_read, *config.material, *config.proposal])
    if sandbox:
        journal.event("coordinator", "permissions", "Agents' commands run in a sandbox: they write only in the run's own folders, a temporary folder, and package caches, "
                      "cannot read your keys or personal folders, and cannot control other programs. They can use the internet. --allow-read PATH opens a folder to them; --sandbox off turns it off")
    else:
        journal.event("coordinator", "permissions", f"No sandbox ({reason}): agents' commands run with your full permissions, and agents read pages strangers wrote. "
                      "--access restricted takes the shell from researchers; engineers keep theirs")
    if hidden := [name for name in secret_names() if name != "SSH_AUTH_SOCK"]:
        journal.event("coordinator", "permissions", f"Not passed to agents' commands: {', '.join(hidden)}. AGEN1_PASS_ENV=NAME,NAME hands over the ones an experiment needs")
    return sandbox
