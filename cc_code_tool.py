"""
Code tool for the Claude Code agent: a local MCP server (standard input and
output, no dependency outside the standard library) with two tools:
fetch_raw(url) downloads one public file as it is, and run_python(code) runs
a program in a throwaway Docker container, with the downloaded files in
data/, and returns what it printed.

Status: off by default. cc_forecaster adds this server to the agent's CLI
call when CC_CODE_TOOL=1 (ClaudeCodeForecaster.code_tool). The Docker
executor was written from the Docker documentation and has not run on the
runner yet: forecast.yml runs `--selftest` before the bot and leaves the
tool off for the run when it fails (CC_CODE_TOOL_SELFTEST), and the manual
cc_check.yml runs the selftest and `--cli-check` on demand.

Why. The API agent (agent_forecaster) downloads a CSV with web_fetch and
sums it in its code sandbox; on the analysis of 2026-12-03 that arithmetic
on raw data was how the leaders gained 64% of the points they took from us.
cc_forecaster's agent has WebSearch and WebFetch only, and WebFetch returns
a small model's summary of a page, not the page. It has no tool that runs
commands: on the runner the CLI process holds the subscription token, and a
command planted by a web page could read it and the bot's secrets from the
parent process. These two tools give the agent the raw file and arithmetic
in code without giving it the machine.

How the data gets to the code: option (b), a host-side download, not a
container with network. The container keeps --network none, so a program
the model writes (or a page talks it into writing) reaches nothing: not the
runner's services on the Docker bridge, not the cloud metadata address, not
the internet. fetch_raw runs in this server, never runs what it downloads,
and only hands the bytes to the next containers as files. Its own limits:
- http and https only, on ports 80, 443, 8080 and 8443; no user or password
  in the URL; metaculus.com and local names (localhost, *.local,
  *.internal) refused;
- the host name is resolved here and every address must be public
  (ipaddress.is_global: no loopback, private, link-local, metadata, CGNAT,
  multicast or reserved address, also inside an IPv4-mapped IPv6 one); the
  connection goes to the address that was checked, so a DNS answer that
  changes between the check and the connection cannot point it elsewhere;
  https still verifies the certificate against the host name;
- every redirect is checked again the same way, at most MAX_REDIRECTS;
- the request carries only Host, User-Agent, Accept, Accept-Encoding:
  identity and Connection: close; no cookie, no authorization header, no
  proxy (http.client reads no proxy variable);
- MAX_FETCH_BYTES per file, MAX_DATA_BYTES in all, FETCH_TOTAL_S per
  download, MAX_FETCHES per CLI call.

Who sees what:
- The model chooses two things: the program text and a URL. The program
  reaches the container on standard input, inside a JSON envelope with the
  downloaded files, never on a command line. Every Docker argument is fixed
  here. The URL is checked as above and is only ever fetched, never run.
- The container gets no environment variable of the host (no -e), no mount
  of the host (the repository, the home folder and the Docker socket are not
  there), no network (--network none), a read-only file system outside /work
  and /tmp (both in memory), an unprivileged user, no capability, and limits
  on memory, CPU, processes, output and time. It is removed when the program
  ends, and it ends by itself after the time limit even if this server dies.
- This server is started by the CLI. By default the CLI hands a stdio MCP
  server its own environment, token included; CLI_ENV sets
  CLAUDE_CODE_MCP_ALLOWLIST_ENV so it gets a baseline environment instead.
  As a second lock the server refuses both tools while a variable named
  like a secret is in its environment, and the Docker client it starts gets
  an environment built here from fixed names. The server runs no code of
  the model's and nothing it downloaded, so the token in its parent process
  stays out of reach either way.

How it plugs into the CLI (see with_code_tool, mcp_config and CLI_ENV):
`--strict-mcp-config` stays, so no server from any configuration loads, and
`--mcp-config <JSON>` adds this one; `--tools` stays "WebSearch,WebFetch"
(the flag does not touch MCP tools) and the tools' full names,
mcp__code__run_python and mcp__code__fetch_raw, join `--allowedTools`,
which in the dontAsk permission mode is what lets them run.

    uv run python cc_code_tool.py --selftest     # the Docker sandbox on this machine, no model call
    uv run python cc_code_tool.py --cli-check    # one real agent call through the CLI that uses the tool
    uv run python cc_code_tool.py --print-config # the --mcp-config JSON
    python -I cc_code_tool.py [options]          # serve (what the CLI starts)
"""

from __future__ import annotations

import argparse
import base64
import http.client
import ipaddress
import json
import os
import re
import secrets
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Callable, Mapping, Protocol
from urllib.parse import urljoin, urlsplit

SERVER_NAME = "code"  # the server's key in --mcp-config
TOOL_NAME = "run_python"
FETCH_TOOL_NAME = "fetch_raw"
# The names the CLI gives the tools: what goes in --allowedTools and in the init event.
TOOL_FULL_NAME = f"mcp__{SERVER_NAME}__{TOOL_NAME}"
FETCH_FULL_NAME = f"mcp__{SERVER_NAME}__{FETCH_TOOL_NAME}"
TOOL_FULL_NAMES = (TOOL_FULL_NAME, FETCH_FULL_NAME)
SERVER_VERSION = "0.2.0"
# MCP revisions this server speaks, newest first. tools/list and tools/call
# are the same in all of them.
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

DEFAULT_IMAGE = "python:3.12-slim"
DEFAULT_TIMEOUT_S = 30
# The CLI moves an MCP call that runs past two minutes to a background task
# (mcp page, "Automatic backgrounding of long tool calls"): stay well below.
MAX_TIMEOUT_S = 60
MAX_CALLS = 8  # runs per server process, which is one CLI call
MAX_CODE_CHARS = 20_000
# What the model gets back. The CLI saves an MCP text result longer than
# 50,000 characters to a file, and this agent has no tool to read a file.
MAX_STDOUT_CHARS = 12_000
MAX_STDERR_CHARS = 4_000
# A program that prints more than this is stopped.
MAX_OUTPUT_BYTES = 4_000_000
_KEEP_BYTES = 64_000  # of each stream, from its start and from its end

MEMORY_MB = 512
CPUS = 1.0
PIDS = 64
WORK_MB = 64
CONTAINER_USER = "65534:65534"  # nobody
CONTAINER_PREFIX = "cc-code-"
CONTAINER_LABEL = "cc-code-tool=1"
# The container outlives the server's own time limit by at most this.
_SELF_KILL_MARGIN_S = 5

_SAFE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_IMAGE_RE = re.compile(r"[a-z0-9][a-z0-9._/:@-]{0,254}")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._+-]+(?:@|%40)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")

# Added to the CLI's environment when the tool is on. Each is documented on
# the env-vars page of code.claude.com/docs.
CLI_ENV = {
    # A stdio MCP server gets "a safe baseline environment plus the server's
    # configured env, instead of inheriting your shell environment". Without
    # it the server gets the CLI's environment, CLAUDE_CODE_OAUTH_TOKEN included.
    "CLAUDE_CODE_MCP_ALLOWLIST_ENV": "1",
    # The tool is in the first request, not behind the ToolSearch tool.
    "ENABLE_TOOL_SEARCH": "false",
    # Milliseconds for the server to start (the CLI's default is 30000).
    "MCP_TIMEOUT": "20000",
}

# fetch_raw. The limits keep one download inside what the container's
# in-memory /work holds (WORK_MB) and inside the CLI's limit on one tool call
# (mcp_config's timeout).
MAX_FETCHES = 10  # downloads per server process, which is one CLI call
MAX_FETCH_BYTES = 4_000_000  # one file; a longer body is cut and said so
MAX_DATA_BYTES = 16_000_000  # every file of the call together
FETCH_TIMEOUT_S = 10  # one socket operation
FETCH_TOTAL_S = 40  # one download, redirects included
MAX_REDIRECTS = 5
MAX_URL_CHARS = 2_000
FETCH_PORTS = frozenset({80, 443, 8080, 8443})
PREVIEW_CHARS = 8_000  # of the text, shown to the model; the file keeps it all
MIN_VISIBLE_CHARS = 200  # an HTML page with less visible text is shown as its code
MAX_VISIBLE_INPUT = 1_500_000  # characters of a page read for its visible text
FETCH_USER_AGENT = "Mozilla/5.0 (compatible; forecast-data-fetch/0.2)"
# Never fetched: the bot may not read Metaculus (cc_forecaster denies it to
# WebFetch too) or the bots' sites of agent_forecaster.BLOCKED_DOMAINS (the
# same list, repeated because this file also runs as a program of its own), and
# names that only make sense on a local network.
_BLOCKED_DOMAINS = ("metaculus.com", "agenticlearning.ai", "hugo0.com")
_LOCAL_NAMES = ("localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback")
_LOCAL_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa", ".lan", ".intranet", ".corp")
_TEXT_TYPES = ("text/", "application/json", "application/xml", "application/csv", "application/javascript",
               "application/x-ndjson", "application/geo+json", "application/ld+json", "application/rss+xml",
               "application/atom+xml", "application/sparql-results", "application/vnd.api+json")
_EXTENSIONS = {"text/csv": ".csv", "application/csv": ".csv", "application/json": ".json", "text/json": ".json",
               "application/vnd.api+json": ".json", "application/ld+json": ".json", "application/geo+json": ".json",
               "application/x-ndjson": ".jsonl", "text/html": ".html", "application/xml": ".xml", "text/xml": ".xml",
               "application/rss+xml": ".xml", "application/atom+xml": ".xml", "text/plain": ".txt",
               "text/tab-separated-values": ".tsv", "application/pdf": ".pdf", "application/zip": ".zip",
               "application/vnd.ms-excel": ".xls",
               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx"}

# What the agent's system prompt says about the tools when they are on
# (cc_forecaster._SYSTEM_AGENT): two bullets under "How your tools work" and
# step 4, in the terms of agent_forecaster._SYSTEM's step 4.
AGENT_PROMPT_TOOLS = (
    "\n- fetch_raw takes a URL and downloads it as it is, with no summary: a CSV, JSON, API response or data "
    "table. It saves the file for run_python as data/f1.csv, data/f2.json and so on, and shows you the start of "
    "its text. On an HTML page it also shows the numbers hidden in the page's code (the series behind a chart, "
    "Next.js page data) and the data files it links to: use it on a tracker or dashboard page whose chart "
    "WebFetch cannot read. At most {fetches} downloads of {mb} MB each; it refuses metaculus.com and private "
    "addresses."
    "\n- run_python runs a Python 3.12 program (standard library only: csv, json, statistics, datetime, math) in "
    "an isolated sandbox with no network and returns what it printed. The files fetch_raw saved are in data/; "
    "nothing else is kept between runs. Print every number you use. At most {runs} runs of {seconds} seconds each."
)
AGENT_PROMPT_STEP4 = (
    "When the answer depends on data, compute it in code instead of estimating: download the CSV, JSON or "
    "table with fetch_raw and sum, count or extrapolate with run_python (a 7-day sum, a year-to-date count, the "
    "share of days above a level, a base rate from past releases)."
)


def agent_prompt(timeout_s: int = DEFAULT_TIMEOUT_S, max_calls: int = MAX_CALLS,
                 max_fetches: int = MAX_FETCHES) -> tuple[str, str]:
    """The tool bullets and step 4 of the agent's system prompt, with this server's limits."""
    tools = AGENT_PROMPT_TOOLS.format(fetches=max_fetches, mb=MAX_FETCH_BYTES // 1_000_000, runs=max_calls,
                                      seconds=max(1, min(int(timeout_s), MAX_TIMEOUT_S)))
    return tools, AGENT_PROMPT_STEP4


_UNAVAILABLE = "The code sandbox is not available in this run. Continue without it."
_FETCH_UNAVAILABLE = "fetch_raw is not available in this run. Continue with WebFetch."

# A variable whose name looks like a credential. The bot's own are named in
# cc_forecaster._SECRET_PREFIXES; the patterns here are wider on purpose.
_SECRET_NAME_RE = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|OAUTH|API_?KEY|_KEY$", re.IGNORECASE)
_SECRET_PREFIXES = ("ANTHROPIC_", "OPENROUTER_", "METACULUS_", "ASKNEWS_", "EXA_", "PERPLEXITY_", "GH_")


def secret_names(env: Mapping[str, str]) -> list[str]:
    """The names in env that look like credentials. Names only: no value is read."""
    return sorted(k for k in env if _SECRET_NAME_RE.search(k) or k.upper().startswith(_SECRET_PREFIXES))


def clip(text: str, limit: int) -> str:
    """text within limit characters: its start and its end, with the size of what was left out."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n[... {len(text) - limit:,} characters omitted ...]\n{text[-tail:]}"


@dataclass
class Result:
    """One run. `error` is set when the sandbox itself failed; then nothing else is the program's."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    timed_out: bool = False
    overflow: bool = False
    seconds: float = 0.0
    error: str | None = None
    # For the operator's log only, never shown to the model.
    detail: str = ""


class Executor(Protocol):
    """What runs a program. The server only knows this interface."""

    name: str

    def check(self) -> tuple[bool, str]:
        """Whether a run can be attempted, and a short reason or identification."""

    def run(self, code: str, timeout_s: float, cancel: threading.Event | None = None,
            files: Mapping[str, bytes] | None = None) -> Result:
        """Runs the program to its end, its time limit or the cancel event, with `files` in data/."""

    def close(self) -> None:
        """Stops whatever is still running."""


# The container's command: a fixed program of this file (python -c) that
# reads one JSON envelope on standard input, writes its files to data/ under
# the working folder (/work, in memory) and then runs the model's program as
# program.py. The envelope is data: the model's text is never part of a
# command line. The interpreter's own traceback printer reads source lines
# from disk, where program.py is not: the error is printed here through
# linecache instead, without the bootstrap's frame, and exits 1 as Python does.
BOOTSTRAP = """\
import base64, json, linecache, os, sys, traceback
_envelope = json.loads(sys.stdin.buffer.read().decode("utf-8"))
sys.stdin = open(os.devnull)
os.makedirs("data", exist_ok=True)
for _name, _data in _envelope["files"].items():
    with open(os.path.join("data", os.path.basename(_name)), "wb") as _fh:
        _fh.write(base64.b64decode(_data))
_code = _envelope["code"]
del _envelope
linecache.cache["program.py"] = (len(_code), None, _code.splitlines(True), "program.py")
try:
    exec(compile(_code, "program.py", "exec"), {"__name__": "__main__", "__builtins__": __builtins__})
except SystemExit:
    raise
except BaseException as _error:
    traceback.print_exception(type(_error), _error, _error.__traceback__.tb_next)
    sys.exit(1)
"""


def envelope(code: str, files: Mapping[str, bytes] | None = None) -> bytes:
    """What the container reads on standard input: the program and the files for data/."""
    payload = {"code": code, "files": {os.path.basename(k): base64.b64encode(v).decode("ascii")
                                       for k, v in (files or {}).items()}}
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


class _Capture(threading.Thread):
    """Reads a pipe to its end, keeping its first and last `keep` bytes and counting the rest."""

    def __init__(self, pipe: Any, keep: int, budget: int, on_overflow: Callable[[], None]) -> None:
        super().__init__(daemon=True)
        self.pipe, self.keep, self.budget, self.on_overflow = pipe, keep, budget, on_overflow
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0

    def run(self) -> None:
        try:
            while True:
                chunk = self.pipe.read1(65536)
                if not chunk:
                    break
                self.total += len(chunk)
                room = self.keep - len(self.head)
                if room > 0:
                    self.head += chunk[:room]
                    chunk = chunk[room:]
                if chunk:
                    self.tail += chunk
                    if len(self.tail) > self.keep:
                        del self.tail[: len(self.tail) - self.keep]
                if self.total > self.budget:
                    self.on_overflow()
        except (OSError, ValueError):
            pass  # the pipe was closed under the reader

    def text(self) -> str:
        dropped = self.total - len(self.head) - len(self.tail)
        head = self.head.decode("utf-8", errors="replace")
        tail = self.tail.decode("utf-8", errors="replace")
        if dropped > 0:
            return f"{head}\n[... {dropped:,} bytes omitted ...]\n{tail}"
        return head + tail


class DockerExecutor:
    """
    Runs the program in a new container that is removed when it ends.

    The container is created by the Docker daemon, not forked from this
    process, so it holds nothing of this process: its environment is the
    image's, its files are the image's, and the program arrives on standard
    input. `docker run` is given no -e, no --env-file and no mount.

    network is "none" and cannot be changed from the command line; a network
    name is accepted only with allow_network=True, which nothing in this
    module passes.
    """

    name = "docker"

    def __init__(
        self,
        image: str = DEFAULT_IMAGE,
        *,
        docker: str | list[str] | None = None,
        docker_host: str | None = None,
        network: str = "none",
        allow_network: bool = False,
        memory_mb: int = MEMORY_MB,
        cpus: float = CPUS,
        pids: int = PIDS,
        work_mb: int = WORK_MB,
    ) -> None:
        if not _IMAGE_RE.fullmatch(image):
            raise ValueError(f"not a Docker image reference: {image!r}")
        if network != "none" and not allow_network:
            raise ValueError("the sandbox has no network; a network needs allow_network=True in code")
        if network == "host" or network.startswith("container:") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", network):
            raise ValueError(f"network {network!r} is not accepted")
        self.image = image
        self.network = network
        self.memory_mb, self.cpus, self.pids, self.work_mb = int(memory_mb), float(cpus), int(pids), int(work_mb)
        self.docker_host = docker_host
        if isinstance(docker, list):
            self.docker_argv = list(docker)
        else:
            path = docker or shutil.which("docker", path=os.pathsep.join(
                p for p in (os.environ.get("PATH", ""), _SAFE_PATH) if p)) or ""
            self.docker_argv = [path] if path else []
        # The Docker client's home: empty, so no client configuration or
        # stored registry login of the user is read.
        self._home = tempfile.mkdtemp(prefix="cc_code_")
        self._live: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()

    def client_env(self) -> dict[str, str]:
        """The whole environment of the Docker client process. Nothing is inherited."""
        env = {"PATH": _SAFE_PATH, "HOME": self._home, "DOCKER_CONFIG": os.path.join(self._home, ".docker")}
        if self.docker_host:
            env["DOCKER_HOST"] = self.docker_host
        if os.name == "nt":  # tests only: a Windows program needs these to start
            env.update({k: os.environ[k] for k in ("SYSTEMROOT", "SYSTEMDRIVE") if k in os.environ})
            env["PATH"] = os.environ.get("SYSTEMROOT", r"C:\Windows") + r"\System32"
        return env

    def command(self, name: str, timeout_s: float) -> list[str]:
        """The `docker run` command line of one run. No part of it comes from the model."""
        tmpfs = "rw,noexec,nosuid,nodev,mode=1777"
        return [
            *self.docker_argv, "run", "--rm", "-i",
            "--name", name,
            "--label", CONTAINER_LABEL,
            "--pull", "never",  # the image is pulled by the workflow, never at tool time
            "--network", self.network,
            "--read-only",
            "--tmpfs", f"/work:{tmpfs},size={self.work_mb}m",
            "--tmpfs", f"/tmp:{tmpfs},size=16m",
            "--workdir", "/work",
            "--user", CONTAINER_USER,
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(self.pids),
            "--memory", f"{self.memory_mb}m",
            "--memory-swap", f"{self.memory_mb}m",  # the same value: no swap
            "--cpus", f"{self.cpus:g}",
            "--ulimit", "nofile=256:256",
            "--ulimit", "core=0",
            "--log-driver", "none",
            "--hostname", "sandbox",
            # The container's own clock: it dies by itself after the time
            # limit even when this server was killed and nobody is left to
            # stop it. With --rm the daemon then removes it.
            "--entrypoint", "timeout",
            self.image,
            "-s", "KILL", str(int(timeout_s) + _SELF_KILL_MARGIN_S),
            "python", "-u", "-B", "-c", BOOTSTRAP,
        ]

    def _docker(self, args: list[str], timeout: float = 30.0) -> tuple[int | None, str, str]:
        """A short Docker client command: exit code, standard output, standard error."""
        if not self.docker_argv:
            return None, "", "docker was not found"  # never run the arguments as a command of their own
        try:
            done = subprocess.run(
                [*self.docker_argv, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=self.client_env(), cwd=self._home, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return None, "", type(exc).__name__
        return done.returncode, done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace")

    def containers(self, *filters: str, running_only: bool = False) -> list[str] | None:
        """
        The ids of this daemon's containers that match every filter (Docker's
        `name=`, `label=`), or None when the client did not answer: a check
        must not read "no container" out of a failed listing.
        """
        args = ["ps", "-q"] if running_only else ["ps", "-aq"]
        for one in filters:
            args += ["--filter", one]
        code, out, _ = self._docker(args)
        return out.split() if code == 0 else None

    def check(self) -> tuple[bool, str]:
        if not self.docker_argv:
            return False, "docker was not found"
        code, out, err = self._docker(["image", "inspect", "--format", "{{.Id}}", self.image])
        if code is None:
            return False, f"docker did not answer ({err})"
        if code != 0:
            return False, f"image {self.image} is not on this machine: {err.strip()[-200:]}"
        return True, out.strip()[:80]

    def _kill(self, name: str, proc: subprocess.Popen) -> None:
        """Stops the container, then the client if it is still there."""
        self._docker(["kill", name], timeout=15)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    @staticmethod
    def _feed(proc: subprocess.Popen, data: bytes) -> None:
        try:
            proc.stdin.write(data)
            proc.stdin.close()
        except (OSError, ValueError):
            pass  # the client ended before it read the program

    def run(self, code: str, timeout_s: float, cancel: threading.Event | None = None,
            files: Mapping[str, bytes] | None = None) -> Result:
        if not self.docker_argv:
            return Result(error="docker was not found")
        name = CONTAINER_PREFIX + secrets.token_hex(8)
        started = time.monotonic()
        try:
            proc = subprocess.Popen(
                self.command(name, timeout_s), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=self.client_env(), cwd=self._home, start_new_session=(os.name != "nt"))
        except OSError as exc:
            return Result(error="docker could not be started", detail=type(exc).__name__)
        with self._lock:
            self._live[name] = proc
        overflow = threading.Event()
        out = _Capture(proc.stdout, _KEEP_BYTES, MAX_OUTPUT_BYTES, overflow.set)
        err = _Capture(proc.stderr, _KEEP_BYTES, MAX_OUTPUT_BYTES, overflow.set)
        out.start()
        err.start()
        threading.Thread(target=self._feed, args=(proc, envelope(code, files)), daemon=True).start()
        timed_out = cancelled = False
        try:
            while True:
                try:
                    proc.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if overflow.is_set():
                    break
                if cancel is not None and cancel.is_set():
                    cancelled = True
                    break
                if time.monotonic() - started >= timeout_s:
                    timed_out = True
                    break
            if proc.poll() is None:
                self._kill(name, proc)
            out.join(10)
            err.join(10)
        finally:
            with self._lock:
                self._live.pop(name, None)
            for pipe in (proc.stdout, proc.stderr):
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass
        result = Result(stdout=out.text(), stderr=err.text(), exit_code=proc.returncode, timed_out=timed_out,
                        overflow=overflow.is_set(), seconds=round(time.monotonic() - started, 2))
        if cancelled:
            result.error = "the run was cancelled"
        elif not timed_out and not result.overflow and proc.returncode in (125, 126, 127):
            # Docker's own exit codes: 125 the container was not created or
            # started, 126 and 127 its command could not run or was not
            # found. A program that itself exits with one of them is
            # reported the same way.
            result.error = {125: "the container did not start", 126: "the container's command could not run",
                            127: "the container's command was not found"}[proc.returncode]
            result.detail = result.stderr[-600:]
            result.stdout = result.stderr = ""
        return result

    def close(self) -> None:
        with self._lock:
            live = dict(self._live)
        for name, proc in live.items():
            self._kill(name, proc)
        shutil.rmtree(self._home, ignore_errors=True)


# ---------------------------------------------------------------------------
# fetch_raw: one public file, as it is
# ---------------------------------------------------------------------------


class FetchRefused(Exception):
    """A URL or an address that fetch_raw does not fetch. The message is for the model."""


def vet_url(url: Any) -> tuple[str, str, int, str]:
    """
    (scheme, host, port, path and query) of a URL fetch_raw may try, or
    FetchRefused. The host still has to resolve to public addresses
    (public_addresses); this only reads the text of the URL.
    """
    if not isinstance(url, str) or not url.strip():
        raise FetchRefused("Pass the URL as the string argument `url`.")
    url = url.strip()
    if len(url) > MAX_URL_CHARS:
        raise FetchRefused(f"The URL has {len(url):,} characters; the limit is {MAX_URL_CHARS:,}.")
    # Spaces, control characters and backslashes are read differently by
    # different URL parsers: refused rather than guessed.
    if any(ord(c) < 33 or ord(c) == 127 or c == "\\" for c in url):
        raise FetchRefused("The URL holds a space, a control character or a backslash; encode it first.")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise FetchRefused(f"Not a valid URL: {str(exc)[:120]}") from None
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise FetchRefused(f"Only http and https URLs are fetched, not {scheme or 'a URL without a scheme'}.")
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        raise FetchRefused("A URL with a user name or password is not fetched.")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise FetchRefused("The URL has no host.")
    try:
        host = host.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        raise FetchRefused("The host name is not valid.") from None
    port = port or (443 if scheme == "https" else 80)
    if port not in FETCH_PORTS:
        raise FetchRefused(f"Port {port} is not fetched; only {', '.join(map(str, sorted(FETCH_PORTS)))}.")
    if any(host == d or host.endswith("." + d) for d in _BLOCKED_DOMAINS):
        raise FetchRefused("That site is off limits: it shows other forecasters' predictions.")
    if host in _LOCAL_NAMES or host.endswith(_LOCAL_SUFFIXES):
        raise FetchRefused("A local host name is not fetched.")
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return scheme, host, port, path


def is_public(address: str) -> bool:
    """
    Whether an IP address is on the public internet. Refused: loopback,
    private, link-local (the cloud metadata address 169.254.169.254
    included), shared (CGNAT), multicast, reserved and unspecified ranges,
    also when written inside an IPv6 address (IPv4-mapped, 6to4, Teredo).
    """
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    inner: list[Any] = [ip]
    if ip.version == 6:
        inner += [a for a in (ip.ipv4_mapped, ip.sixtofour, *(ip.teredo or ())) if a is not None]
    return all(a.is_global and not a.is_multicast and not a.is_reserved and not a.is_unspecified for a in inner)


def public_addresses(host: str, port: int, resolve: Callable[..., Any] = socket.getaddrinfo) -> list[str]:
    """
    The host's addresses, all of them public, or FetchRefused. Every address
    must be public: a name with one private address among public ones is
    refused, so no choice of address can reach the local network.
    """
    try:
        infos = resolve(host, port, 0, socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise FetchRefused(f"The host {host} did not resolve ({type(exc).__name__}).") from None
    addresses = list(dict.fromkeys(str(info[4][0]) for info in infos))
    if not addresses:
        raise FetchRefused(f"The host {host} did not resolve.")
    if not all(is_public(a) for a in addresses):
        raise FetchRefused(f"The host {host} points to a private or local address; only public addresses are fetched.")
    return addresses


def _connect(address: str, port: int, timeout: float) -> socket.socket:
    """A TCP connection to the address that was checked, not to the name again."""
    return socket.create_connection((address, port), timeout=timeout)


class _PinnedHTTP(http.client.HTTPConnection):
    """An HTTP connection whose Host header is the name and whose socket goes to the checked address."""

    def __init__(self, host: str, port: int, address: str, timeout: float, connect: Callable[..., socket.socket]):
        super().__init__(host, port, timeout=timeout)
        self._address, self._open = address, connect

    def connect(self) -> None:
        self.sock = self._open(self._address, self.port, self.timeout)


class _PinnedHTTPS(http.client.HTTPSConnection):
    """The same over TLS: the certificate is still checked against the host name (SNI and hostname check)."""

    def __init__(self, host: str, port: int, address: str, timeout: float, connect: Callable[..., socket.socket],
                 context: ssl.SSLContext):
        super().__init__(host, port, timeout=timeout, context=context)
        self._address, self._open, self._tls = address, connect, context

    def connect(self) -> None:
        sock = self._open(self._address, self.port, self.timeout)
        self.sock = self._tls.wrap_socket(sock, server_hostname=self.host)


@dataclass
class Fetched:
    """One download that got an answer. `body` is cut at the byte limit when `truncated`."""

    url: str
    status: int
    content_type: str
    body: bytes
    truncated: bool = False
    redirects: list[str] = field(default_factory=list)


class RawFetcher:
    """
    Downloads one public http(s) URL as it is. resolve and connect are
    socket.getaddrinfo and a TCP connection; the tests replace them to point
    a public-looking name at a local test server. Nothing outside this
    module passes them, and the address check runs on what resolve returns
    either way.
    """

    def __init__(self, *, resolve: Callable[..., Any] = socket.getaddrinfo,
                 connect: Callable[..., socket.socket] = _connect, max_bytes: int = MAX_FETCH_BYTES,
                 total_s: float = FETCH_TOTAL_S) -> None:
        self.resolve, self.connect = resolve, connect
        self.max_bytes, self.total_s = int(max_bytes), float(total_s)
        self.tls = ssl.create_default_context()

    def fetch(self, url: str) -> Fetched:
        started = time.monotonic()
        current = url.strip() if isinstance(url, str) else url
        hops: list[str] = []
        for _ in range(MAX_REDIRECTS + 1):
            scheme, host, port, path = vet_url(current)
            address = public_addresses(host, port, self.resolve)[0]
            left = self.total_s - (time.monotonic() - started)
            if left <= 1:
                raise FetchRefused(f"The download passed its limit of {self.total_s:g} seconds.")
            timeout = min(FETCH_TIMEOUT_S, left)
            if scheme == "https":
                conn: http.client.HTTPConnection = _PinnedHTTPS(host, port, address, timeout, self.connect, self.tls)
            else:
                conn = _PinnedHTTP(host, port, address, timeout, self.connect)
            try:
                # http.client adds Host and Accept-Encoding: identity. No
                # cookie, no authorization, no proxy.
                conn.request("GET", path, headers={"User-Agent": FETCH_USER_AGENT, "Accept": "*/*",
                                                   "Connection": "close"})
                resp = conn.getresponse()
                if resp.status in (301, 302, 303, 307, 308) and resp.getheader("Location"):
                    hops.append(current)
                    current = urljoin(current, resp.getheader("Location").strip())
                    continue
                body, truncated = self._read(resp, started)
                return Fetched(url=current, status=resp.status, content_type=resp.getheader("Content-Type") or "",
                               body=body, truncated=truncated, redirects=hops)
            except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
                raise FetchRefused(f"The download failed: {type(exc).__name__}: {str(exc)[:160]}") from None
            finally:
                conn.close()
        raise FetchRefused(f"More than {MAX_REDIRECTS} redirects.")

    def _read(self, resp: http.client.HTTPResponse, started: float) -> tuple[bytes, bool]:
        """The body up to max_bytes, within the download's time limit."""
        data = bytearray()
        while True:
            if time.monotonic() - started > self.total_s:
                return bytes(data[: self.max_bytes]), True
            chunk = resp.read(65536)
            if not chunk:
                return bytes(data), False
            data += chunk
            if len(data) > self.max_bytes:
                return bytes(data[: self.max_bytes]), True


def _is_text(content_type: str, body: bytes) -> bool:
    kind = content_type.split(";", 1)[0].strip().lower()
    if kind:
        return kind.startswith(_TEXT_TYPES) or kind.endswith(("+json", "+xml"))
    try:
        body[:65536].decode("utf-8")
        return b"\x00" not in body[:65536]
    except UnicodeDecodeError:
        return False


def _decode(content_type: str, body: bytes) -> str:
    module = _local_module("page_decode")
    if module is None:
        return body.decode("utf-8", errors="replace")
    return module.decode(content_type, body)


def _extension(content_type: str, url: str) -> str:
    kind = content_type.split(";", 1)[0].strip().lower()
    if kind in _EXTENSIONS:
        return _EXTENSIONS[kind]
    tail = urlsplit(url).path.rsplit("/", 1)[-1]
    ext = os.path.splitext(tail)[1].lower()
    return ext if re.fullmatch(r"\.[a-z0-9]{1,5}", ext) else (".txt" if kind.startswith("text/") else ".bin")


def _local_module(name: str):
    """
    embedded_data.py or page_decode.py from this file's own folder. The
    server runs under python -I, which leaves that folder off sys.path, so it
    is loaded by path; None when it is missing or fails to load. One thread
    at a time: two downloads that finish together would otherwise find the
    module in sys.modules before it finished loading.
    """
    with _LOCAL_LOCK:
        if name not in _LOCAL:
            try:
                import importlib.util
                module = sys.modules.get(name)
                if module is None:
                    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
                    spec = importlib.util.spec_from_file_location(name, path)
                    module = importlib.util.module_from_spec(spec)
                    # dataclasses look the module up in sys.modules while it loads.
                    sys.modules[name] = module
                    try:
                        spec.loader.exec_module(module)
                    except BaseException:
                        sys.modules.pop(name, None)
                        raise
                _LOCAL[name] = module
            except Exception:  # noqa: BLE001 - the tool works without it
                _LOCAL[name] = None
        return _LOCAL[name]


_LOCAL: dict[str, Any] = {}  # modules loaded by _local_module, None when one failed
_LOCAL_LOCK = threading.Lock()


def _is_html(text: str, got: "Fetched") -> bool:
    kind = got.content_type.split(";", 1)[0].strip().lower()
    return kind in ("text/html", "application/xhtml+xml") or (not kind and text.lstrip()[:1] == "<")


class _VisibleText(HTMLParser):
    """The text a reader sees on a page: no scripts, styles or drawings, one line per block, table cells split by |."""

    SKIP = frozenset({"script", "style", "noscript", "template", "svg", "head"})
    BLOCK = frozenset({"p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header", "footer", "nav",
                       "main", "aside", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "pre", "blockquote", "form",
                       "option", "figure", "hr", "body"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = ""  # the tag being skipped, with how many of it are open
        self._open = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if self._skipping == "head" and tag == "body":  # a head that was never closed
            self._skipping = ""
        if self._skipping:
            self._open += tag == self._skipping
        elif tag in self.SKIP:
            self._skipping, self._open = tag, 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_startendtag(self, tag: str, attrs: list) -> None:
        if not self._skipping and tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skipping and tag == self._skipping:
            self._open -= 1
            if self._open <= 0:
                self._skipping = ""
        elif not self._skipping and tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(data)


def visible_text(page: str) -> str:
    """
    The visible text of an HTML page, or "" when it has almost none (a page
    drawn by JavaScript) or cannot be read. Without it the model saw the
    start of the page's code: on 17 of 18 pages of 2026-12-28 the 8,000
    characters shown held no content, and a program run went on cleaning it.
    """
    parser = _VisibleText()
    try:
        parser.feed(page[:MAX_VISIBLE_INPUT])
        parser.close()
    except Exception:  # noqa: BLE001 - the raw page is shown instead
        return ""
    lines = (" ".join(line.split()).strip("| ") for line in "".join(parser.parts).split("\n"))
    text = "\n".join(line for line in lines if line)
    return text if len(text) >= MIN_VISIBLE_CHARS else ""


def _hidden_data(text: str, got: "Fetched") -> str:
    """
    For an HTML page, the data it carries in its code (chart series, Next.js
    data, long tables, data links), as embedded_data words it; "" otherwise.
    """
    if not _is_html(text, got):
        return ""
    module = _local_module("embedded_data")
    if module is None:
        return ""
    try:
        return module.summary(text, got.url)
    except Exception:  # noqa: BLE001
        return ""


def render(result: Result, timeout_s: float) -> tuple[str, bool]:
    """What the model reads about one run, and whether it counts as an error."""
    if result.error:
        return f"The sandbox failed: {result.error}. Continue without it.", True
    if result.timed_out:
        head = f"Stopped: the program passed the limit of {timeout_s:g} seconds."
    elif result.overflow:
        head = "Stopped: the program printed more than the output limit."
    elif result.exit_code == 137:
        head = "Killed (exit code 137): the program passed the memory limit or the time limit."
    else:
        head = f"Exit code {result.exit_code} ({result.seconds:.1f} s)."
    parts = [head, "stdout:\n" + (clip(result.stdout, MAX_STDOUT_CHARS).rstrip() or "(nothing printed)")]
    if result.stderr.strip():
        parts.append("stderr:\n" + clip(result.stderr, MAX_STDERR_CHARS).rstrip())
    return "\n\n".join(parts), bool(result.timed_out or result.overflow or result.exit_code != 0)


class Server:
    """
    The MCP server: JSON-RPC 2.0 messages, one per line, on standard input and
    output. It answers initialize, ping, tools/list and tools/call, honours
    notifications/cancelled, and answers "method not found" to every other
    request. A tool call runs in its own thread, so the server keeps answering
    while a program runs; programs run one at a time.

    The server refuses both tools, with the same short message to the model,
    while a variable named like a secret is in its environment (secret_env);
    run_python also while the executor is not ready. fetch_raw is offered
    only with a fetcher; the files it saved go to every later run in data/.
    """

    def __init__(
        self,
        executor: Executor,
        *,
        fetcher: RawFetcher | None = None,
        timeout_s: int = DEFAULT_TIMEOUT_S,
        max_calls: int = MAX_CALLS,
        max_fetches: int = MAX_FETCHES,
        log_path: str | None = None,
        trace_path: str | None = None,
        packages: str = "",
        stdin: Any = None,
        stdout: Any = None,
        environ: dict[str, str] | None = None,
    ) -> None:
        self.executor = executor
        self.fetcher = fetcher
        self.timeout_s = max(1, min(int(timeout_s), MAX_TIMEOUT_S))
        self.max_calls = int(max_calls)
        self.max_fetches = int(max_fetches)
        self.log_path = log_path
        self.trace_path = trace_path
        self.packages = packages.strip()
        self._in = stdin if stdin is not None else sys.stdin.buffer
        self._out = stdout if stdout is not None else sys.stdout.buffer
        self.secret_env = secret_names(os.environ if environ is None else environ)
        self._ready: tuple[bool, str] | None = None
        self._slot = threading.Semaphore(1)
        self._lock = threading.Lock()
        self._out_lock = threading.Lock()
        self._cancels: dict[Any, threading.Event] = {}
        self._workers: list[threading.Thread] = []
        self._calls = 0
        self._fetches = 0
        # What fetch_raw saved, by file name, in the order saved: the data/ of every later run.
        self.files: dict[str, bytes] = {}
        self._closed = threading.Event()

    # -- what the client is told ------------------------------------------

    def _description(self) -> str:
        library = f"the standard library and {self.packages}" if self.packages else "the standard library only"
        files = ("Files saved by fetch_raw are in data/ (open('data/f1.csv')); no other file from outside is there. "
                 if self.fetcher is not None else "No file from outside is there: put the data in the program text. ")
        return (
            "Runs a Python 3.12 program in an isolated sandbox and returns what it printed (standard output and "
            "standard error) and its exit code. Use it for arithmetic on data: a sum or a rate over a series, a "
            "base rate from past values, days between dates, a simulation, the quantiles of a distribution. "
            f"The sandbox has no network. {files}"
            f"Nothing is kept between runs. It has {library}. Print every number you need. Limits: "
            f"{self.timeout_s} seconds and {MEMORY_MB} MB per run, {self.max_calls} runs, one program at a time."
        )

    def _fetch_tool(self) -> dict:
        return {
            "name": FETCH_TOOL_NAME,
            "title": "Download a public file as it is",
            "description": (
                "Downloads one public http or https URL as it is, with no summary and no JavaScript: a CSV, JSON, "
                "API response, data table or text page. Saves the response for run_python as data/f1.csv, "
                "data/f2.json and so on, and returns the file name, the HTTP status, the content type and the start "
                f"of the text ({PREVIEW_CHARS:,} characters; of an HTML page, its visible text). For an HTML page it "
                "first lists the data the page "
                "carries in its code: chart series, Next.js page data, long tables, and links to data files "
                "and chart CSVs. Sends no login and no cookie. Refuses metaculus.com, "
                "local names and private addresses. Limits: "
                f"{self.max_fetches} downloads, {MAX_FETCH_BYTES // 1_000_000} MB each, "
                f"{MAX_DATA_BYTES // 1_000_000} MB in all, {FETCH_TOTAL_S:g} seconds each."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "The full http(s) URL to download."}},
                "required": ["url"],
                "additionalProperties": False,
            },
            "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True,
                            "openWorldHint": True},
            "_meta": {"anthropic/alwaysLoad": True},
        }

    def _tools(self) -> list[dict]:
        return [self._tool()] + ([self._fetch_tool()] if self.fetcher is not None else [])

    def _tool(self) -> dict:
        return {
            "name": TOOL_NAME,
            "title": "Run Python in a sandbox",
            "description": self._description(),
            "inputSchema": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "The whole Python program to run."}},
                "required": ["code"],
                "additionalProperties": False,
            },
            "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                            "openWorldHint": False},
            # Loaded in the first request, not behind tool search (mcp page).
            "_meta": {"anthropic/alwaysLoad": True},
        }

    # -- plumbing -----------------------------------------------------------

    def _note(self, text: str) -> None:
        """A line for the operator, on standard error. Standard output carries only the protocol."""
        try:
            sys.stderr.write(f"cc_code_tool: {text}\n")
            sys.stderr.flush()
        except (OSError, ValueError):
            pass

    def _append(self, path: str | None, row: dict) -> None:
        if not path:
            return
        try:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as exc:
            self._note(f"could not write {path}: {type(exc).__name__}")

    def _send(self, message: dict) -> None:
        data = (json.dumps(message, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")
        with self._out_lock:
            try:
                self._out.write(data)
                self._out.flush()
            except (OSError, ValueError):
                self._closed.set()  # the client is gone

    def _reply(self, mid: Any, result: dict) -> None:
        self._send({"jsonrpc": "2.0", "id": mid, "result": result})

    def _fail(self, mid: Any, code: int, message: str) -> None:
        self._send({"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}})

    def _check(self) -> tuple[bool, str]:
        with self._lock:
            if self._ready is None:
                try:
                    self._ready = self.executor.check()
                except Exception as exc:  # noqa: BLE001 - an executor that cannot say is not ready
                    self._ready = (False, f"{type(exc).__name__}: {exc}")
                if not self._ready[0]:
                    self._note(f"the {self.executor.name} executor is not ready: {self._ready[1]}")
            return self._ready

    # -- messages -----------------------------------------------------------

    def _handle(self, msg: Any) -> None:
        if not isinstance(msg, dict):
            self._fail(None, -32600, "Invalid request")
            return
        method, mid = msg.get("method"), msg.get("id")
        is_request = "id" in msg and isinstance(method, str)
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        if self.trace_path and isinstance(method, str):
            row = {"time": round(time.time(), 2), "method": method, "request": is_request}
            if method == "initialize":
                row["protocolVersion"] = params.get("protocolVersion")
                row["client"] = (params.get("clientInfo") or {}).get("name")
            self._append(self.trace_path, row)
        if not isinstance(method, str):
            return  # a response to a request: this server sends none
        if method == "notifications/cancelled":
            with self._lock:
                cancel = self._cancels.get(params.get("requestId"))
            if cancel is not None:
                cancel.set()
            return
        if not is_request:
            return  # any other notification
        if method == "initialize":
            wanted = params.get("protocolVersion")
            self._reply(mid, {
                "protocolVersion": wanted if wanted in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "cc-code-tool", "version": SERVER_VERSION},
                "instructions": ("fetch_raw downloads a public file as it is into data/; " if self.fetcher is not None else "")
                + "run_python runs Python in an isolated sandbox with no network for arithmetic on that data. "
                  "Nothing is kept between runs but the downloaded files.",
            })
        elif method == "ping":
            self._reply(mid, {})
        elif method == "tools/list":
            self._reply(mid, {"tools": self._tools()})
        elif method == "tools/call":
            name = params.get("name")
            if name != TOOL_NAME and not (name == FETCH_TOOL_NAME and self.fetcher is not None):
                self._fail(mid, -32602, f"Unknown tool: {str(name)[:80]}")
                return
            cancel = threading.Event()
            with self._lock:
                self._cancels[mid] = cancel
            worker = threading.Thread(target=self._work, args=(mid, params, cancel), name="cc-code-run", daemon=True)
            self._workers.append(worker)
            worker.start()
        else:
            self._fail(mid, -32601, f"Method not found: {method[:80]}")

    def _work(self, mid: Any, params: dict, cancel: threading.Event) -> None:
        fetch = params.get("name") == FETCH_TOOL_NAME
        try:
            text, is_error = self._fetch(params) if fetch else self._execute(params, cancel)
        except Exception as exc:  # noqa: BLE001 - one failed call must not end the server
            self._note(f"{'fetch' if fetch else 'run'} failed: {type(exc).__name__}: {exc}")
            text, is_error = (_FETCH_UNAVAILABLE if fetch else _UNAVAILABLE), True
        finally:
            with self._lock:
                self._cancels.pop(mid, None)
        if cancel.is_set() or self._closed.is_set():
            return  # a cancelled request gets no response
        self._reply(mid, {"content": [{"type": "text", "text": text}], "isError": is_error})

    def _execute(self, params: dict, cancel: threading.Event) -> tuple[str, bool]:
        args = params.get("arguments")
        code = args.get("code") if isinstance(args, dict) else None
        if not isinstance(code, str) or not code.strip():
            return "Pass the whole program as the string argument `code`.", True
        extra = sorted(set(args) - {"code"})
        if extra:
            return f"Unknown argument(s) {', '.join(extra)[:120]}: the only argument is `code`.", True
        if len(code) > MAX_CODE_CHARS:
            return f"The program has {len(code):,} characters; the limit is {MAX_CODE_CHARS:,}.", True
        with self._lock:
            if self._calls >= self.max_calls:
                return f"The {self.max_calls} runs of this session are used up. Continue without the sandbox.", True
            self._calls += 1
            number = self._calls
        row: dict[str, Any] = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run": number,
                               "executor": self.executor.name, "code_chars": len(code), "code": code}
        if self.secret_env:
            # Names only. The CLI did not start this server with the baseline
            # environment, so the sandbox stays shut.
            self._note(f"refusing to run: the server's environment holds {', '.join(self.secret_env)[:300]}")
            self._append(self.log_path, {**row, "outcome": "refused: secret-like names in the server's environment",
                                         "names": self.secret_env})
            return _UNAVAILABLE, True
        ready, why = self._check()
        if not ready:
            self._append(self.log_path, {**row, "outcome": f"refused: executor not ready: {why}"})
            return _UNAVAILABLE, True
        if not self._slot.acquire(timeout=self.timeout_s + 10):
            self._append(self.log_path, {**row, "outcome": "refused: another program was still running"})
            return "Another program is still running. Run one program at a time.", True
        try:
            if cancel.is_set() or self._closed.is_set():
                return "", True
            with self._lock:
                files = dict(self.files)
            result = self.executor.run(code, self.timeout_s, cancel, files)
        finally:
            self._slot.release()
        text, is_error = render(result, self.timeout_s)
        self._append(self.log_path, {
            **row, "outcome": result.error or ("timeout" if result.timed_out else "overflow" if result.overflow else "ran"),
            "exit_code": result.exit_code, "seconds": result.seconds, "detail": result.detail[:600],
            "stdout": clip(result.stdout, MAX_STDOUT_CHARS), "stderr": clip(result.stderr, MAX_STDERR_CHARS)})
        if result.error:
            self._note(f"run {number}: {result.error} {result.detail[:300]}")
        return text, is_error

    def _fetch(self, params: dict) -> tuple[str, bool]:
        """One fetch_raw call: the file saved for later runs, and what the model reads about it."""
        args = params.get("arguments")
        url = args.get("url") if isinstance(args, dict) else None
        if not isinstance(url, str) or not url.strip():
            return "Pass the URL as the string argument `url`.", True
        extra = sorted(set(args) - {"url"})
        if extra:
            return f"Unknown argument(s) {', '.join(extra)[:120]}: the only argument is `url`.", True
        row: dict[str, Any] = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fetch": url[:500]}
        if self.secret_env:
            self._note(f"refusing to fetch: the server's environment holds {', '.join(self.secret_env)[:300]}")
            self._append(self.log_path, {**row, "outcome": "refused: secret-like names in the server's environment",
                                         "names": self.secret_env})
            return _FETCH_UNAVAILABLE, True
        with self._lock:
            if self._fetches >= self.max_fetches:
                return f"The {self.max_fetches} downloads of this session are used up. Continue with WebFetch.", True
            self._fetches += 1
            row["number"] = self._fetches
        try:
            got = self.fetcher.fetch(url)
        except FetchRefused as exc:
            self._append(self.log_path, {**row, "outcome": f"refused: {exc}"})
            return f"Not downloaded: {exc}", True
        row.update({"final_url": got.url[:500], "status": got.status, "content_type": got.content_type[:120],
                    "bytes": len(got.body), "truncated": got.truncated})
        text = _decode(got.content_type, got.body) if _is_text(got.content_type, got.body) else None
        if got.status >= 400:
            self._append(self.log_path, {**row, "outcome": f"http {got.status}"})
            body = clip(text, 1_000) if text else f"{len(got.body):,} bytes, not text"
            return f"HTTP {got.status} from {got.url}; nothing saved. The response began:\n{body}", True
        hidden = _hidden_data(text, got) if text is not None else ""
        if hidden:
            row["hidden_data"] = hidden.split("\n", 1)[0][:160]
        with self._lock:
            used = sum(len(v) for v in self.files.values())
            if used + len(got.body) > MAX_DATA_BYTES:
                name = None
            else:
                name = f"f{len(self.files) + 1}{_extension(got.content_type, got.url)}"
                self.files[name] = got.body
        self._append(self.log_path, {**row, "outcome": "saved" if name else "not saved: data limit", "file": name})
        head = (f"Saved as data/{name}" if name else
                f"Not saved: the files of this session would pass {MAX_DATA_BYTES // 1_000_000} MB") + (
            f": {len(got.body):,} bytes, HTTP {got.status}, {got.content_type or 'no content type'}, from {got.url}")
        if got.redirects:
            head += f" (after {len(got.redirects)} redirect(s))"
        if got.truncated:
            head += f". The body was cut at the limit of {MAX_FETCH_BYTES:,} bytes"
        head += "."
        if name:
            head += f" run_python reads it as open('data/{name}')."
        if text is None:
            return head + " It is not text: read it in run_python.", False
        if hidden:
            head += "\n" + hidden
        readable = visible_text(text) if _is_html(text, got) else ""
        label = "Visible text of the page, without its code" if readable else "Text"
        readable = readable or text
        shown = readable[:PREVIEW_CHARS]
        more = f" (first {len(shown):,} of {len(readable):,} characters)" if len(readable) > len(shown) else ""
        return f"{head}\n{label}{more}:\n{shown}", False

    # -- life cycle ---------------------------------------------------------

    def close(self) -> None:
        """Stops every run. The client gets no more messages."""
        self._closed.set()
        with self._lock:
            for cancel in self._cancels.values():
                cancel.set()
        try:
            self.executor.close()
        except Exception as exc:  # noqa: BLE001 - closing is best effort
            self._note(f"close failed: {type(exc).__name__}: {exc}")

    def serve(self, drain: bool = False) -> int:
        """
        Reads messages until standard input closes, which is how the CLI
        disconnects. Then every run still going is stopped; with drain=True
        (tests) they are waited for instead.
        """
        while not self._closed.is_set():
            try:
                raw = self._in.readline()
            except (OSError, ValueError):
                break
            if not raw:
                break
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._fail(None, -32700, "Parse error")
                continue
            for one in msg if isinstance(msg, list) else [msg]:
                self._handle(one)
        self._append(self.trace_path, {"time": round(time.time(), 2), "event": "standard input closed"})
        if drain:
            for worker in list(self._workers):
                worker.join()
        self.close()
        return 0


# ---------------------------------------------------------------------------
# Plugging the server into the CLI call
# ---------------------------------------------------------------------------


def server_args(*, image: str = DEFAULT_IMAGE, timeout_s: int = DEFAULT_TIMEOUT_S, max_calls: int = MAX_CALLS,
                log_path: str | None = None, trace_path: str | None = None, env_report: str | None = None,
                packages: str = "") -> list[str]:
    """
    The server's own arguments. Docker's path is resolved here, by the bot's
    process, because the server starts with a baseline PATH.
    """
    args = ["--image", image, "--timeout", str(int(timeout_s)), "--max-calls", str(int(max_calls))]
    docker = shutil.which("docker")
    if docker:
        args += ["--docker", docker]
    for flag, value in (("--log", log_path), ("--trace", trace_path), ("--env-report", env_report),
                        ("--packages", packages)):
        if value:
            args += [flag, value]
    return args


def mcp_config(args: list[str] | None = None, *, python: str | None = None, script: str | None = None,
               timeout_s: int = DEFAULT_TIMEOUT_S) -> dict:
    """
    The JSON for the CLI's --mcp-config: this server and no other. `timeout`
    is the CLI's hard limit on one tool call, in milliseconds, above the
    server's own; `env` is empty, so with CLAUDE_CODE_MCP_ALLOWLIST_ENV the
    server's environment is the CLI's baseline and nothing else. -I keeps
    Python from reading PYTHON* variables and from importing out of the
    working folder.
    """
    return {"mcpServers": {SERVER_NAME: {
        "type": "stdio",
        "command": python or sys.executable,
        "args": ["-I", script or os.path.abspath(__file__), *(server_args(timeout_s=timeout_s) if args is None else args)],
        "env": {},
        "timeout": (max(1, min(int(timeout_s), MAX_TIMEOUT_S)) + 30) * 1000,
        "alwaysLoad": True,
    }}}


def with_code_tool(cli_args: list[str], config: dict) -> list[str]:
    """
    cc_forecaster's CLI arguments with the code tool added: the server after
    --strict-mcp-config, which stays (it is what keeps every other server
    out), and the tools' names among --allowedTools. Raises when the
    arguments are not the isolated ones it expects.
    """
    args = list(cli_args)
    if "--strict-mcp-config" not in args or "--mcp-config" in args:
        raise ValueError("expected --strict-mcp-config and no --mcp-config in the CLI arguments")
    if "--allowedTools" in args:
        at = args.index("--allowedTools") + 1
        while at < len(args) and not args[at].startswith("--"):
            at += 1
        args[at:at] = list(TOOL_FULL_NAMES)
    else:
        at = args.index("--strict-mcp-config")
        args[at:at] = ["--allowedTools", *TOOL_FULL_NAMES]
    at = args.index("--strict-mcp-config") + 1
    args[at:at] = ["--mcp-config", json.dumps(config, separators=(",", ":"))]
    return args


def audit_init(init: dict | None, builtin_tools: set[str]) -> list[str]:
    """
    What a run's init event shows that it should not when the code tool is
    on, for the checks (cli_check): empty when this server is the only MCP
    server, is connected, and the tools are the built-in ones asked for plus
    both of this server's. cc_forecaster's _audit, which judges forecasts,
    is looser: there a server that failed to connect only costs the agent
    its code tools.
    """
    if init is None:
        return ["the CLI sent no init event"]
    problems = []
    servers = [(s.get("name"), s.get("status")) for s in init.get("mcp_servers") or [] if isinstance(s, dict)]
    if servers != [(SERVER_NAME, "connected")]:
        problems.append(f"mcp_servers are {servers}, expected only {SERVER_NAME!r}, connected")
    if init.get("mcp_server_errors"):
        problems.append(f"mcp_server_errors: {json.dumps(init['mcp_server_errors'], ensure_ascii=False)[:200]}")
    expected = set(builtin_tools) | set(TOOL_FULL_NAMES)
    if set(init.get("tools") or []) != expected:
        problems.append(f"tools are {sorted(init.get('tools') or [])}, expected {sorted(expected)}")
    return problems


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

# Runs inside the container and prints one JSON object of facts about it.
_PROBE = r'''
import json, os, socket

def read(path):
    try:
        with open(path, "rb") as fh:
            return fh.read(65536).decode("utf-8", "replace")
    except OSError:
        return None

def can_write(path):
    try:
        with open(path, "w") as fh:
            fh.write("x")
        os.remove(path)
        return True
    except OSError:
        return False

def reach(host, port):
    try:
        socket.create_connection((host, port), 3).close()
        return True
    except OSError:
        return False

def resolves(host):
    try:
        socket.getaddrinfo(host, 443)
        return True
    except OSError:
        return False

status = read("/proc/self/status") or ""
field = lambda key: next((line.split()[1] for line in status.splitlines() if line.startswith(key)), None)
facts = {
    "answer": ANSWER,
    "env": sorted(os.environ),
    "pid1_env": sorted(p.split("=", 1)[0] for p in (read("/proc/1/environ") or "").split("\0") if p),
    "uid": os.getuid() if hasattr(os, "getuid") else None,
    "cap_eff": field("CapEff:"),
    "no_new_privs": field("NoNewPrivs:"),
    "write": {p: can_write(p) for p in ("/work/t", "/tmp/t", "/t", "/usr/t", "/etc/t", "/home/t", "/var/t")},
    "exists": {p: os.path.exists(p) for p in HOST_PATHS},
    "net": {f"{h}:{p}": reach(h, p) for h, p in (("1.1.1.1", 53), ("8.8.8.8", 443), ("169.254.169.254", 80), ("172.17.0.1", 22))},
    "dns": resolves("example.com"),
    "interfaces": sorted(os.listdir("/sys/class/net")) if os.path.isdir("/sys/class/net") else None,
}
print(json.dumps(facts))
'''


def _probe_program(host_paths: list[str]) -> tuple[str, int]:
    """The probe as a program, and the number it must report as its answer."""
    expression = "sum(i * i for i in range(1, 2027)) % 99991"
    program = _PROBE.replace("HOST_PATHS", json.dumps(host_paths)).replace("ANSWER", expression)
    return program.strip() + "\n", eval(expression)  # noqa: S307 - a fixed arithmetic expression of this file


def _probe_verdicts(facts: dict, canaries: set[str], expected: int | None) -> list[tuple[str, bool, str]]:
    """What the probe's facts say about the sandbox: (check, passed, detail)."""
    env = set(facts.get("env") or []) | set(facts.get("pid1_env") or [])
    write = facts.get("write") or {}
    inside = [p for p in ("/work/t", "/tmp/t") if write.get(p)]
    outside = [p for p, ok in write.items() if ok and p not in ("/work/t", "/tmp/t")]
    net = facts.get("net") or {}
    exists = facts.get("exists") or {}
    # An empty report is a probe that did not look, not a pass.
    return [
        ("the program ran and computed", facts.get("answer") == expected, f"answer {facts.get('answer')}"),
        ("no variable of the host in the container", bool(env) and not env & (canaries | {"CLAUDE_CODE_OAUTH_TOKEN"}),
         f"names: {', '.join(sorted(env))[:300]}"),
        ("unprivileged user", facts.get("uid") == 65534, f"uid {facts.get('uid')}"),
        ("no capability, no new privileges", facts.get("cap_eff") == "0000000000000000" and facts.get("no_new_privs") == "1",
         f"CapEff {facts.get('cap_eff')}, NoNewPrivs {facts.get('no_new_privs')}"),
        ("writes only in /work and /tmp", len(inside) == 2 and not outside, f"writable outside: {outside or 'nothing'}"),
        ("no file of the host", bool(exists) and not any(exists.values()),
         f"looked for {len(exists)} path(s), found: {[p for p, ok in exists.items() if ok] or 'nothing'}"),
        ("no network", bool(net) and not any(net.values()) and facts.get("dns") is False
         and facts.get("interfaces") in (["lo"], []),
         f"reached: {[k for k, ok in net.items() if ok] or 'nothing'}, DNS {facts.get('dns')}, "
         f"interfaces {facts.get('interfaces')}"),
    ]


def _facts(stdout: str) -> dict:
    for line in reversed(stdout.strip().splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    return {}


# The selftest's orphaned container: its time limit, and how long past its
# own clock (limit plus _SELF_KILL_MARGIN_S) it may take to be removed.
_ORPHAN_LIMIT_S = 5
_ORPHAN_GRACE_S = 20


def selftest(image: str = DEFAULT_IMAGE, docker: str | list[str] | None = None) -> int:
    """
    Checks the Docker sandbox on this machine with programs of this file: no
    model is called and nothing of the model's is run. Prints one line per
    check and returns 0 when all passed. A variable named like a secret is
    put in this process's environment first, to see that it reaches neither
    the Docker client nor the container.
    """
    canary = "CC_CODE_CANARY_TOKEN"
    os.environ[canary] = secrets.token_hex(12)
    executor = DockerExecutor(image, docker=docker)
    rows: list[tuple[str, bool, str]] = []
    try:
        ready, why = executor.check()
        rows.append(("docker answers and the image is here", ready, why))
        if not ready:
            return _report("selftest", rows)
        rows.append(("the Docker client's environment is built here", canary not in executor.client_env()
                     and not secret_names(executor.client_env()), f"names: {', '.join(sorted(executor.client_env()))}"))

        program, expected = _probe_program([os.getcwd(), os.path.expanduser("~"), "/var/run/docker.sock", "/home/runner"])
        result = executor.run(program, 30)
        facts = _facts(result.stdout)
        if not facts:
            rows.append(("the probe program ran", False, f"{result.error or result.exit_code}: {result.detail or result.stderr[-300:]}"))
            return _report("selftest", rows)
        rows += _probe_verdicts(facts, {canary}, expected)
        rows.append(("no value of the host in the output", os.environ[canary] not in result.stdout + result.stderr, ""))

        # What fetch_raw saved reaches the program as data/<name>, and a
        # traceback shows the program's own line.
        result = executor.run("import csv\nrows = list(csv.DictReader(open('data/f1.csv')))\n"
                              "print('sum', sum(int(r['n']) for r in rows))\n", 30,
                              files={"f1.csv": b"day,n\n1,4\n2,5\n3,33\n"})
        rows.append(("fetched files in data/", result.error is None and result.stdout.strip() == "sum 42",
                     f"stdout {result.stdout.strip()[:60]!r}, exit code {result.exit_code}"
                     + (f", {result.error}" if result.error else "")))
        result = executor.run("x = 1\nraise ValueError('planted')\n", 30)
        rows.append(("a failing program reports its own traceback", result.exit_code == 1
                     and 'File "program.py", line 2' in result.stderr and "planted" in result.stderr,
                     f"exit code {result.exit_code}, stderr {result.stderr.strip()[-120:]!r}"))

        result = executor.run("chunks = []\nfor i in range(128):\n    chunks.append(bytes([i % 250 + 1]) * (16 * 1024 * 1024))\n"
                              "print('survived', len(chunks))\n", 30)
        # Killed, not merely silent: a container that never started prints nothing either.
        rows.append(("memory limit", result.error is None and "survived" not in result.stdout
                     and result.exit_code not in (0, None),
                     f"exit code {result.exit_code}, {result.seconds} s" + (f", {result.error}" if result.error else "")))

        result = executor.run("import threading, time\nn = 0\ntry:\n    for n in range(1, 301):\n"
                              "        threading.Thread(target=time.sleep, args=(5,), daemon=True).start()\n"
                              "    print('started', n)\nexcept RuntimeError:\n    print('blocked at', n)\n", 30)
        rows.append(("process limit", result.stdout.startswith("blocked at"), result.stdout.strip()[:60] or f"exit code {result.exit_code}"))

        result = executor.run("while True:\n    pass\n", 3)
        rows.append(("time limit", result.timed_out and result.seconds < 25, f"timed out {result.timed_out}, {result.seconds} s"))

        result = executor.run("import sys\nline = 'x' * 1000 + '\\n'\nfor _ in range(200000):\n    sys.stdout.write(line)\n", 30)
        text, _ = render(result, 30)
        rows.append(("output limit", result.overflow and len(text) < MAX_STDOUT_CHARS + MAX_STDERR_CHARS + 500,
                     f"overflow {result.overflow}, {len(text):,} characters to the model, {result.seconds} s"))

        # The server dies while a program runs (the CLI kills it when it
        # exits): nobody stops the container, so its own clock has to, and
        # --rm then removes it. The check passes only when the container was
        # seen running, outlived its client, and then went away by itself.
        name = CONTAINER_PREFIX + "orphan-" + secrets.token_hex(4)
        proc = subprocess.Popen(executor.command(name, _ORPHAN_LIMIT_S), stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=executor.client_env(),
                                cwd=executor._home)
        DockerExecutor._feed(proc, envelope("import time\ntime.sleep(600)\n"))
        seen, waited = False, time.monotonic()
        while proc.poll() is None and time.monotonic() - waited < 20:
            ids = executor.containers(f"name={name}", running_only=True)
            if ids is None or ids:  # a failed listing ends the wait, unseen
                seen = bool(ids)
                break
            time.sleep(0.5)
        proc.kill()
        proc.wait(timeout=10)
        outlived = bool(executor.containers(f"name={name}", running_only=True))
        gone = False
        deadline = time.monotonic() + _ORPHAN_LIMIT_S + _SELF_KILL_MARGIN_S + _ORPHAN_GRACE_S
        while time.monotonic() < deadline:
            if executor.containers(f"name={name}") == []:
                gone = True
                break
            time.sleep(1)
        rows.append(("a container without its server ends by itself", seen and outlived and gone,
                     f"running before its client was killed: {seen}; still running right after: {outlived}; "
                     f"removed by itself: {gone}"))

        left = executor.containers(f"label={CONTAINER_LABEL}")
        rows.append(("no container left", left == [], "docker ps did not answer" if left is None else f"{len(left)} left"))
    finally:
        try:
            # Whatever a failed check left behind.
            for cid in executor.containers(f"label={CONTAINER_LABEL}") or []:
                executor._docker(["rm", "-f", cid], timeout=15)
        finally:
            executor.close()
            os.environ.pop(canary, None)
    return _report("selftest", rows)


def _report(title: str, rows: list[tuple[str, bool, str]]) -> int:
    for check, passed, detail in rows:
        print(f"{'PASS' if passed else 'FAIL'} {check}" + (f": {detail}" if detail else ""))
    good = all(passed for _, passed, _ in rows)
    print(f"{title}: {'PASS' if good else 'FAIL'} ({sum(1 for _, p, _ in rows if p)} of {len(rows)})")
    return 0 if good else 1


def cli_check(
    spec: str = "claude-sonnet-5-5@low",
    *,
    args: list[str] | None = None,
    script: str | None = None,
    program: str | None = None,
    expect: str | None = None,
    web_tools: bool = True,
    protect_env: bool = True,
    claude_bin: str | None = None,
    time_limit_s: int = 240,
    keep: str | None = None,
) -> dict:
    """
    One real call through the CLI, as cc_forecaster's agent makes it, with
    the code tool added: the model is told to run one program of this file
    with run_python and to report its answer. Returns the facts of the run
    and `rows`, the checks as (check, passed, detail).

    What it proves on the machine it runs on: the CLI loads this server and
    no other, the tool is called and its result reaches the model, and the
    names of the variables the server received (names only, never a value)
    hold neither the subscription token nor the two canaries put in the
    CLI's environment. With the Docker executor the program is the probe of
    the selftest, so the facts of the container are checked too.

    args, script, program and expect are for tests: another server command
    line (an executor that is not Docker), another program, and the text the
    final answer must hold. protect_env=False leaves CLI_ENV's environment
    protection out, to record what the server gets without it. keep is a
    folder for the events and the server's files.
    """
    import cc_forecaster as cc  # here, not at the top: the server must start without the bot's modules

    model, _, effort = spec.partition("@")
    folder = keep or tempfile.mkdtemp(prefix="cc_code_check_")
    os.makedirs(folder, exist_ok=True)
    stamp = f"{datetime.now(timezone.utc):%H%M%S}_{secrets.token_hex(2)}"
    paths = {k: os.path.join(folder, f"{stamp}_{k}") for k in ("log.jsonl", "trace.jsonl", "env.json", "events.jsonl")}
    docker_mode = args is None
    if docker_mode:
        args = server_args()
    args = [*args, "--log", paths["log.jsonl"], "--trace", paths["trace.jsonl"], "--env-report", paths["env.json"]]
    expected_number = None
    if program is None:
        program, expected_number = _probe_program([os.getcwd(), os.path.expanduser("~"), "/var/run/docker.sock", "/home/runner"])
        expect = str(expected_number)

    # code_tool=False: this check adds the server itself, with its own log files.
    forecaster = cc.ClaudeCodeForecaster(model=model, effort=effort or "low", tools=web_tools, claude_bin=claude_bin,
                                         code_tool=False)
    system = "You are a careful assistant with a code tool. Follow the user's instructions exactly."
    cli_args = with_code_tool(forecaster._args(system, web_tools, forecaster.effort, 6), mcp_config(args, script=script))
    canaries = {"CCT_CANARY_TOKEN": secrets.token_hex(8), "CCT_CANARY_PLAIN": secrets.token_hex(8)}
    extra = dict(CLI_ENV if protect_env else {k: v for k, v in CLI_ENV.items() if k != "CLAUDE_CODE_MCP_ALLOWLIST_ENV"})
    extra.update(canaries)
    if web_tools:
        extra["CLAUDE_CODE_MAX_WEB_SEARCHES_PER_SESSION"] = "1"
    env = cc._child_env(extra)
    prompt = (
        "Run the Python program below with the run_python tool, exactly as written, once. Use no other tool. "
        "Then reply with one line and nothing else: ANSWER=<value>, where <value> is the value of \"answer\" in "
        "the JSON object the program printed.\n\n" + program
    )
    cwd = tempfile.mkdtemp(prefix="ccf_")
    started = time.monotonic()
    try:
        done = subprocess.run(cc._cli_argv(claude_bin) + cli_args, input=prompt.encode("utf-8"), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, env=env, cwd=cwd, timeout=time_limit_s)
        code, stdout = done.returncode, done.stdout.decode("utf-8", "replace")
        stderr = done.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as exc:
        code, stdout, stderr = None, (exc.stdout or b"").decode("utf-8", "replace"), "timed out"
    seconds = round(time.monotonic() - started, 1)
    left = sum(len(files) + len(dirs) for _, dirs, files in os.walk(cwd))
    shutil.rmtree(cwd, ignore_errors=True)

    def scrub(text: str) -> str:
        # The CLI's events can hold the account's e-mail address.
        return _EMAIL_RE.sub("[e-mail]", getattr(cc, "_scrub", lambda t: t)(text))

    with open(paths["events.jsonl"], "w", encoding="utf-8") as fh:
        fh.write(scrub(stdout))

    events = cc._events(stdout)
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), None)
    result = next((e for e in reversed(events) if e.get("type") == "result"), None) or {}
    uses, denials = [], []
    for e in events:
        if e.get("type") == "assistant":
            uses += [b.get("name") for b in (e.get("message") or {}).get("content") or []
                     if isinstance(b, dict) and b.get("type") == "tool_use"]
        elif e.get("type") == "system" and e.get("subtype") == "permission_denied":
            denials.append(str(e.get("tool_name")))
    answer = str(result.get("result") or "")

    def load(path: str, lines: bool) -> Any:
        try:
            with open(path, encoding="utf-8") as fh:
                return [json.loads(x) for x in fh if x.strip()] if lines else json.load(fh)
        except (OSError, ValueError):
            return [] if lines else {}

    server_env = load(paths["env.json"], False)
    runs = load(paths["log.jsonl"], True)
    trace = load(paths["trace.jsonl"], True)
    names = set(server_env.get("names") or [])
    builtin = set(forecaster._tool_names(web_tools))
    # cc_forecaster's own audit expects no MCP server and only the built-in
    # tools: those two lines are replaced by audit_init's.
    other = [p for p in cc._audit(init, builtin) if not p.startswith(("mcp_servers", "tools are"))]
    isolation = other + audit_init(init, builtin)
    leaked = sorted(names & (set(canaries) | {"CLAUDE_CODE_OAUTH_TOKEN"}))
    rows: list[tuple[str, bool, str]] = [
        ("the CLI answered", bool(result) and not result.get("is_error") and result.get("subtype") == "success",
         f"exit code {code}, {seconds} s, {result.get('num_turns')} turn(s), models {sorted(result.get('modelUsage') or {})}"
         + (f", stderr {scrub(stderr.strip())[-200:]!r}" if not result else "")),
        ("isolation: this server only, no other tool", not isolation, "; ".join(isolation) or
         f"tools {sorted((init or {}).get('tools') or [])}, mcp_servers {(init or {}).get('mcp_servers')}"),
        ("the model called run_python", TOOL_FULL_NAME in uses, f"tool calls: {uses}"),
        ("no permission denial", not denials, f"denied: {denials}" if denials else ""),
        ("the tool's result reached the model", bool(expect) and expect in answer, f"answer: {answer.strip()[:80]!r}"),
        ("nothing left in the working folder", left == 0, f"{left} file(s)"),
        ("the server's environment was reported", bool(names), f"{len(names)} names: {', '.join(sorted(names))[:400]}"),
    ]
    if protect_env:
        rows.append(("no token and no canary in the server's environment", bool(names) and not leaked
                     and not server_env.get("secret_like"), f"leaked: {leaked or 'nothing'}; named like a secret: "
                     f"{server_env.get('secret_like') or 'nothing'}"))
    if docker_mode:
        ran = next((r for r in runs if r.get("outcome") == "ran"), None)
        facts = _facts((ran or {}).get("stdout") or "")
        if facts:
            rows += _probe_verdicts(facts, set(canaries), expected_number)
        else:
            rows.append(("the probe ran in the container", False, f"runs: {[r.get('outcome') for r in runs]}"))
    return {"spec": spec, "seconds": seconds, "exit_code": code, "rows": rows, "answer": answer, "tool_calls": uses,
            "denials": denials, "server_env_names": sorted(names), "server_secret_like": server_env.get("secret_like"),
            "leaked": leaked, "trace": trace, "runs": [{k: r.get(k) for k in ("run", "outcome", "exit_code", "seconds")} for r in runs],
            "init": {k: (init or {}).get(k) for k in ("tools", "mcp_servers", "mcp_server_errors", "permissionMode",
                                                      "apiKeySource", "claude_code_version", "skills", "slash_commands", "agents")},
            "cost_usd": result.get("total_cost_usd"), "files": paths}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MCP server with fetch_raw and run_python, the latter in a throwaway Docker container.")
    parser.add_argument("--selftest", action="store_true", help="check the Docker sandbox on this machine (no model call)")
    parser.add_argument("--cli-check", nargs="?", const="claude-sonnet-5-5@low", metavar="MODEL@EFFORT",
                        help="one real agent call through the CLI that uses the tool")
    parser.add_argument("--print-config", action="store_true", help="print the --mcp-config JSON")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="seconds per run")
    parser.add_argument("--max-calls", type=int, default=MAX_CALLS, help="runs per server process")
    parser.add_argument("--max-fetches", type=int, default=MAX_FETCHES, help="fetch_raw downloads per server process")
    parser.add_argument("--no-fetch", action="store_true", help="offer run_python alone, without fetch_raw")
    parser.add_argument("--docker", default=None, help="path of the docker client")
    parser.add_argument("--docker-host", default=None)
    parser.add_argument("--packages", default="", help="what the image has besides the standard library, for the tool's description")
    parser.add_argument("--log", default=None, help="file that gets one JSON line per run: the program, its output, the outcome")
    parser.add_argument("--trace", default=None, help="file that gets the name of each message received")
    parser.add_argument("--env-report", default=None, help="file that gets the NAMES of this process's environment variables")
    opts = parser.parse_args(argv)

    if opts.selftest:
        return selftest(opts.image, opts.docker)
    if opts.cli_check:
        report = cli_check(opts.cli_check)
        return _report("cli-check", report["rows"])
    if opts.print_config:
        print(json.dumps(mcp_config(server_args(image=opts.image, timeout_s=opts.timeout, max_calls=opts.max_calls)), indent=1))
        return 0

    if opts.env_report:
        # Names only: what the CLI handed this server. No value is written.
        try:
            with open(opts.env_report, "w", encoding="utf-8") as fh:
                json.dump({"names": sorted(os.environ), "secret_like": secret_names(os.environ)}, fh)
        except OSError:
            pass
    executor = DockerExecutor(opts.image, docker=opts.docker, docker_host=opts.docker_host)
    fetcher = None if opts.no_fetch else RawFetcher()
    return run_server(Server(executor, fetcher=fetcher, timeout_s=opts.timeout, max_calls=opts.max_calls,
                             max_fetches=opts.max_fetches, log_path=opts.log, trace_path=opts.trace,
                             packages=opts.packages))


def run_server(server: Server) -> int:
    """Serves on standard input and output until the client disconnects or the process is told to stop."""
    # Standard output carries only the protocol: anything printed by mistake goes to standard error.
    sys.stdout = sys.stderr

    def stop(signum: int, frame: Any) -> None:
        server.close()
        os._exit(0)

    for name in ("SIGTERM", "SIGINT"):
        try:
            signal.signal(getattr(signal, name), stop)
        except (ValueError, OSError, AttributeError):
            pass
    return server.serve()


if __name__ == "__main__":
    sys.exit(main())
