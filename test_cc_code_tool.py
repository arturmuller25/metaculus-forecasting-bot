"""
Offline checks of cc_code_tool.py (fetch_raw and run_python) and of
CC_CODE_TOOL in cc_forecaster.py. No model call and no request outside this
machine: fetch_raw's downloads go to a local HTTP server behind a made-up
public name, and the Claude Code CLI is a stand-in script written by this
file that starts the real MCP server the way the CLI would. .env is not
loaded; placeholders stand in for the keys.

    uv run python test_cc_code_tool.py

1. fetch_raw refuses what it must (schemes, local names, private and
   metadata addresses, credentials in the URL, Metaculus, odd ports)
2. fetch_raw downloads from the test server: only the fixed headers, no
   proxy, redirects checked again, the byte limit
3. the MCP server: both tools listed, the fetched file handed to the next
   run, refusals, limits, and both tools shut by a secret in its environment
4. the container's bootstrap program, run here with this Python
5. the CLI arguments and environment: the server only with CC_CODE_TOOL=1,
   for the agent only, and off when the workflow's selftest failed
6. the system prompt: word for word the old one without the tool, the API
   agent's step 4 with it
7. the isolation audit with and without the tool
8. end to end: the real cc_forecaster with a stand-in CLI that starts the
   real server, also when the CLI would hand the server the token
9. the Docker selftest, only where Docker is installed (the runner)
10. no en or em dash in the changed files
"""

from __future__ import annotations

import ast
import asyncio
import http.server
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SECRET_NAMES = ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "OPENROUTER_FALLBACK_KEY", "ANTHROPIC_API_KEY",
                "ASKNEWS_API_KEY", "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "EXA_API_KEY", "PERPLEXITY_API_KEY",
                "CLAUDE_CODE_OAUTH_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")
CONFIG_NAMES = ("CC_CODE_TOOL", "CC_CODE_TOOL_SELFTEST", "CC_CODE_LOG", "CC_CALL_LOG", "CC_HOLD_FILE", "CLAUDE_BIN",
                "CC_NOT_BEFORE", "CC_MAX_UTILIZATION", "CC_EVENTS_DIR", "GITHUB_ACTIONS", "HTTP_PROXY", "HTTPS_PROXY",
                "http_proxy", "https_proxy")
for _name in SECRET_NAMES + CONFIG_NAMES:
    os.environ.pop(_name, None)
WORK = tempfile.mkdtemp(prefix="test_cc_code_")
os.environ.update({"CC_CALL_LOG": os.path.join(WORK, "cc_calls.jsonl"), "CC_HOLD_FILE": os.path.join(WORK, "hold.json")})

import cc_code_tool as ct  # noqa: E402
import cc_forecaster as cc  # noqa: E402

DASHES = chr(0x2013) + chr(0x2014)
failures = 0


def check(label, got, want) -> None:
    global failures
    ok = got == want
    failures += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}: {got}" + ("" if ok else f"   expected {want}"))


def refused(fetcher: ct.RawFetcher, url: str) -> str:
    """The refusal's message, or "FETCHED" when the URL was fetched."""
    try:
        fetcher.fetch(url)
    except ct.FetchRefused as exc:
        return str(exc)
    return "FETCHED"


# ---------------------------------------------------------------------------
# A local HTTP server, reached through the made-up name public.test
# ---------------------------------------------------------------------------

SEEN: list[dict] = []
CSV = b"day,n\n1,4\n2,5\n3,33\n"
# A tracker page whose numbers are only in its chart script, plus a Datawrapper embed.
CHART_PAGE = (
    "<html><body><p>Approval tracker</p><script>Highcharts.chart('c', {series: [{name: 'Approve', data: ["
    + ",".join(f"[Date.UTC(2026, 9, {d}), {40 + d / 10}]" for d in range(1, 21))
    + "]}]});</script><iframe src='https://datawrapper.dwcdn.net/Ab1Cd/4/'></iframe></body></html>"
).encode()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        SEEN.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}})
        routes = {
            "/data.csv": (200, {"Content-Type": "text/csv; charset=utf-8"}, CSV),
            "/data.json": (200, {"Content-Type": "application/json"}, b'{"value": 41}'),
            "/to-private": (302, {"Location": "http://127.0.0.1:8080/data.csv"}, b""),
            "/to-metadata": (302, {"Location": "http://169.254.169.254/latest/meta-data/"}, b""),
            "/to-public": (302, {"Location": "/data.csv"}, b""),
            "/loop": (302, {"Location": "/loop"}, b""),
            "/big": (200, {"Content-Type": "text/plain"}, b"x" * 300_000),
            "/missing": (404, {"Content-Type": "text/plain"}, b"no such series"),
            "/blob": (200, {"Content-Type": "application/octet-stream"}, bytes(range(256)) * 4),
            "/tracker": (200, {"Content-Type": "text/html; charset=utf-8"}, CHART_PAGE),
        }
        status, headers, body = routes.get(self.path.split("?")[0], (404, {}, b""))
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


HTTPD = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
PORT = HTTPD.server_address[1]
threading.Thread(target=HTTPD.serve_forever, daemon=True).start()
PUBLIC_IP = "93.184.216.34"


def fake_resolve(host, port, *args, **kwargs):
    """public.test is a public address; anything else resolves for real (IP literals do not touch the network)."""
    if host == "public.test":
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC_IP, port))]
    if host in ("2130706433", "0x7f.1", "rebind.test"):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]
    if host == "mixed.test":
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC_IP, port)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.7", port))]
    return socket.getaddrinfo(host, port, *args, **kwargs)


CONNECTED: list[str] = []


def fake_connect(address, port, timeout):
    """Only the checked public address is let through, to the local test server."""
    CONNECTED.append(address)
    if address != PUBLIC_IP:
        raise AssertionError(f"connected to {address}, which the address check should have refused")
    return socket.create_connection(("127.0.0.1", PORT), timeout=timeout)


def no_resolve(*args, **kwargs):
    raise AssertionError("resolved a URL that its text alone should have refused")


def part_1() -> None:
    print("\n1. fetch_raw refuses")
    text_only = ct.RawFetcher(resolve=no_resolve, connect=fake_connect)
    cases = {
        "file:///etc/passwd": "Only http and https",
        "ftp://example.com/x.csv": "Only http and https",
        "gopher://example.com/": "Only http and https",
        "example.com/data.csv": "Only http and https",
        "http://localhost:8080/": "local host name",
        "http://LOCALHOST./": "local host name",
        "http://api.localhost/": "local host name",
        "http://printer.local/": "local host name",
        "http://metadata.google.internal/": "local host name",
        "http://user:pw@example.com/": "user name or password",
        "http://token@example.com/": "user name or password",
        "https://www.metaculus.com/questions/1/": "off limits",
        "https://metaculus.com/api/posts/": "off limits",
        "https://forecast.agenticlearning.ai/metaculus": "off limits",
        "https://hugo0.com/oracle/": "off limits",
        "http://example.com:22/": "Port 22",
        "http://example.com:6379/": "Port 6379",
        "http://exa mple.com/": "space",
        "http://example.com\\@127.0.0.1/": "backslash",
    }
    got = {url: (want if want in (message := refused(text_only, url)) else message) for url, want in cases.items()}
    check("1a. refused from the URL's text alone, before any lookup", got, cases)

    real = ct.RawFetcher(connect=fake_connect)
    private = ["http://127.0.0.1/", "http://127.1.2.3:8080/", "http://[::1]/", "http://10.1.2.3/", "http://172.16.5.4/",
               "http://192.168.0.10/", "http://169.254.169.254/latest/meta-data/", "http://100.64.0.1/",
               "http://0.0.0.0/", "http://[::ffff:127.0.0.1]/", "http://[::ffff:169.254.169.254]/", "http://[fe80::1]/",
               "http://[fd00::1]/", "http://224.0.0.1/", "http://240.0.0.1/"]
    CONNECTED.clear()
    outcomes = {url: refused(real, url) for url in private}
    check("1b. loopback, private, link-local, metadata, CGNAT, mapped and odd spellings refused",
          {u: ("private" in m or "did not resolve" in m) for u, m in outcomes.items()}, {u: True for u in private})
    check("1c. no connection was opened for any of them", CONNECTED, [])
    mixed = ct.RawFetcher(resolve=fake_resolve, connect=fake_connect)
    check("1d. a name with one private address among public ones", "private" in refused(mixed, "http://mixed.test/"), True)
    check("1e. odd spellings of 127.0.0.1, as a resolver reads them, refused after the lookup",
          ["private" in refused(mixed, u) for u in ("http://2130706433/", "http://0x7f.1/", "http://rebind.test/")],
          [True, True, True])
    check("1f. still no connection", CONNECTED, [])
    check("1g. is_public", [ct.is_public(a) for a in ("8.8.8.8", PUBLIC_IP, "2606:4700:4700::1111", "127.0.0.1",
                                                      "10.0.0.1", "169.254.169.254", "::1", "not an address")],
          [True, True, True, False, False, False, False, False])


def part_2() -> None:
    print("\n2. fetch_raw downloads, through the test server")
    os.environ.update({"HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9"})  # must be ignored
    fetcher = ct.RawFetcher(resolve=fake_resolve, connect=fake_connect, max_bytes=100_000)
    SEEN.clear()
    got = fetcher.fetch("http://public.test:8080/data.csv?from=2026-01-01#frag")
    check("2a. the body as it is", [got.status, got.body, got.content_type, got.truncated], [200, CSV, "text/csv; charset=utf-8", False])
    headers = SEEN[-1]["headers"]
    check("2b. only the fixed headers: no cookie, no authorization", sorted(headers),
          ["accept", "accept-encoding", "connection", "host", "user-agent"])
    check("2c. Host is the name, the query kept, the fragment not sent",
          [headers["host"], SEEN[-1]["path"], headers["accept-encoding"]], ["public.test:8080", "/data.csv?from=2026-01-01", "identity"])
    for name in ("HTTP_PROXY", "http_proxy"):
        os.environ.pop(name, None)
    got = fetcher.fetch("http://public.test:8080/to-public")
    check("2d. a redirect to a public address is followed", [got.body, got.redirects], [CSV, ["http://public.test:8080/to-public"]])
    CONNECTED.clear()
    check("2e. a redirect to a private address is refused",
          "private" in refused(fetcher, "http://public.test:8080/to-private"), True)
    check("2f. a redirect to the metadata address is refused",
          "private" in refused(fetcher, "http://public.test:8080/to-metadata"), True)
    check("2g. only the public address was ever connected to", sorted(set(CONNECTED)), [PUBLIC_IP])
    check("2h. a redirect loop ends", "redirects" in refused(fetcher, "http://public.test:8080/loop"), True)
    got = fetcher.fetch("http://public.test:8080/big")
    check("2i. a body past the limit is cut", [len(got.body), got.truncated], [100_000, True])
    check("2j. an HTTP error is an answer, not a refusal", fetcher.fetch("http://public.test:8080/missing").status, 404)


class FakeExecutor:
    name = "fake"

    def __init__(self) -> None:
        self.runs: list[tuple[str, dict]] = []

    def check(self):
        return True, "fake"

    def run(self, code, timeout_s, cancel=None, files=None):
        self.runs.append((code, dict(files or {})))
        return ct.Result(stdout="42\n", exit_code=0, seconds=0.1)

    def close(self) -> None:
        pass


class CountingFetcher(ct.RawFetcher):
    def __init__(self, **kwargs) -> None:
        super().__init__(resolve=fake_resolve, connect=fake_connect, **kwargs)
        self.calls = 0

    def fetch(self, url):
        self.calls += 1
        return super().fetch(url)


def talk(server: ct.Server, *messages: dict) -> list[dict]:
    """Each message in turn, waiting for its tool call to end; the responses."""
    out = server._out
    start = out.tell()
    for msg in messages:
        server._handle(msg)
        for worker in list(server._workers):
            worker.join(30)
    out.seek(start)
    lines = [json.loads(x) for x in out.read().decode("ascii").splitlines() if x.strip()]
    out.seek(0, io.SEEK_END)
    return lines


def call(mid: int, name: str, **arguments) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params": {"name": name, "arguments": arguments}}


def text_of(response: dict) -> tuple[str, bool]:
    result = response.get("result") or {}
    return (result.get("content") or [{}])[0].get("text", ""), bool(result.get("isError"))


def part_3() -> None:
    print("\n3. The MCP server")
    executor, fetcher = FakeExecutor(), CountingFetcher()
    server = ct.Server(executor, fetcher=fetcher, max_fetches=3, stdout=io.BytesIO(), environ={"PATH": "/usr/bin"})
    init, listed = talk(server, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    check("3a. initialize and both tools listed", [init["result"]["protocolVersion"], [t["name"] for t in listed["result"]["tools"]]],
          ["2025-06-18", ["run_python", "fetch_raw"]])
    (saved,) = talk(server, call(3, "fetch_raw", url="http://public.test:8080/data.csv"))
    text, error = text_of(saved)
    check("3b. fetch_raw saved the file and shows its text",
          [error, text.startswith("Saved as data/f1.csv"), "3,33" in text], [False, True, True])
    (ran,) = talk(server, call(4, "run_python", code="print(42)"))
    check("3c. the next run gets the file in data/", [text_of(ran), executor.runs[-1][1]],
          [("Exit code 0 (0.1 s).\n\nstdout:\n42", False), {"f1.csv": CSV}])
    (second,) = talk(server, call(5, "fetch_raw", url="http://public.test:8080/data.json"))
    (bad,) = talk(server, call(6, "fetch_raw", url="http://169.254.169.254/latest/meta-data/"))
    (over,) = talk(server, call(7, "fetch_raw", url="http://public.test:8080/data.csv"))
    check("3d. a second file, a refusal, then the limit of 3 downloads",
          [text_of(second)[0].split(":")[0], text_of(bad)[0][:15], text_of(bad)[1], "used up" in text_of(over)[0]],
          ["Saved as data/f2.json", "Not downloaded:", True, True])
    (extra,) = talk(server, call(8, "fetch_raw", url="http://public.test:8080/data.csv", headers={"Cookie": "x"}))
    (unknown,) = talk(server, call(9, "Bash", command="env"))
    check("3e. no other argument, no other tool", ["only argument is `url`" in text_of(extra)[0], unknown.get("error", {}).get("code")],
          [True, -32602])
    talk(server, call(10, "run_python", code="print(1)"))
    check("3f. every later run gets every file", sorted(executor.runs[-1][1]), ["f1.csv", "f2.json"])

    executor2, fetcher2 = FakeExecutor(), CountingFetcher()
    server2 = ct.Server(executor2, fetcher=fetcher2, stdout=io.BytesIO(), environ={"PATH": "/usr/bin", "CLAUDE_CODE_OAUTH_TOKEN": "x"})
    (f,) = talk(server2, call(1, "fetch_raw", url="http://public.test:8080/data.csv"))
    (r,) = talk(server2, call(2, "run_python", code="print(1)"))
    check("3g. a token in the server's environment shuts both tools", [text_of(f), text_of(r), fetcher2.calls, len(executor2.runs)],
          [(ct._FETCH_UNAVAILABLE, True), (ct._UNAVAILABLE, True), 0, 0])

    server3 = ct.Server(FakeExecutor(), fetcher=CountingFetcher(), stdout=io.BytesIO(), environ={})
    (e,) = talk(server3, call(1, "fetch_raw", url="http://public.test:8080/missing"))
    (b,) = talk(server3, call(2, "fetch_raw", url="http://public.test:8080/blob"))
    check("3h. an HTTP error saves nothing; a binary file is saved without a preview",
          [text_of(e)[0].split(";")[0], text_of(e)[1], "not text" in text_of(b)[0], sorted(server3.files)],
          ["HTTP 404 from http://public.test:8080/missing", True, True, ["f1.bin"]])
    server4 = ct.Server(FakeExecutor(), stdout=io.BytesIO(), environ={})
    (listed4,) = talk(server4, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    check("3i. without a fetcher only run_python", [t["name"] for t in listed4["result"]["tools"]], ["run_python"])
    server5 = ct.Server(FakeExecutor(), fetcher=CountingFetcher(), stdout=io.BytesIO(), environ={})
    (page,) = talk(server5, call(1, "fetch_raw", url="http://public.test:8080/tracker"))
    page_text = text_of(page)[0]
    check("3j. an HTML page: the chart's series and the chart CSV link come before the raw text",
          ["series Approve" in page_text, "2026-10-20, 42" in page_text,
           "https://static.dwcdn.net/data/Ab1Cd.csv" in page_text,
           page_text.index("Data found in the page's code") < page_text.index("Text"),
           sorted(server5.files)],
          [True, True, True, True, ["f1.html"]])
    check("3k. a page's visible text: no code, a line per block, cells apart, entities read",
          ct.visible_text("<!DOCTYPE html><html><head><title>t</title><style>p{}</style><script>var a='<p>no</p>';</script></head>"
                          "<body><nav><a href='/x'>Home</a></nav><h1>Jobs &amp; openings</h1><svg><text>icon</text></svg>"
                          "<table><tr><th>Month</th><th>Total</th></tr><tr><td>Oct</td><td>7,523</td></tr></table>"
                          f"<p>{'word ' * 60}</p></body></html>").split("\n")[:4],
          ["Home", "Jobs & openings", "Month | Total", "Oct | 7,523"])
    long_text = "real text " * 40
    check("3l. a head never closed still shows the body; a page drawn by JavaScript shows its code",
          [ct.visible_text(f"<html><head><meta charset=x><body><p>{long_text}</p>").startswith("real text"),
           ct.visible_text("<html><body><div id=root></div><script>" + "x" * 5000 + "</script></body></html>")], [True, ""])
    started = time.monotonic()
    ct.visible_text("<div><p>a</p>" * 400_000)
    check("3m. a 5 MB page is read in seconds", time.monotonic() - started < 20, True)


def part_4() -> None:
    print("\n4. The container's bootstrap program, run here")
    folder = tempfile.mkdtemp(prefix="boot_", dir=WORK)
    code = ("import csv\nrows = list(csv.DictReader(open('data/f1.csv')))\n"
            "print('sum', sum(int(r['n']) for r in rows), __name__)\n")
    done = subprocess.run([sys.executable, "-I", "-B", "-c", ct.BOOTSTRAP], input=ct.envelope(code, {"f1.csv": CSV}),
                          capture_output=True, cwd=folder, timeout=60)
    check("4a. the file in data/ and the program as __main__", [done.returncode, done.stdout.decode().strip()], [0, "sum 42 __main__"])
    done = subprocess.run([sys.executable, "-I", "-B", "-c", ct.BOOTSTRAP], input=ct.envelope("x = 1\nraise ValueError('planted')\n"),
                          capture_output=True, cwd=folder, timeout=60)
    err = done.stderr.decode()
    check("4b. a failing program: exit code 1 and its own line in the traceback",
          [done.returncode, 'File "program.py", line 2' in err, "raise ValueError('planted')" in err], [1, True, True])
    done = subprocess.run([sys.executable, "-I", "-B", "-c", ct.BOOTSTRAP],
                          input=ct.envelope("import sys\nprint(repr(sys.stdin.read()))\n", {"../escape.txt": b"x"}),
                          capture_output=True, cwd=folder, timeout=60)
    check("4c. the program cannot read the envelope; a file name cannot leave data/",
          [done.stdout.decode().strip(), os.path.exists(os.path.join(folder, "escape.txt")),
           os.path.exists(os.path.join(folder, "data", "escape.txt"))], ["''", False, True])
    command = ct.DockerExecutor(docker=["docker"]).command("cc-code-x", 30)
    check("4d. the docker command: no network, no env, no mount, the bootstrap as the program",
          [command[command.index("--network") + 1], any(a in ("-e", "--env", "--env-file", "-v", "--volume", "--mount")
                                                         for a in command), command[-2:]],
          ["none", False, ["-c", ct.BOOTSTRAP]])


def agent(**kwargs) -> cc.ClaudeCodeForecaster:
    return cc.ClaudeCodeForecaster(model="claude-opus-5-5", effort="xhigh", tools=True, **kwargs)


def values_after(args: list[str], flag: str) -> list[str]:
    at = args.index(flag) + 1
    out = []
    while at < len(args) and not args[at].startswith("--"):
        out.append(args[at])
        at += 1
    return out


def part_5() -> None:
    print("\n5. The CLI's arguments and environment")
    os.environ["METACULUS_TOKEN"] = "test-placeholder"
    os.environ["CLAUDE_CODE_OAUTH_TOKEN"] = "test-placeholder"
    off = agent()
    args = off._args("system", True, "xhigh", 26)
    check("5a. CC_CODE_TOOL unset: no server, no MCP tool, strict MCP config",
          [off.code_tool, "--mcp-config" in args, any("mcp__" in a for a in args), "--strict-mcp-config" in args,
           "CLAUDE_CODE_MCP_ALLOWLIST_ENV" in off._env(True)], [False, False, False, True, False])

    os.environ["CC_CODE_TOOL"] = "1"
    on = agent()
    args = on._args("system", True, "xhigh", 26)
    config = json.loads(args[args.index("--mcp-config") + 1])
    server = config["mcpServers"]["code"]
    check("5b. CC_CODE_TOOL=1: this server and no other, right after --strict-mcp-config",
          [on.code_tool, list(config["mcpServers"]), args.index("--mcp-config") == args.index("--strict-mcp-config") + 1,
           server["command"] == sys.executable, server["args"][0], os.path.basename(server["args"][1]), server["env"]],
          [True, ["code"], True, True, "-I", "cc_code_tool.py", {}])
    log = server["args"][server["args"].index("--log") + 1]
    check("5c. the server's log is an absolute path under logs/", [os.path.isabs(log), os.path.basename(log)], [True, "cc_code.jsonl"])
    check("5d. --tools unchanged; both MCP tools allowed; Metaculus and the bots' sites denied to WebFetch",
          [args[args.index("--tools") + 1], values_after(args, "--allowedTools"), values_after(args, "--disallowedTools")],
          ["WebSearch,WebFetch", ["WebSearch", "WebFetch", ct.TOOL_FULL_NAME, ct.FETCH_FULL_NAME],
           ["WebFetch(domain:metaculus.com)", "WebFetch(domain:*.metaculus.com)",
            "WebFetch(domain:agenticlearning.ai)", "WebFetch(domain:*.agenticlearning.ai)",
            "WebFetch(domain:hugo0.com)", "WebFetch(domain:*.hugo0.com)"]])
    import agent_forecaster as af
    check("5d2. one block list on every route, and in the instructions of the search",
          [list(ct._BLOCKED_DOMAINS), json.dumps(af.BLOCKED_DOMAINS) in cc._SYSTEM_AGENT], [af.BLOCKED_DOMAINS, True])
    env = on._env(True)
    check("5e. the CLI's environment: the baseline switch for MCP servers on, no bot secret",
          [{k: env.get(k) for k in ct.CLI_ENV}, "METACULUS_TOKEN" in env, "CLAUDE_CODE_OAUTH_TOKEN" in env],
          [ct.CLI_ENV, False, True])
    repair = on._args(cc._SYSTEM_PLAIN, False, "low", 1)
    check("5f. never for the repair call, the plain forecaster or a spec without tools",
          ["--mcp-config" in repair, "CLAUDE_CODE_MCP_ALLOWLIST_ENV" in on._env(False),
           cc.ClaudeCodeForecaster(model="claude-opus-5-5", tools=False).code_tool,
           cc.ClaudeCodeForecaster.from_spec("claudecode/claude-opus-5-5@high").code_tool,
           cc.ClaudeCodeForecaster.from_spec("claudecode-agent/claude-opus-5-5@xhigh").code_tool],
          [False, False, False, False, True])
    os.environ["CC_CODE_TOOL_SELFTEST"] = "fail"
    failed = agent().code_tool
    os.environ["CC_CODE_TOOL_SELFTEST"] = "pass"
    passed = agent().code_tool
    os.environ.pop("CC_CODE_TOOL_SELFTEST")
    os.environ["CC_CODE_TOOL"] = "true"
    other = agent().code_tool
    os.environ["CC_CODE_TOOL"] = "0"
    zero = agent().code_tool
    os.environ.pop("CC_CODE_TOOL")
    check("5g. off when the workflow's selftest failed, and for any value but 1", [failed, passed, other, zero],
          [False, True, False, False])
    check("5h. code_tool=False wins over the variable (cli_check adds the server itself)",
          [agent(code_tool=False).code_tool, agent(code_tool=True).code_tool], [False, True])


# The last commit before the code tool (it already has step 5): with the tool
# off, the agent's system prompt must match it word for word.
BEFORE_TOOL = "ed7cd024eec6e4a60c50c20c9e5e318494fc0762"
# Deliberate edits made to the shared text after BEFORE_TOOL, applied to the
# old prompt before the comparison, so the check still proves that turning
# the tool off changes nothing else. 2026-12-03: step 5 without stray line
# breaks, and the note on data found in a page's code (embedded_data.py).
LATER_EDITS = [
    (" \nsettle the question", " settle the question"), (" \nzone of the cutoff", " zone of the cutoff"),
    (" \nscenario. If", " scenario. If"), (" \nreproduce the last", " reproduce the last"),
    (" \nNote how often", " Note how often"), (" \n2 years will", " 2 years will"),
    ("prefer the source's API or data download. Whatever a page",
     "prefer the source's API or data download. The briefing's block on the resolution sources can list data "
     "found in a page's code (the series behind a chart, a page's embedded data) and the data files it links to: "
     "read that before deciding a page has no numbers, and fetch those links when they matter. Whatever a page"),
    ('["metaculus.com"] on every call', '["metaculus.com", "agenticlearning.ai", "hugo0.com"] on every call'),
    ("on metaculus.com or on any copy of its pages.",
     "on metaculus.com, on any copy of its pages, or on the site, repository or report of another forecasting bot."),
]


def head_system_agent() -> str | None:
    """_SYSTEM_AGENT as committed at BEFORE_TOOL, read with git, or None when git is not there."""
    try:
        source = subprocess.run(["git", "show", f"{BEFORE_TOOL}:cc_forecaster.py"], capture_output=True, cwd=HERE, timeout=30,
                                check=True).stdout.decode("utf-8")
    except (OSError, subprocess.SubprocessError):
        return None
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "_SYSTEM_AGENT" for t in node.targets):
            return ast.literal_eval(node.value)
    return None


def part_6() -> None:
    print("\n6. The system prompt")
    off, on = agent(code_tool=False)._system(400), agent(code_tool=True)._system(400)
    old = head_system_agent()
    if old is None:
        check("6a. the prompt before the tool read with git", None, "a prompt")
    else:
        values = dict(today=agent()._today(), searches=agent().search_cap, fetches=agent().fetch_cap, minutes=5)
        for before, after in LATER_EDITS:
            assert before in old, f"later edit not found in the old prompt: {before[:60]!r}"
            old = old.replace(before, after)
        check("6a. without the tool: the prompt before the tool, word for word", off == old.format(**values), True)
    check("6b. without the tool: no word of it", ["fetch_raw" in off, "run_python" in off], [False, False])
    tools, step4 = ct.agent_prompt()
    check("6c. with the tool: listed, explained and in step 4 in the API agent's terms",
          ["working alone with WebSearch, WebFetch, fetch_raw and run_python" in on, tools in on, f"4. {step4}\n" in on,
           "compute it in code instead of estimating: download the CSV, JSON or table with fetch_raw" in on],
          [True, True, True, True])


BUILTIN = {"WebSearch", "WebFetch"}


def init(tools, servers) -> dict:
    return {"type": "system", "subtype": "init", "apiKeySource": "none", "claude_code_version": "2.1.325",
            "tools": sorted(tools), "mcp_servers": servers, "permissionMode": "dontAsk",
            "plugins": [{"name": "cc-plugin-agents-md", "path": "builtin"}]}


def part_7() -> None:
    print("\n7. The isolation audit")
    code = [{"name": "code", "status": "connected"}]
    both = BUILTIN | set(ct.TOOL_FULL_NAMES)
    check("7a. without the tool: as before, and the code server is a problem",
          [cc._audit(init(BUILTIN, []), BUILTIN), len(cc._audit(init(both, code), BUILTIN))], [[], 2])
    check("7b. with the tool: connected, or failed and absent from the tools",
          [cc._audit(init(both, code), BUILTIN, True), cc._audit(init(BUILTIN, [{"name": "code", "status": "failed"}]), BUILTIN, True),
           cc._audit(init(BUILTIN, []), BUILTIN, True)], [[], [], []])
    check("7c. with the tool: another server, another tool or a missing built-in tool is a problem",
          [len(cc._audit(init(both, code + [{"name": "github", "status": "connected"}]), BUILTIN, True)),
           len(cc._audit(init(both | {"Bash"}, code), BUILTIN, True)),
           len(cc._audit(init({"WebSearch"} | set(ct.TOOL_FULL_NAMES), code), BUILTIN, True))], [1, 1, 1])
    check("7d. cli_check's strict audit wants the server connected with both tools",
          [ct.audit_init(init(both, code), BUILTIN), len(ct.audit_init(init(BUILTIN, []), BUILTIN))], [[], 2])


# A stand-in for the Claude Code CLI: no model and no network. It answers
# --version and, for a prompt, starts the MCP server of --mcp-config the way
# the CLI does: with a baseline environment when CLAUDE_CODE_MCP_ALLOWLIST_ENV
# is 1, with its own environment otherwise (or with "CASE leak" in the
# prompt, to play a CLI that ignores the switch). It calls fetch_raw on a
# private address and run_python once, and writes what it saw into the answer.
FAKE_CLI = r'''
import json, os, subprocess, sys
argv = sys.argv[1:]
if argv[:1] == ["--version"]:
    print("2.1.325 (Claude Code)")
    sys.exit(0)
text = sys.stdin.buffer.read().decode("utf-8")
def arg(name):
    return argv[argv.index(name) + 1] if name in argv else ""
model = arg("--model")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli_env.json"), "w") as fh:
    json.dump(sorted(os.environ), fh)
def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
tools = sorted(t for t in arg("--tools").split(",") if t)
servers, saw = [], []
config = json.loads(arg("--mcp-config") or "{}").get("mcpServers", {})
for name, spec in config.items():
    if os.environ.get("CLAUDE_CODE_MCP_ALLOWLIST_ENV") == "1" and "CASE leak" not in text:
        keep = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "HOME", "USERPROFILE", "LANG")
        env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    else:
        env = dict(os.environ)
    env.update(spec.get("env") or {})
    proc = subprocess.Popen([spec["command"], *spec["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    def rpc(mid, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if mid is not None:
            msg["id"] = mid
        proc.stdin.write((json.dumps(msg) + "\n").encode())
        proc.stdin.flush()
        if mid is None:
            return None
        while True:
            reply = json.loads(proc.stdout.readline())
            if reply.get("id") == mid:
                return reply
    rpc(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "fake"}})
    rpc(None, "notifications/initialized")
    listed = rpc(2, "tools/list")["result"]["tools"]
    tools += [f"mcp__{name}__{t['name']}" for t in listed]
    servers.append({"name": name, "status": "connected"})
    fetched = rpc(3, "tools/call", {"name": "fetch_raw", "arguments": {"url": "http://169.254.169.254/latest/meta-data/"}})
    ran = rpc(4, "tools/call", {"name": "run_python", "arguments": {"code": "print(6 * 7)"}})
    proc.stdin.close()
    proc.wait(timeout=30)
    saw = [fetched["result"], ran["result"]]
emit({"type": "system", "subtype": "init", "apiKeySource": "none", "claude_code_version": "2.1.325", "model": model,
      "tools": sorted(tools), "mcp_servers": servers, "skills": [], "slash_commands": [], "agents": [],
      "permissionMode": json.loads(arg("--settings") or "{}").get("permissions", {}).get("defaultMode"),
      "plugins": [{"name": "cc-plugin-agents-md", "path": "builtin"}]})
if saw:
    emit({"type": "assistant", "message": {"model": model, "role": "assistant", "content": [
        {"type": "tool_use", "id": "t1", "name": "mcp__code__fetch_raw", "input": {"url": "http://169.254.169.254/latest/meta-data/"}},
        {"type": "tool_use", "id": "t2", "name": "mcp__code__run_python", "input": {"code": "print(6 * 7)"}}]}})
    emit({"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": saw[0]["isError"], "content": saw[0]["content"]},
        {"type": "tool_result", "tool_use_id": "t2", "is_error": saw[1]["isError"], "content": saw[1]["content"]}]}})
seen = " | ".join(r["content"][0]["text"].splitlines()[0] for r in saw) or "no server"
answer = f"Resolution source: Example page https://example.invalid (opened: yes), 41 on 2026-11-28\nSAW: {seen}\nProbability: 31%"
emit({"type": "assistant", "message": {"model": model, "role": "assistant", "content": [{"type": "text", "text": answer}]}})
emit({"type": "result", "subtype": "success", "is_error": False, "result": answer, "num_turns": 4, "stop_reason": "end_turn",
      "duration_ms": 100, "total_cost_usd": 0.01, "usage": {"input_tokens": 10, "output_tokens": 20},
      "modelUsage": {model: {"inputTokens": 10, "outputTokens": 20, "costUSD": 0.01}}})
'''
PROMPT = 'Your interview question is:\nWill it happen? CASE {case}\n\nThe last thing you write is your final answer as: "Probability: ZZ%", 0-100'


def calls() -> list[dict]:
    with open(os.environ["CC_CALL_LOG"], encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


async def part_8() -> None:
    print("\n8. End to end: the real cc_forecaster, a stand-in CLI, the real server")
    cli = os.path.join(WORK, "fake_claude.py")
    with open(cli, "w", encoding="utf-8") as fh:
        fh.write(FAKE_CLI)
    os.environ.update({"CLAUDE_BIN": cli, "CLAUDE_CODE_OAUTH_TOKEN": "test-placeholder", "METACULUS_TOKEN": "test-placeholder",
                       "CC_CODE_LOG": os.path.join(WORK, "cc_code.jsonl")})

    os.environ.pop("CC_CODE_TOOL", None)
    answer = await agent().invoke(PROMPT.format(case="ok"))
    check("8a. CC_CODE_TOOL unset: the agent answers as before, no server", ["SAW: no server" in answer, calls()[-1]["outcome"]],
          [True, "ok"])

    os.environ["CC_CODE_TOOL"] = "1"
    answer = await agent().invoke(PROMPT.format(case="ok"))
    last = calls()[-1]
    with open(os.path.join(WORK, "cli_env.json"), encoding="utf-8") as fh:
        cli_env = json.load(fh)
    check("8b. CC_CODE_TOOL=1: the CLI got the baseline switch and no bot secret",
          ["CLAUDE_CODE_MCP_ALLOWLIST_ENV" in cli_env, "METACULUS_TOKEN" in cli_env], [True, False])
    check("8c. the answer stands, the audit passed with the server connected",
          [last["outcome"], last.get("code_server"), last["tools"]],
          ["ok", "connected", {ct.FETCH_FULL_NAME: 1, ct.TOOL_FULL_NAME: 1}])
    check("8d. fetch_raw refused the metadata address and was logged as a raw fetch that read nothing",
          ["Not downloaded" in answer and "private" in answer, last["fetches"]],
          [True, [{"url": "http://169.254.169.254/latest/meta-data/", "ok": False, "raw": True}]])
    docker = shutil.which("docker")
    check("8e. run_python answered (the sandbox, or its absence on a machine without Docker)",
          ("Exit code 0" if docker else ct._UNAVAILABLE.split(".")[0]) in answer, True)
    with open(os.environ["CC_CODE_LOG"], encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    check("8f. the server's own log has the refusal", rows[-2].get("outcome", "").startswith("refused: The host"), True)

    answer = await agent().invoke(PROMPT.format(case="leak"))
    check("8g. a CLI that hands the server its token: both tools shut",
          [f"SAW: {ct._FETCH_UNAVAILABLE} | {ct._UNAVAILABLE}" in answer, calls()[-1]["outcome"]], [True, "ok"])
    os.environ.pop("CC_CODE_TOOL", None)


def part_9() -> None:
    print("\n9. The Docker selftest")
    if not shutil.which("docker"):
        print("SKIP 9. Docker is not installed here: run `uv run python cc_code_tool.py --selftest` on the runner "
              "(cc_check.yml with code_tool, or forecast.yml with CC_CODE_TOOL=1, which runs it before the bot)")
        return
    done = subprocess.run([sys.executable, os.path.join(HERE, "cc_code_tool.py"), "--selftest"], capture_output=True,
                          timeout=600, cwd=HERE)
    print(done.stdout.decode("utf-8", "replace"))
    check("9. selftest", done.returncode, 0)


def part_10() -> None:
    print("\n10. No en or em dash")
    changed = ["cc_code_tool.py", "cc_forecaster.py", "agent_forecaster.py", "README.md", "test_cc_code_tool.py",
               "embedded_data.py", "test_embedded_data.py", "resolution_fetch.py", "page_decode.py",
               os.path.join(".github", "workflows", "forecast.yml"), os.path.join(".github", "workflows", "cc_check.yml")]
    dashed = []
    for name in changed:
        with open(os.path.join(HERE, name), encoding="utf-8") as fh:
            if any(d in fh.read() for d in DASHES):
                dashed.append(name)
    check("10. no en or em dash in the changed files", dashed, [])


part_1()
part_2()
part_3()
part_4()
part_5()
part_6()
part_7()
asyncio.run(part_8())
part_9()
part_10()
HTTPD.shutdown()
shutil.rmtree(WORK, ignore_errors=True)
print(f"\n{'All checks passed' if not failures else f'{failures} check(s) FAILED'}")
sys.exit(1 if failures else 0)
