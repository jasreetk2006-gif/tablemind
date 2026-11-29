"""The HTTP client against a local fake server, so no key or network is needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from evaluation.benchmark import QUESTIONS
from evaluation.compare import main as compare_main
from evaluation.run import main as run_main
from tablemind.errors import LLMError, TruncatedReply
from tablemind.llm import LLMClient, extract_json


@pytest.fixture
def server():
    state = {"requests": [], "status": 200, "finish": "stop"}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append((self.path, dict(self.headers), body))
            user = body["messages"][-1]["content"]
            # The fake "model" answers correctly for known benchmark questions.
            reply = '{"status": "insufficient_data", "reason": "fake"}'
            for q in QUESTIONS:
                if q.plan and f"Question: {q.question}" in user:
                    reply = json.dumps(q.plan)
            if self.path.endswith("/messages"):
                data = {"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": reply}],
                        "stop_reason": "end_turn", "usage": {"input_tokens": 3, "output_tokens": 2}}
            else:
                data = {"choices": [{"message": {"content": reply}, "finish_reason": state["finish"]}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
            payload = json.dumps(data).encode()
            self.send_response(state["status"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_port}/v1"
    yield state
    httpd.shutdown()


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy",
                 "TABLEMIND_PROVIDER", "TABLEMIND_TEMPERATURE", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def test_openai_format_and_cache(server, tmp_path):
    cache = tmp_path / "cache.jsonl"
    client = LLMClient(model="m", base_url=server["url"], api_key="secret", cache_path=cache)
    first = client.complete("s", "u")
    path, headers, body = server["requests"][0]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer secret"
    assert body["temperature"] == 0.0 and body["messages"][0] == {"role": "system", "content": "s"}
    reloaded = LLMClient(model="m", base_url=server["url"], cache_path=cache)
    assert reloaded.complete("s", "u") == first and len(server["requests"]) == 1
    assert "secret" not in cache.read_text() and "secret" not in repr(client)
    assert (client.input_tokens, client.output_tokens) == (3, 2)


def test_anthropic_format(server):
    client = LLMClient(model="m", provider="anthropic", base_url=server["url"], api_key="k")
    assert extract_json(client.complete("s", "u"))["status"] == "insufficient_data"
    path, headers, body = server["requests"][0]
    headers = {k.lower(): v for k, v in headers.items()}
    assert path == "/v1/messages" and headers["x-api-key"] == "k"
    assert "anthropic-version" in headers
    assert body["system"] == "s" and "temperature" not in body


def test_errors_are_reported(server):
    client = LLMClient(model="m", base_url=server["url"])
    server["status"] = 401
    with pytest.raises(LLMError, match="401"):
        client.complete("s", "u")
    server.update(status=200, finish="length")
    with pytest.raises(TruncatedReply):
        client.complete("s", "u2")


def test_environment_key_is_not_sent_to_a_typed_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "other-secret")
    monkeypatch.setenv("TABLEMIND_BASE_URL", "http://openai-compatible.example/v1")
    assert LLMClient.from_env(model="m").api_key == "env-secret"
    assert LLMClient.from_env(model="m", base_url="http://elsewhere.example").api_key == ""
    assert LLMClient.from_env(model="m", base_url="http://x.example", api_key="typed").api_key == "typed"
    other = LLMClient.from_env(model="m", provider="anthropic")
    assert other.base_url == "https://api.anthropic.com/v1"


def test_model_name_is_required():
    with pytest.raises(LLMError):
        LLMClient(model="")


def test_evaluation_cli_end_to_end(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TABLEMIND_MODEL", "fake:model")
    monkeypatch.setenv("TABLEMIND_BASE_URL", server["url"])
    out = str(tmp_path)
    assert run_main(["--system", "planner", "--out", out]) == 0
    assert run_main(["--system", "direct", "--out", out]) == 0
    planner, direct = tmp_path / "planner-fake_model", tmp_path / "direct-fake_model"
    summary = json.loads((planner / "summary.json").read_text())
    assert summary["overall"]["correct"] == len(QUESTIONS)  # fake model returns reference plans
    assert (direct / "errors.csv").exists() and (direct / "report.md").exists()
    assert compare_main([str(direct), str(planner)]) == 0
    assert "McNemar" in capsys.readouterr().out


def test_evaluation_stops_when_the_api_is_down(server, tmp_path, monkeypatch):
    server["status"] = 401
    monkeypatch.setenv("TABLEMIND_MODEL", "m")
    monkeypatch.setenv("TABLEMIND_BASE_URL", server["url"])
    assert run_main(["--system", "planner", "--out", str(tmp_path)]) == 1
