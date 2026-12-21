import ipaddress
import json
import os
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from rethlas_step5.protocol import Step5Client

ROOT = Path(__file__).resolve().parents[1]


def _write_test_credential(tmp_path: Path) -> Path:
    credential = tmp_path / "test-credential.xml"
    script = (
        "$secret = ConvertTo-SecureString 'dummy-test-key' -AsPlainText -Force; "
        "$credential = [pscredential]::new('local-test', $secret); "
        f"$credential | Export-Clixml -LiteralPath '{credential.as_posix()}'"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], check=True, capture_output=True)
    return credential


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell wrapper drill")
@pytest.mark.parametrize(
    "mode,expected_ok,expected_error",
    [
        ("normal", True, None),
        ("empty", False, "no assistant content"),
        ("timeout", False, None),
        ("error", False, "HTTP 500"),
    ],
)
def test_step5_wrapper_sends_once_against_local_receiver(
    tmp_path: Path, mode: str, expected_ok: bool, expected_error: str | None
):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            requests.append(
                {
                    "path": self.path,
                    "body": json.loads(body),
                    "authorization": self.headers.get("Authorization"),
                }
            )
            if mode in ("slow", "timeout"):
                time.sleep(2)
            if mode == "error":
                payload = b'{"error":"local test failure"}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if mode == "empty":
                payload = (
                    b'data: {"model":"step-5","choices":[],"finish_reason":"stop",'
                    b'"usage":{"prompt_tokens":10,"completion_tokens":0,"total_tokens":10}}\n\n'
                    b"data: [DONE]\n\n"
                )
            else:
                payload = (
                    'data: {"model":"step-5","choices":[{"delta":{"content":"local-ok"},"finish_reason":null}]}\n\n'
                    'data: {"model":"step-5","choices":[],"usage":{}}\n\n'
                    'data: [DONE]\n\n'
                ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    credential = tmp_path / "test-credential.xml"
    script = (
        "$secret = ConvertTo-SecureString 'dummy-test-key' -AsPlainText -Force; "
        "$credential = [pscredential]::new('local-test', $secret); "
        f"$credential | Export-Clixml -LiteralPath '{credential.as_posix()}'"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], check=True, capture_output=True)
    try:
        client = Step5Client(
            ROOT / "external" / "step5_request.ps1",
            timeout_seconds=1 if mode == "timeout" else 5,
            endpoint=f"http://127.0.0.1:{server.server_port}/{mode}",
            credential_path=credential,
        )
        result = client.request([{"role": "user", "content": "local drill"}], max_tokens=16)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result["ok"] is expected_ok
    assert len(requests) == 1
    assert requests[0]["body"]["model"] == "step-5"
    assert requests[0]["authorization"] == "Bearer dummy-test-key"
    if expected_ok:
        assert result["content"] == "local-ok"
    if expected_error is not None:
        assert expected_error in result["error"]
    if mode == "error":
        assert result["http_status"] == 500
    if mode == "empty":
        assert result["finish_reason"] == "stop"
        assert result["usage"] == {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10}
        assert result["content_chars"] == 0
        assert result["reasoning_chars"] == 0
    if mode == "timeout":
        assert result["http_status"] == 0
        assert result["failure_kind"] == "total_timeout"
        assert result["phase_timing"]["exit_stage"] == "total_timeout"


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell wrapper drill")
def test_default_endpoint_rejects_non_loopback_http_before_send(tmp_path: Path, monkeypatch) -> None:
    host = socket.gethostbyname(socket.gethostname())
    if ipaddress.ip_address(host).is_loopback:
        pytest.skip("no non-loopback local address available")
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            requests.append(self.path)
            payload = (
                b'data: {"model":"step-5","choices":[{"delta":{"content":"unexpected"},"finish_reason":null}]}\n\n'
                b'data: {"model":"step-5","choices":[],"usage":{}}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    credential = tmp_path / "test-credential.xml"
    script = (
        "$secret = ConvertTo-SecureString 'dummy-test-key' -AsPlainText -Force; "
        "$credential = [pscredential]::new('local-test', $secret); "
        f"$credential | Export-Clixml -LiteralPath '{credential.as_posix()}'"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", script], check=True, capture_output=True)
    monkeypatch.setenv("RETHLAS_STEP5_ENDPOINT", f"http://{host}:{server.server_port}/")
    monkeypatch.setenv("RETHLAS_STEP5_CREDENTIAL_PATH", str(credential))
    try:
        client = Step5Client(ROOT / "external" / "step5_request.ps1", timeout_seconds=5)
        result = client.request([{"role": "user", "content": "must not send"}], max_tokens=16)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result["ok"] is False
    assert requests == []


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell wrapper drill")
def test_wrapper_does_not_follow_redirects(tmp_path: Path) -> None:
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            requests.append(self.path)
            if self.path == "/redirect":
                self.send_response(307)
                self.send_header("Location", "/final")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            payload = (
                b'data: {"model":"step-5","choices":[{"delta":{"content":"unexpected"},"finish_reason":null}]}\n\n'
                b'data: {"model":"step-5","choices":[],"usage":{}}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    credential = _write_test_credential(tmp_path)
    try:
        client = Step5Client(
            ROOT / "external" / "step5_request.ps1",
            timeout_seconds=5,
            endpoint=f"http://127.0.0.1:{server.server_port}/redirect",
            credential_path=credential,
        )
        result = client.request([{"role": "user", "content": "must not follow"}], max_tokens=16)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result["ok"] is False
    assert result["http_status"] == 307
    assert requests == ["/redirect"]


@pytest.mark.skipif(os.name != "nt" or not socket.has_ipv6, reason="Windows IPv6 loopback wrapper drill")
def test_wrapper_accepts_ipv6_loopback_http(tmp_path: Path) -> None:
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            requests.append(self.path)
            payload = (
                b'data: {"model":"step-5","choices":[{"delta":{"content":"ipv6-ok"},"finish_reason":null}]}\n\n'
                b'data: {"model":"step-5","choices":[],"usage":{}}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    class IPv6Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6

    server = None
    try:
        server = IPv6Server(("::1", 0), Handler)
    except OSError as exc:
        pytest.skip(f"IPv6 loopback unavailable: {exc}")
    assert server is not None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    credential = _write_test_credential(tmp_path)
    try:
        client = Step5Client(
            ROOT / "external" / "step5_request.ps1",
            timeout_seconds=5,
            endpoint=f"http://[::1]:{server.server_port}/",
            credential_path=credential,
        )
        result = client.request([{"role": "user", "content": "ipv6 drill"}], max_tokens=16)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result["ok"] is True
    assert result["content"] == "ipv6-ok"
    assert requests == ["/"]
