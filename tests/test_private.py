"""Ask a real question with every connection outside this computer blocked. Needs Ollama, so it is skipped elsewhere."""
import socket
import urllib.request
from datetime import date

import pytest

from asof import llm
from asof.classify import MODEL_DIR


def running():
    try:
        with urllib.request.urlopen(llm.HOST + "/api/tags", timeout=2) as r:
            return llm.LOCAL.encode() in r.read()
    except OSError:
        return False


@pytest.mark.skipif(not running(), reason="needs Ollama and the local model")
def test_answers_with_the_network_blocked(example, monkeypatch):
    real, tried = socket.socket.connect, []

    def connect(self, addr):
        if isinstance(addr, tuple) and addr[0] not in ("127.0.0.1", "::1", "localhost"):
            tried.append(addr)
            raise OSError("blocked by the test")
        return real(self, addr)
    monkeypatch.setattr(socket.socket, "connect", connect)
    from asof.graph import make, run
    llm.fill_vectors(example)
    r = run(make(example), "I booked a Standard fare on 5 October 2024 and cancel 15 days before I leave. How much do I get back?", date(2026, 12, 25))
    assert r["status"] == "answered" and r["quotes"][0]["effective_from"] == "2024-09-01"
    assert tried == []


@pytest.mark.skipif(not (MODEL_DIR / "config.json").exists(), reason="needs the trained classifier")
def test_classifier_loads_without_any_connection(monkeypatch):
    model = pytest.importorskip("asof.model")
    tried = []

    def blocked(*a, **k):
        tried.append(a)
        raise OSError("blocked by the test")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    label, _ = model.Classifier(MODEL_DIR)("You must give 30 days notice.", "You must give 14 days notice.")
    assert label == "rule change" and tried == []
