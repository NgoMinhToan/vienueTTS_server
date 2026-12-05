"""A broken clone reference must fail loudly, never degrade to a fake voice."""

import base64
import io
import os
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ["API_KEY"] = "vtts_test_secret_123"

from vienueTTS_server.api import inference
from vienueTTS_server.core import engine
from vienueTTS_server.core.engine import load_custom_voice
from vienueTTS_server.main import app

client = TestClient(app)
HEADERS = {"X-API-Key": "vtts_test_secret_123"}


def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


class _FakeEngine:
    def __init__(self):
        self.voices = []

    def infer(self, text, voice, **kwargs):
        self.voices.append(voice)
        return np.zeros(4800, dtype=np.float32)


@pytest.fixture
def fake_engine(monkeypatch):
    fake = _FakeEngine()
    monkeypatch.setattr(engine.engine_service, "_engine", fake)
    return fake


def _synthesize(**payload):
    return client.post("/internal/v1/synthesize", headers=HEADERS, json={"text": "Xin chào", **payload})


def test_valid_reference_reaches_engine(fake_engine):
    payload = base64.b64encode(_npz(speaker_emb=np.ones(192, dtype=np.float32))).decode()
    res = _synthesize(ref_npz_base64=payload)
    assert res.status_code == 200
    assert isinstance(fake_engine.voices[0], dict)


def test_undecodable_npz_is_rejected_not_replaced_by_preset(fake_engine):
    res = _synthesize(voice="minh_duc", ref_npz_base64=base64.b64encode(b"not an npz").decode())
    assert res.status_code == 400
    assert fake_engine.voices == []


def test_npz_without_speaker_embedding_is_rejected(fake_engine):
    payload = base64.b64encode(_npz(codes=np.zeros((1, 4), dtype=np.int64))).decode()
    res = _synthesize(ref_npz_base64=payload)
    assert res.status_code == 400
    assert fake_engine.voices == []


def test_missing_npz_path_is_rejected(fake_engine, tmp_path):
    res = _synthesize(ref_npz_path=str(tmp_path / "missing.npz"))
    assert res.status_code == 400
    assert fake_engine.voices == []


def test_non_finite_embedding_is_rejected():
    with pytest.raises(ValueError):
        load_custom_voice(_npz(speaker_emb=np.array([np.nan], dtype=np.float32)), None)


def test_no_reference_means_preset():
    assert load_custom_voice(None, None) is None


# --- /embed ---------------------------------------------------------------------

def _embed(content=b"RIFF" + b"\x00" * 64):
    return client.post("/internal/v1/embed", headers=HEADERS, files={"audio_file": ("s.wav", content, "audio/wav")})


def test_embed_rejected_audio_is_an_input_error(monkeypatch):
    monkeypatch.setattr(engine.engine_service, "is_ready", lambda: True)

    def reject(audio_path, output_npz_path):
        raise ValueError("audio too short")

    monkeypatch.setattr(engine.engine_service, "precompute_voice_embeddings", reject)
    assert _embed().status_code == 422


def test_embed_never_returns_a_zero_embedding(monkeypatch):
    monkeypatch.setattr(engine.engine_service, "is_ready", lambda: True)
    monkeypatch.setattr(engine.engine_service, "precompute_voice_embeddings", lambda a, o: True)
    res = _embed()
    assert res.status_code == 500
    assert res.headers["content-type"] != "application/octet-stream"


def test_embed_upload_over_limit_is_rejected(monkeypatch):
    monkeypatch.setattr(engine.engine_service, "is_ready", lambda: True)
    monkeypatch.setattr(inference, "MAX_EMBED_UPLOAD_BYTES", 128)
    assert _embed(b"RIFF" + b"\x00" * 1024).status_code == 413


def test_engine_encode_failure_raises_value_error(monkeypatch, tmp_path):
    class Broken:
        def encode_reference(self, path):
            raise RuntimeError("decoder exploded")

    monkeypatch.setattr(engine.engine_service, "_engine", Broken())
    monkeypatch.delenv("ALLOW_MOCK_SYNTHESIS", raising=False)
    with pytest.raises(ValueError):
        engine.engine_service.precompute_voice_embeddings(str(tmp_path / "a.wav"), tmp_path / "a.npz")
    assert not (tmp_path / "a.npz").exists()


# --- engine loading -------------------------------------------------------------

def test_concurrent_first_loads_build_one_engine(monkeypatch):
    service = engine.engine_service
    built = []

    def slow_load():
        time.sleep(0.05)
        built.append(1)
        service._engine = object()
        return service._engine

    monkeypatch.setattr(service, "_engine", None)
    monkeypatch.setattr(service, "_load_engine_locked", slow_load)

    threads = [threading.Thread(target=service._load_engine) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert built == [1]
