import hashlib
import pytest

from bridgebench.io import dump_json, read_json, sha256


def test_artifact_hash_and_json_roundtrip(tmp_path):
    path = tmp_path / "sub" / "artifact.json"
    dump_json(path, {"experiment": [1, 2, 3]})
    assert read_json(path) == {"experiment": [1, 2, 3]}
    assert sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert not path.with_suffix(".json.tmp").exists()


def test_json_rejects_nan(tmp_path):
    with pytest.raises(ValueError):
        dump_json(tmp_path / "bad.json", {"score": float("nan")})


@pytest.mark.parametrize("status,content_range,payload", [(200, "", b"abcdefgh"), (206, "bytes 1-8/100", b"abcdefgh"), (206, "bytes 0-7/100", b"short")])
def test_http_rejects_ignored_misaligned_or_truncated_ranges(monkeypatch, status, content_range, payload):
    from bridgebench import io

    class Response:
        headers = {"Content-Range": content_range}
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self):
            return payload

    response = Response()
    response.status = status
    monkeypatch.setattr(io.urllib.request, "urlopen", lambda *a, **k: response)
    monkeypatch.setattr(io.time, "sleep", lambda *a: None)
    with pytest.raises(ValueError):
        io.fetch("https://public.example/checkpoint", start=0, end=7)
