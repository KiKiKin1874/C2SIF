from pathlib import Path
from run_pcaef_v1_sports42 import parse_embedding_paths


def test_parse_embedding_paths(tmp_path: Path):
    log = tmp_path / "x.log"
    log.write_text("a0_path = /tmp/a0.npz\na3_path = '/tmp/a3.npz'\n", encoding="utf-8")
    assert parse_embedding_paths(log) == ("/tmp/a0.npz", "/tmp/a3.npz")
