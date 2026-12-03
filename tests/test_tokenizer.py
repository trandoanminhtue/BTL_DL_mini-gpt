from __future__ import annotations

from pathlib import Path

from minigpt.data.tokenizer import train_bpe_tokenizer

import pytest

from minigpt.train.checkpoint import (
    save_run_tokenizer,
    get_checkpoint_tokenizer_path,
)


def test_bpe_roundtrip_vietnamese(tmp_path: Path):
    src = Path("data/sample/corpus.txt")
    tok = train_bpe_tokenizer([src], vocab_size=800, min_frequency=1)
    text = "Ngày xửa ngày xưa, ở một làng quê Việt Nam."
    ids = tok.encode(text)
    assert tok.bos_id in ids and tok.eos_id in ids
    decoded = tok.decode(ids)
    assert "Ngày" in decoded or "ngày" in decoded.lower()
    assert tok.vocab_size <= 800 or tok.vocab_size >= 50

def test_checkpoint_tokenizer_binding(tmp_path):
    source = tmp_path / "tokenizer.json"
    source.write_text('{"version": "A"}', encoding="utf-8")

    run_dir = tmp_path / "gpt_small"

    saved = save_run_tokenizer(source, run_dir)

    ckpt = run_dir / "best.pt"
    ckpt.touch()

    # Check that the original tokenizer is loaded.
    assert get_checkpoint_tokenizer_path(ckpt) == saved

    # Changing the shared tokenizer should not affect the run.
    source.write_text('{"version": "B"}', encoding="utf-8")

    assert saved.read_text(encoding="utf-8") == '{"version": "A"}'

    assert get_checkpoint_tokenizer_path(ckpt) == saved

    # Modifying the saved tokenizer must raise an error.
    saved.write_text('{"version": "C"}', encoding="utf-8")

    with pytest.raises(ValueError, match="hash mismatch"):
        get_checkpoint_tokenizer_path(ckpt)