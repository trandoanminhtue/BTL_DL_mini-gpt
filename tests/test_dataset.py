from __future__ import annotations

import sys
from collections import Counter
from types import ModuleType

import pytest
import yaml

from minigpt.data.dataset import LMSequenceDataset
from minigpt.data.corpus import download_wikipedia_vi
from scripts import prepare_corpus


def test_packed_windows():
    ids = list(range(20))
    ds = LMSequenceDataset(ids, seq_len=4)
    assert len(ds) == 4
    item = ds[0]
    assert item["input_ids"].tolist() == [0, 1, 2, 3]
    assert item["labels"].tolist() == [1, 2, 3, 4]

@pytest.fixture
def articles(monkeypatch):
    docs = [
        "\n\n".join(f"Bai {i:02d} - Doan {j}" for j in range(3))
        for i in range(20)
    ]

    fake_datasets = ModuleType("datasets")
    fake_datasets.load_dataset = lambda *args, **kwargs: [
        {"text": doc} for doc in docs + [docs[0]]
    ]

    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    return docs

def test_download_preserves_articles_and_removes_duplicates(articles):
    docs = download_wikipedia_vi(
        dataset_name="fake",
        config_name="vi",
        max_articles=21,
        min_chars=5,
    )

    assert docs == articles

def test_prepare_corpus_no_article_leakage(
    articles, monkeypatch, tmp_path
):
    out_dir = tmp_path / "processed"
    config_path = tmp_path / "config.yaml"

    config_path.write_text(
        yaml.safe_dump({
            "seed": 42,
            "data": {
                "min_chars": 5,
                "hf_dataset": "fake",
                "hf_config": "vi",
                "max_articles": 21,
                "train_ratio": 0.90,
                "valid_ratio": 0.05,
                "processed_dir": str(out_dir),
            },
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "argv", [
        "prepare_corpus.py",
        "--source", "wikipedia",
        "--config", str(config_path),
    ])

    prepare_corpus.main()

    splits = {
        name: (out_dir / f"{name}.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        for name in ("train", "valid", "test")
    }

    article_ids = {
        name: {line.split(" - ")[0] for line in lines}
        for name, lines in splits.items()
    }

    # Check article-level data leakage
    assert article_ids["train"].isdisjoint(article_ids["valid"])
    assert article_ids["train"].isdisjoint(article_ids["test"])
    assert article_ids["valid"].isdisjoint(article_ids["test"])

    # Check split ratios
    assert len(article_ids["train"]) == 18
    assert len(article_ids["valid"]) == 1
    assert len(article_ids["test"]) == 1

    # Check for missing or duplicated paragraphs
    expected = Counter(
        p for doc in articles for p in doc.split("\n\n")
    )

    actual = Counter(
        p for lines in splits.values() for p in lines
    )

    assert actual == expected

def test_eval_keeps_all_target_tokens():
    ids = list(range(1, 601))

    ds = LMSequenceDataset(
        ids,
        seq_len=256,
        keep_tail=True,
        pad_id=0,
    )

    assert len(ds) == 3

    # Check padding in the final window.
    assert ds[-1]["input_ids"].tolist() == (
        ids[512:-1] + [0] * 169
    )

    assert ds[-1]["labels"].tolist() == (
        ids[513:] + [-100] * 169
    )

    # Check that every target token is preserved.
    targets = ds.targets[ds.targets != -100].tolist()

    assert targets == ids[1:]
    assert len(targets) == 599

    # Training behavior remains unchanged.
    assert len(LMSequenceDataset(ids, seq_len=256)) == 2


def test_eval_short_and_empty_sequences():
    ds = LMSequenceDataset(
        [10, 20, 30],
        seq_len=4,
        keep_tail=True,
        pad_id=0,
    )

    assert ds[0]["input_ids"].tolist() == [10, 20, 0, 0]
    assert ds[0]["labels"].tolist() == [20, 30, -100, -100]

    for ids in ([], [10]):
        assert len(
            LMSequenceDataset(ids, 4, keep_tail=True)
        ) == 0