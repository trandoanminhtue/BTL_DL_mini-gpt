"""Train n-gram, LSTM, or Mini-GPT from a YAML config."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from minigpt import data
from minigpt.config import load_config, save_config
from minigpt.data.dataset import InstructDataset, LMSequenceDataset, load_corpus_ids
from minigpt.data.tokenizer import ViTokenizer
from minigpt.models.factory import build_model
from minigpt.models.ngram import NGramLM
from minigpt.train.checkpoint import (
    load_checkpoint,
    save_checkpoint,
    save_run_tokenizer,
    get_checkpoint_tokenizer_path,
    tokenizer_sha256,
)
from minigpt.train.trainer import Trainer
from minigpt.utils import count_parameters, ensure_dir, get_device, save_json, set_seed
from minigpt.eval.perplexity import perplexity_ngram


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--instruct", action="store_true", help="SFT on instruction JSONL")
    p.add_argument("--init-ckpt", default=None, help="Warm-start neural weights")
    p.add_argument("--run-name", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(cfg.get("device", "auto"))
    data = cfg["data"]

    tok_path = Path(data["tokenizer_path"]) / "tokenizer.json"

    init_ckpt = args.init_ckpt

    if init_ckpt is None and args.instruct:
        init_ckpt = cfg.get("instruct", {}).get("checkpoint")

    # Check tokenizer compatibility when warm-starting.
    if init_ckpt:
        old_tok_path = get_checkpoint_tokenizer_path(init_ckpt)

        if tokenizer_sha256(tok_path) != tokenizer_sha256(old_tok_path):
            raise ValueError(
                "Current tokenizer is incompatible with the initial checkpoint."
            )

        tok_path = old_tok_path
    name = cfg["model"]["name"]
    size = cfg.get("experiment", {}).get("size_name")
    default_run_name = f"{name}_{size}" if size else name
    if args.instruct:
        default_run_name = f"{default_run_name}_instruct"
    run_name = args.run_name or default_run_name
    run_dir = Path(
        cfg.get("checkpoint_dir", "checkpoints")
    ) / run_name
    if run_dir.exists():
        raise FileExistsError(
            f"Run already exists: {run_dir}. "
            "Please choose a different --run-name."
        )
    run_dir.mkdir(parents=True, exist_ok=False)

    tok_path = save_run_tokenizer(tok_path, run_dir)

    tok = ViTokenizer.load(tok_path)

    cfg["model"]["vocab_size"] = tok.vocab_size
    save_config(cfg, run_dir / "config.yaml")

    seq_len = int(data.get("max_seq_len", 256))
    if name == "gpt":
        seq_len = min(seq_len, int(cfg["model"].get("n_positions", seq_len)))

    if name == "ngram":
        ids = load_corpus_ids(data["train_file"], tok)
        model = build_model(cfg, vocab_size=tok.vocab_size, pad_id=tok.pad_id, unk_id=tok.unk_id)
        assert isinstance(model, NGramLM)
        print(f"Fitting n-gram order={model.order} on {len(ids):,} tokens...")
        model.fit(ids)
        save_checkpoint(run_dir / "best.json", model)
        valid_ids = load_corpus_ids(data["valid_file"], tok)
        metrics = perplexity_ngram(model, valid_ids)

        stats = {
            "val_nll": metrics["nll"],
            "val_ppl": metrics["perplexity"],
            "tokens": metrics["tokens"],
        }
        save_json(stats, run_dir / "history.json")
        print(stats)
        return

    if args.instruct:
        dataset = InstructDataset(
            data["instruct_file"],
            tok,
            max_seq_len=seq_len,
            response_only_loss=bool(cfg.get("instruct", {}).get("response_only_loss", True)),
        )
        valid = dataset
    else:
        train_ids = load_corpus_ids(data["train_file"], tok)
        valid_ids = load_corpus_ids(data["valid_file"], tok)
        dataset = LMSequenceDataset(train_ids, seq_len)
        valid_ids = [t for t in valid_ids if t != tok.pad_id]
        valid = LMSequenceDataset(
            valid_ids,
            seq_len,
            keep_tail=True,
            pad_id=tok.pad_id,
        )

    train_loader = DataLoader(
        dataset,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        valid,
        batch_size=int(cfg.get("eval", {}).get("batch_size", cfg["train"]["batch_size"])),
        shuffle=False,
        num_workers=0,
    )

    if init_ckpt:
        model, _ = load_checkpoint(init_ckpt, device=device)
    else:
        model = build_model(
            cfg,
            vocab_size=tok.vocab_size,
            pad_id=tok.pad_id,
            unk_id=tok.unk_id,
        )

    if args.instruct and bool(cfg.get("instruct", {}).get("freeze_embeddings", False)):
        if hasattr(model, "wte"):
            model.wte.weight.requires_grad = False
        elif hasattr(model, "embed"):
            model.embed.weight.requires_grad = False
        print("Froze token embeddings.")

    print(f"Model={type(model).__name__}  params={count_parameters(model):,}  device={device}")
    trainer = Trainer(model, train_loader, valid_loader, cfg, device, run_dir)
    result = trainer.train()
    print("Done.", {k: result[k] for k in ("best_val_loss", "n_params")})


if __name__ == "__main__":
    main()
