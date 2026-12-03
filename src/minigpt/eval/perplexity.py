from __future__ import annotations

import math

import torch
from torch.utils.data import DataLoader

from minigpt.models.ngram import NGramLM


@torch.no_grad()
def perplexity_neural(model, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    nll_sum = 0.0
    token_count = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        n_tokens = int((labels != -100).sum().item())
        # cross-entropy is already mean over non-ignored tokens in a batch;
        # approximate corpus NLL by weighting with label count.
        if n_tokens == 0:
            continue
        out = model(input_ids, labels=labels)
        nll_sum += float(out["loss"].item()) * n_tokens
        token_count += n_tokens

    if token_count == 0:
        raise ValueError("No valid tokens for perplexity evaluation.")
    mean_nll = nll_sum / token_count
    return {
        "nll": mean_nll,
        "perplexity": math.exp(min(mean_nll, 20)),
        "tokens": token_count,
    }


def perplexity_ngram(model: NGramLM, token_ids: list[int]) -> dict[str, float]:
    nll, n = model.sequence_nll(token_ids)
    if n == 0:
        raise ValueError("No valid tokens for n-gram perplexity evaluation.")
    mean = nll / n
    return {
        "nll": mean,
        "perplexity": math.exp(min(mean, 20)),
        "tokens": n,
    }
