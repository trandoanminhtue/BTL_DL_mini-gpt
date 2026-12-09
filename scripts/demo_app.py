"""Interactive local web demo for Vietnamese Mini-GPT (Model Arena, Next-Token X-Ray, Sampling Lab, Attention)."""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from minigpt.data.tokenizer import ViTokenizer
from minigpt.generate.sampler import GenerationConfig, generate
from minigpt.models.gpt import MiniGPT
from minigpt.train.checkpoint import get_checkpoint_tokenizer_path, load_checkpoint
from minigpt.utils import get_device, set_seed

MODEL_SPECS: list[dict[str, Any]] = [
    {
        "id": "ngram",
        "label": "n-gram (Trigram)",
        "ckpt_rel": "checkpoints/ngram/best.json",
        "ppl_rel": "outputs/ppl_ngram_best_test.json",
        "is_gpt": False,
        "is_heavy": True,
        "default_checked": False,
        "note": "File ~515 MB (tải lần đầu ~10-15s, sinh chậm trên CPU)",
    },
    {
        "id": "lstm",
        "label": "LSTM (2 lớp)",
        "ckpt_rel": "checkpoints/lstm/best.pt",
        "ppl_rel": "outputs/ppl_lstm_best_test.json",
        "is_gpt": False,
        "is_heavy": False,
        "default_checked": True,
        "note": "Mạng hồi quy RNN",
    },
    {
        "id": "gpt_tiny",
        "label": "Mini-GPT Tiny (4L)",
        "ckpt_rel": "checkpoints/gpt_tiny/best.pt",
        "ppl_rel": "outputs/ppl_gpt_tiny_best_test.json",
        "is_gpt": True,
        "is_heavy": False,
        "default_checked": True,
        "note": "Ít tham số hơn LSTM",
    },
    {
        "id": "gpt_small",
        "label": "Mini-GPT Small (8L — Chính)",
        "ckpt_rel": "checkpoints/gpt_small/best.pt",
        "ppl_rel": "outputs/ppl_gpt_small_best_test.json",
        "is_gpt": True,
        "is_heavy": False,
        "default_checked": True,
        "note": "Mô hình chính",
    },
    {
        "id": "gpt_medium",
        "label": "Mini-GPT Medium (6L rộng)",
        "ckpt_rel": "checkpoints/gpt_medium/best.pt",
        "ppl_rel": "outputs/ppl_gpt_medium_best_test.json",
        "is_gpt": True,
        "is_heavy": False,
        "default_checked": True,
        "note": "Mốc Scaling lớn nhất",
    },
    {
        "id": "gpt_small_instruct",
        "label": "Mini-GPT Small Instruct (SFT)",
        "ckpt_rel": "checkpoints/gpt_small_instruct/best.pt",
        "ppl_rel": None,
        "is_gpt": True,
        "is_heavy": False,
        "default_checked": False,
        "note": "Fine-tune theo chỉ dẫn (extension)",
    },
]

SPEC_BY_ID = {spec["id"]: spec for spec in MODEL_SPECS}

DEFAULT_PRESET_PROMPTS = [
    "Hà Nội là thủ đô của",
    "Ngày xửa ngày xưa,",
    "Sông Hồng chảy",
    "Chiến tranh thế giới thứ hai",
    "Trăm năm trong cõi người ta",
    "Việt Nam là một quốc gia",
]


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


class ModelRegistry:
    """Thread-safe lazy loader and cache for checkpoints and their bound tokenizers."""

    def __init__(self, device: torch.device):
        self.device = device
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[Any, ViTokenizer, dict[str, Any]]] = {}

    def list_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            loaded_ids = set(self._cache.keys())
        for spec in MODEL_SPECS:
            ckpt_path = ROOT / spec["ckpt_rel"]
            run_dir = ckpt_path.parent
            info = _read_json_if_exists(run_dir / "model_info.json") or {}
            ppl_data = _read_json_if_exists(ROOT / spec["ppl_rel"]) if spec["ppl_rel"] else None
            mcfg = info.get("model", {})
            out.append(
                {
                    "id": spec["id"],
                    "label": spec["label"],
                    "available": ckpt_path.is_file(),
                    "loaded": spec["id"] in loaded_ids,
                    "is_gpt": spec["is_gpt"],
                    "is_heavy": spec["is_heavy"],
                    "default_checked": spec["default_checked"],
                    "note": spec["note"],
                    "n_params": info.get("n_params"),
                    "n_layer": mcfg.get("n_layer"),
                    "n_head": mcfg.get("n_head"),
                    "n_embd": mcfg.get("n_embd"),
                    "test_ppl": ppl_data.get("perplexity") if ppl_data else None,
                    "test_nll": ppl_data.get("nll") if ppl_data else None,
                }
            )
        return out

    def get(self, model_id: str) -> tuple[Any, ViTokenizer, dict[str, Any]]:
        if model_id not in SPEC_BY_ID:
            raise ValueError(f"Unknown model_id: {model_id}")
        with self._lock:
            if model_id in self._cache:
                return self._cache[model_id]
            spec = SPEC_BY_ID[model_id]
            ckpt_path = ROOT / spec["ckpt_rel"]
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
            tok_path = get_checkpoint_tokenizer_path(ckpt_path)
            tok = ViTokenizer.load(tok_path)
            model_device = torch.device("cpu") if model_id == "ngram" else self.device
            model, extra = load_checkpoint(ckpt_path, device=model_device)
            if hasattr(model, "eval"):
                model.eval()
            entry = (model, tok, extra)
            self._cache[model_id] = entry
            return entry


def encode_prompt(tok: ViTokenizer, prompt: str, instruct: bool = False) -> list[int]:
    text = prompt.strip() if instruct else prompt
    if instruct:
        formatted = f"Lệnh: {text}\nTrả lời:"
        return [tok.bos_id] + tok.encode(formatted, add_special=False) + [tok.sep_id]
    return [tok.bos_id] + tok.encode(text, add_special=False)


def decode_token_piece(tok: ViTokenizer, tid: int) -> dict[str, Any]:
    raw = tok.tk.id_to_token(tid) or f"<id:{tid}>"
    special_ids = {tok.pad_id, tok.unk_id, tok.bos_id, tok.eos_id, tok.ins_id, tok.sep_id}
    if tid in special_ids:
        text = raw
    else:
        text = tok.tk.decode([tid], skip_special_tokens=False)
        if not text:
            text = raw
    return {"id": int(tid), "text": text, "raw": raw}


def _to_float(val: Any, default: float) -> float:
    if val is None or val == "":
        return default
    return float(val)


def _to_opt_int(val: Any) -> int | None:
    if val is None or val == "" or int(val) <= 0:
        return None
    return int(val)


def _to_opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    f = float(val)
    if f <= 0.0 or f >= 1.0:
        return None
    return f


def run_generation(
    registry: ModelRegistry,
    model_id: str,
    prompt: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    if not prompt.strip():
        raise ValueError("Prompt không được để trống.")
    model, tok, _ = registry.get(model_id)
    seed = int(params.get("seed", 42))
    set_seed(seed)
    max_new = max(1, min(200, int(params.get("max_new_tokens", 40))))
    temperature = max(0.0, min(2.0, _to_float(params.get("temperature"), 0.8)))
    greedy = bool(params.get("greedy", False)) or temperature <= 0.0
    top_k = _to_opt_int(params.get("top_k", 50))
    top_p = _to_opt_float(params.get("top_p", 0.9))
    rep_penalty = max(1.0, min(2.0, _to_float(params.get("repetition_penalty"), 1.1)))

    gcfg = GenerationConfig(
        max_new_tokens=max_new,
        temperature=max(temperature, 1e-6),
        top_k=None if greedy else top_k,
        top_p=None if greedy else top_p,
        repetition_penalty=rep_penalty,
        greedy=greedy,
    )

    is_instruct = model_id == "gpt_small_instruct"
    prompt_ids = encode_prompt(tok, prompt, instruct=is_instruct)
    dev = torch.device("cpu") if model_id == "ngram" else registry.device
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=dev)

    t0 = time.perf_counter()
    out = generate(model, input_tensor, gcfg, eos_id=tok.eos_id, pad_id=tok.pad_id)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out_ids = out[0].tolist()
    new_ids = out_ids[len(prompt_ids) :]
    prompt_text = tok.decode(prompt_ids, skip_special=True)
    full_text = tok.decode(out_ids, skip_special=True)
    if full_text.startswith(prompt_text):
        continuation = full_text[len(prompt_text) :]
    else:
        continuation = tok.decode(new_ids, skip_special=True)

    new_count = len(new_ids)
    tok_per_sec = (new_count / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
    return {
        "model_id": model_id,
        "label": SPEC_BY_ID[model_id]["label"],
        "prompt": prompt,
        "prompt_decoded": prompt_text,
        "continuation": continuation,
        "full_text": full_text,
        "new_tokens": new_count,
        "elapsed_ms": round(elapsed_ms, 1),
        "tok_per_sec": round(tok_per_sec, 1),
    }


@torch.no_grad()
def run_inspect(
    registry: ModelRegistry,
    prompt: str,
    model_ids: list[str],
    temperature: float = 1.0,
    top_k: int = 10,
) -> dict[str, Any]:
    if not prompt.strip():
        raise ValueError("Prompt không được để trống.")
    if not model_ids:
        raise ValueError("Cần chọn ít nhất 1 mô hình.")
    temp = max(0.05, min(2.0, float(temperature)))
    k = max(1, min(30, int(top_k)))

    tokens_info: list[dict[str, Any]] | None = None
    results: list[dict[str, Any]] = []

    for model_id in model_ids:
        model, tok, _ = registry.get(model_id)
        prompt_ids = encode_prompt(tok, prompt, instruct=(model_id == "gpt_small_instruct"))
        if tokens_info is None:
            tokens_info = [decode_token_piece(tok, tid) for tid in prompt_ids]
        dev = torch.device("cpu") if model_id == "ngram" else registry.device
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        t0 = time.perf_counter()
        logits = model.next_logits(input_tensor)
        step_logits = logits[0] if logits.dim() == 2 else logits
        scaled = step_logits.float() / temp
        probs = F.softmax(scaled, dim=-1)
        log_probs = F.log_softmax(scaled, dim=-1)
        # Compute Shannon entropy H = -sum(p * log(p)) safely ignoring 0-prob entries.
        nonzero = probs > 0
        entropy = float(-(probs[nonzero] * log_probs[nonzero]).sum().item())
        step_ppl = float(math.exp(min(entropy, 20.0)))

        top_probs, top_indices = torch.topk(probs, k=min(k, probs.size(-1)))
        top_items = []
        for prob_val, tid_val in zip(top_probs.tolist(), top_indices.tolist()):
            piece = decode_token_piece(tok, tid_val)
            top_items.append(
                {
                    "id": piece["id"],
                    "text": piece["text"],
                    "raw": piece["raw"],
                    "prob": round(float(prob_val), 6),
                }
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        results.append(
            {
                "model_id": model_id,
                "label": SPEC_BY_ID[model_id]["label"],
                "entropy": round(entropy, 4),
                "step_ppl": round(step_ppl, 2),
                "elapsed_ms": round(elapsed_ms, 1),
                "top_k": top_items,
            }
        )

    return {
        "prompt": prompt,
        "temperature": temp,
        "tokens": tokens_info or [],
        "models": results,
    }


def run_sampling_sweep(
    registry: ModelRegistry,
    model_id: str,
    prompt: str,
    max_new_tokens: int = 45,
    seed: int = 42,
) -> dict[str, Any]:
    presets = [
        {
            "name": "Greedy (T=0.0)",
            "desc": "Luôn chọn token xác suất cao nhất — an toàn nhưng dễ lặp từ.",
            "params": {"temperature": 0.0, "greedy": True, "repetition_penalty": 1.0, "max_new_tokens": max_new_tokens, "seed": seed},
        },
        {
            "name": "Cân bằng (T=0.7, k=50, p=0.9)",
            "desc": "Kết hợp Temperature + Top-k + Top-p + Repetition Penalty.",
            "params": {"temperature": 0.7, "top_k": 50, "top_p": 0.9, "repetition_penalty": 1.1, "max_new_tokens": max_new_tokens, "seed": seed},
        },
        {
            "name": "Sáng tạo cao (T=1.3, không lọc)",
            "desc": "Phân phối phẳng hơn — đa dạng nhưng dễ lạc đề / sai ngữ pháp.",
            "params": {"temperature": 1.3, "top_k": 0, "top_p": 1.0, "repetition_penalty": 1.0, "max_new_tokens": max_new_tokens, "seed": seed},
        },
    ]
    runs = []
    for preset in presets:
        res = run_generation(registry, model_id, prompt, preset["params"])
        res["strategy_name"] = preset["name"]
        res["strategy_desc"] = preset["desc"]
        runs.append(res)
    return {"model_id": model_id, "prompt": prompt, "runs": runs}


@torch.no_grad()
def run_attention(
    registry: ModelRegistry,
    model_id: str,
    prompt: str,
    layer_idx: int = 0,
    head_idx: int = -1,
) -> dict[str, Any]:
    if not prompt.strip():
        raise ValueError("Prompt không được để trống.")
    model, tok, _ = registry.get(model_id)
    if not isinstance(model, MiniGPT):
        raise ValueError(f"Mô hình {model_id} không phải MiniGPT nên không có Causal Self-Attention.")

    n_layer = int(model.cfg.n_layer)
    n_head = int(model.cfg.n_head)
    layer = max(0, min(n_layer - 1, int(layer_idx)))
    head = int(head_idx)
    if head != -1 and not (0 <= head < n_head):
        raise ValueError(f"head_idx phải là -1 hoặc nằm trong [0, {n_head - 1}].")

    prompt_ids = encode_prompt(tok, prompt, instruct=(model_id == "gpt_small_instruct"))
    max_vis_tokens = min(int(model.cfg.n_positions), 40)
    prompt_ids = prompt_ids[:max_vis_tokens]

    model.eval()
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=registry.device)
    _, t = input_tensor.size()
    pos = torch.arange(0, t, device=registry.device).unsqueeze(0)
    x = model.drop(model.wte(input_tensor) + model.wpe(pos))
    for blk in model.h[:layer]:
        x = blk(x)

    target_blk = model.h[layer]
    h = target_blk.ln1(x)
    qkv = target_blk.attn.c_attn(h)
    q, k, _ = qkv.split(target_blk.attn.n_embd, dim=2)
    head_dim = target_blk.attn.head_dim
    q = q.view(1, t, n_head, head_dim).transpose(1, 2)
    k = k.view(1, t, n_head, head_dim).transpose(1, 2)

    att = (q @ k.transpose(-2, -1)) * (head_dim**-0.5)
    causal_mask = torch.tril(torch.ones(t, t, device=att.device, dtype=torch.bool))
    att = att.masked_fill(~causal_mask.view(1, 1, t, t), float("-inf"))
    probs = F.softmax(att, dim=-1)  # (1, n_head, t, t)

    if head == -1:
        mat = probs[0].mean(dim=0)
    else:
        mat = probs[0, head]

    matrix = [[round(float(v), 5) for v in row] for row in mat.detach().cpu().tolist()]
    tokens = [decode_token_piece(tok, tid) for tid in prompt_ids]
    return {
        "model_id": model_id,
        "label": SPEC_BY_ID[model_id]["label"],
        "layer": layer,
        "head": head,
        "n_layer": n_layer,
        "n_head": n_head,
        "tokens": tokens,
        "matrix": matrix,
    }


def _collect_presets() -> list[str]:
    seen = set(DEFAULT_PRESET_PROMPTS)
    presets = list(DEFAULT_PRESET_PROMPTS)
    sample_path = ROOT / "data/sample/prompts.txt"
    if sample_path.is_file():
        for line in sample_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and s not in seen:
                seen.add(s)
                presets.append(s)
    return presets


def _list_figures() -> list[dict[str, str]]:
    fig_dir = ROOT / "outputs/figures"
    if not fig_dir.is_dir():
        return []
    titles = {
        "val_loss_curves.png": "Đường cong Validation Loss qua từng Epoch",
        "scaling_params_vs_loss.png": "Đường cong Scaling Law (Số tham số vs Best Val Loss)",
    }
    figs = []
    for p in sorted(fig_dir.glob("*.png")):
        figs.append({"name": p.name, "title": titles.get(p.name, p.name), "url": f"/figures/{p.name}"})
    return figs


def make_handler(registry: ModelRegistry, html_path: Path):
    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stderr.write(f"[demo] {self.address_string()} - {format % args}\n")

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/" or path == "/index.html":
                if not html_path.is_file():
                    self._send_json({"error": "demo_ui.html not found"}, HTTPStatus.NOT_FOUND)
                    return
                content = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if path == "/api/info":
                self._send_json(
                    {
                        "device": str(registry.device),
                        "models": registry.list_models(),
                        "presets": _collect_presets(),
                        "figures": _list_figures(),
                    }
                )
                return

            if path.startswith("/figures/"):
                fname = path[len("/figures/") :]
                # Reject path traversal and non-PNG requests.
                if not fname or "/" in fname or "\\" in fname or ".." in fname or not fname.endswith(".png"):
                    self._send_json({"error": "Invalid figure name"}, HTTPStatus.BAD_REQUEST)
                    return
                fig_path = (ROOT / "outputs/figures" / fname).resolve()
                fig_root = (ROOT / "outputs/figures").resolve()
                if fig_path.parent != fig_root or not fig_path.is_file():
                    self._send_json({"error": "Figure not found"}, HTTPStatus.NOT_FOUND)
                    return
                data = fig_path.read_bytes()
                ctype = mimetypes.guess_type(str(fig_path))[0] or "image/png"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            try:
                body = self._read_json_body()
                if path == "/api/generate":
                    model_id = str(body.get("model_id", "gpt_small"))
                    prompt = str(body.get("prompt", ""))
                    res = run_generation(registry, model_id, prompt, body)
                    self._send_json(res)
                    return

                if path == "/api/inspect":
                    prompt = str(body.get("prompt", ""))
                    model_ids = body.get("model_ids", ["lstm", "gpt_small"])
                    if not isinstance(model_ids, list):
                        raise ValueError("model_ids must be a list")
                    temp = float(body.get("temperature", 1.0))
                    top_k = int(body.get("top_k", 10))
                    res = run_inspect(registry, prompt, [str(m) for m in model_ids], temp, top_k)
                    self._send_json(res)
                    return

                if path == "/api/sampling_sweep":
                    model_id = str(body.get("model_id", "gpt_small"))
                    prompt = str(body.get("prompt", ""))
                    max_new = int(body.get("max_new_tokens", 45))
                    seed = int(body.get("seed", 42))
                    res = run_sampling_sweep(registry, model_id, prompt, max_new, seed)
                    self._send_json(res)
                    return

                if path == "/api/attention":
                    model_id = str(body.get("model_id", "gpt_small"))
                    prompt = str(body.get("prompt", ""))
                    layer = int(body.get("layer", 0))
                    head = int(body.get("head", -1))
                    res = run_attention(registry, model_id, prompt, layer, head)
                    self._send_json(res)
                    return

                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except (ValueError, FileNotFoundError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": f"Internal error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return DemoHandler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run local interactive web demo for Mini-GPT.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    registry = ModelRegistry(device=device)
    html_path = Path(__file__).resolve().with_name("demo_ui.html")
    handler = make_handler(registry, html_path)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Mini-GPT Interactive Lab running at {url} (device={device})")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping demo server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
