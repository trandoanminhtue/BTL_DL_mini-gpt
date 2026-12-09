# Mini-GPT tiếng Việt (Đề tài 9)

Xây dựng và huấn luyện mô hình ngôn ngữ kiểu **GPT (Decoder-only Transformer) từ đầu** trên văn bản tiếng Việt bằng PyTorch, đối sánh công bằng với hai baseline **N-gram** và **LSTM**, đồng thời mở rộng khảo sát **Scaling Law**, chiến lược **Decoding/Sampling** và **Instruction-Tuning (SFT)**.

---

## Dữ liệu sử dụng

- **Dữ liệu Pretraining (Wikipedia tiếng Việt — 20,000 bài, bản `20231101.vi`):** [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia)
- **Dữ liệu Instruction-Tuning / SFT (3,000 mẫu tiếng Việt):** [`bkai-foundation-models/vi-alpaca`](https://huggingface.co/datasets/bkai-foundation-models/vi-alpaca)

---

## Cấu trúc dự án

```text
configs/               # YAML: default, ngram, lstm, gpt_{tiny,small,medium}, instruct, instruct_3k, smoke
data/sample/           # Corpus mẫu, instruct.jsonl (20 mẫu) và prompts mẫu
data/processed/        # train/valid/test.txt và instruct_vi_3k.jsonl (tạo bằng script)
data/tokenizer/        # tokenizer.json (Byte-level BPE 16k — tạo bằng script)
src/minigpt/
  models/              # gpt.py, lstm.py, ngram.py, factory.py
  data/                # corpus.py (article-level split), tokenizer.py (NFC BPE), dataset.py
  train/               # trainer.py (AdamW, Cosine LR, AMP), checkpoint.py (SHA-256 binding)
  eval/                # perplexity.py (NLL & PPL trên toàn bộ target tokens)
  generate/            # sampler.py (Greedy, Temperature, Top-k, Top-p, Repetition Penalty)
scripts/               # CLI: prepare_corpus, train_tokenizer, train, evaluate, generate, compare_sampling, plot_scaling
tests/                 # 13 unit tests kiểm tra forward, causal mask, data leakage, BPE, YAML
outputs/               # Kết quả PPL JSON, biểu đồ (outputs/figures/), và sampling sweep
checkpoints/           # Config, history.json, model_info.json, tokenizer.sha256 (trọng số tải từ Drive)
papers/                # Báo cáo định dạng ACL
slides/                # Slide thuyết trình
```

---

## Cài đặt môi trường

Yêu cầu **Python 3.10+**.

```powershell
git clone https://github.com/trandoanminhtue/BTL_DL_mini-gpt.git
cd BTL_DL_mini-gpt
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e .
python scripts/check_env.py
```

Kiểm tra toàn bộ unit tests (không cần GPU hay checkpoint):

```powershell
python -m pytest tests -q
```

---

## Tải trọn bộ trọng số & kết quả sau huấn luyện (Google Drive)

Do các file trọng số sau huấn luyện (`.pt`, `checkpoints/ngram/best.json`) có dung lượng lớn vượt quá giới hạn 100 MB của GitHub, toàn bộ sản phẩm đầu ra đầy đủ sau khi chạy hoàn chỉnh được lưu trữ tại:

- **Google Drive:** [Thư mục Checkpoints & Outputs đầy đủ sau huấn luyện](https://drive.google.com/drive/folders/1LBqnY1FwdaxFTje-2qjQH4meva_e0-ej)

Thư mục Drive bao gồm đầy đủ:
- **`checkpoints/`**: Trọng số tốt nhất (`best.pt` / `ngram/best.json`), `last.pt`, `tokenizer.json`, `tokenizer.sha256`, `history.json`, `config.yaml`, `model_info.json` của toàn bộ 6 mô hình (`ngram`, `lstm`, `gpt_tiny`, `gpt_small`, `gpt_medium`, `gpt_small_instruct`).
- **`outputs/`**: Toàn bộ file kết quả Test PPL (`ppl_*_best_test.json`), các biểu đồ huấn luyện / Scaling / Attention (`outputs/figures/`), và kết quả so sánh chiến lược sinh văn bản (`outputs/sampling/`).

**Cách ghép vào dự án để chạy ngay (không cần train lại từ đầu):**
1. Tải về và giải nén hai thư mục `checkpoints/` và `outputs/` từ link Google Drive trên.
2. Đặt đè vào thư mục gốc của repo (`BTL_DL_mini-gpt/checkpoints/` và `BTL_DL_mini-gpt/outputs/`).
3. Lúc này dự án đã đầy đủ để chạy trực tiếp `generate.py`, `compare_sampling.py`, `plot_scaling.py` (hoặc chạy `evaluate.py` sau khi chuẩn bị `data/processed/test.txt`).

---

## Quy trình tái lập kết quả (huấn luyện từ đầu)

### 1. Chuẩn bị dữ liệu & Tokenizer (Wikipedia-VI)

```powershell
python scripts/prepare_corpus.py --source wikipedia --config configs/default.yaml
python scripts/train_tokenizer.py --config configs/default.yaml
```

*(Với nguồn dữ liệu cục bộ, có thể chạy `python scripts/prepare_corpus.py --source local --local-path path\to\corpus.txt`.)*

### 2. Huấn luyện các mô hình

```powershell
python scripts/train.py --config configs/ngram.yaml
python scripts/train.py --config configs/lstm.yaml
python scripts/train.py --config configs/gpt_tiny.yaml
python scripts/train.py --config configs/gpt_small.yaml
python scripts/train.py --config configs/gpt_medium.yaml
```

**Instruction-Tuning (sau khi có `checkpoints/gpt_small/best.pt` và file `data/processed/instruct_vi_3k.jsonl` trích từ `bkai-foundation-models/vi-alpaca`):**

```powershell
python scripts/train.py --config configs/instruct_3k.yaml --instruct --init-ckpt checkpoints/gpt_small/best.pt --run-name gpt_small_instruct
```

### 3. Đánh giá Perplexity, Sinh văn bản & Vẽ biểu đồ

```powershell
python scripts/evaluate.py --config configs/ngram.yaml --split test
python scripts/evaluate.py --config configs/lstm.yaml --split test
python scripts/evaluate.py --config configs/gpt_tiny.yaml --ckpt checkpoints/gpt_tiny/best.pt --split test
python scripts/evaluate.py --config configs/gpt_small.yaml --ckpt checkpoints/gpt_small/best.pt --split test
python scripts/evaluate.py --config configs/gpt_medium.yaml --ckpt checkpoints/gpt_medium/best.pt --split test

python scripts/generate.py --config configs/gpt_small.yaml --ckpt checkpoints/gpt_small/best.pt --prompt "Hà Nội là thủ đô của" --temperature 0.7 --top-p 0.9 --top-k 50
python scripts/compare_sampling.py --ckpt checkpoints/gpt_small/best.pt
python scripts/plot_scaling.py
```

---

## Kiến trúc các mô hình

Tất cả các mô hình sử dụng chung bộ từ vựng **Byte-level BPE (`vocab_size = 16,000`, chuẩn `NFC`)** và cửa sổ ngữ cảnh **`256` tokens** (`tie_weights = true` cho mạng nơ-ron):

| Mô hình | Cấu hình chính | Tham số | Vai trò |
|---|---|---|---|
| `ngram` | Trigram (`order = 3`), làm mượt nội suy `[0.1, 0.3, 0.6]` | Bảng đếm | Baseline thống kê |
| `lstm` | 2 lớp LSTM, `embed_dim = 256`, `hidden_dim = 512`, `dropout = 0.3` | 7,905,280 (~7.91M) | Baseline nơ-ron |
| `gpt_tiny` | 4 lớp, 4 heads, `d_model = 256` | 7,321,088 (~7.32M) | Scaling (nhỏ hơn LSTM) |
| `gpt_small` | 8 lớp, 6 heads, `d_model = 384` | 20,438,784 (~20.44M) | **Mô hình chính** |
| `gpt_medium` | 6 lớp, 8 heads, `d_model = 512` | 27,238,400 (~27.24M) | Scaling (cỡ lớn) |
| `gpt_small_instruct` | Khởi tạo từ `gpt_small`, `response_only_loss = true` | 20,438,784 (~20.44M) | Mở rộng SFT 3k mẫu |

---

## Kết quả thực nghiệm (Wikipedia-VI 20k bài)

Huấn luyện trên 20,000 bài Wikipedia tiếng Việt (`20231101.vi`), chia **article-level** `90% / 5% / 5%` (`seed = 42`) chống rò rỉ dữ liệu, BPE 16,000 chỉ huấn luyện trên tập `train` (`SHA-256: 16f9d1a97972...`). Đánh giá nhất quán trên đúng **1,812,397 target tokens** của tập `test`:

| Mô hình | Tham số | Epochs | Best Val PPL | Test NLL | Test PPL | File kết quả |
|---|---|---|---|---|---|---|
| `ngram` | — | 1 pass | 100.50 | 4.602 | 99.67 | `outputs/ppl_ngram_best_test.json` |
| `lstm` | 7.91M | 8 | 65.04 | 4.166 | 64.47 | `outputs/ppl_lstm_best_test.json` |
| `gpt_tiny` | 7.32M | 6 | 49.14 | 3.902 | 49.48 | `outputs/ppl_gpt_tiny_best_test.json` |
| `gpt_small` | 20.44M | 8 | 30.86 | 3.441 | 31.21 | `outputs/ppl_gpt_small_best_test.json` |
| `gpt_medium` | 27.24M | 8 | 30.03 | 3.413 | **30.37** | `outputs/ppl_gpt_medium_best_test.json` |

Các kết quả mở rộng khác:
- **Scaling & Hội tụ:** `outputs/figures/chart_main_ppl.png`, `outputs/figures/chart_scaling.png`, `outputs/figures/chart_val_curves.png` (và các file gốc `outputs/figures/scaling_params_vs_loss.png`, `outputs/figures/val_loss_curves.png`). Đáng chú ý, `gpt_tiny` (7.32M) ít tham số hơn `lstm` (7.91M) nhưng giảm tới **15.0 điểm PPL** (`49.48` vs `64.47`).
- **Decoding / Sampling:** `outputs/sampling/gpt_small/best/sampling_sweep.txt` (so sánh Greedy `T = 0.0`, Temperature `T = 0.7 / 1.0`, Top-k `20 / 50`, Top-p `0.9`).
- **Instruction-Tuning (SFT 3,000 mẫu):** `checkpoints/gpt_small_instruct/` fine-tune 3 epochs (282 steps, `lr = 5e-5`) từ `gpt_small` với `configs/instruct_3k.yaml` trên 3,000 mẫu [`bkai-foundation-models/vi-alpaca`](https://huggingface.co/datasets/bkai-foundation-models/vi-alpaca); `train_loss` giảm từ `3.285` xuống `2.406`, `val_ppl` trên tập SFT 3k giảm từ `13.39` xuống `8.64` (`outputs/figures/chart_sft_curve.png`).
- **Trực quan hóa Attention:** `outputs/figures/chart_attention.png` (Causal Self-Attention Heatmap Layer 7 của `gpt_small`).

---

## Kiến thức gắn với mã nguồn

- **Language modeling & Perplexity:** `src/minigpt/eval/perplexity.py`
- **Transformer Decoder & Causal Self-Attention:** `src/minigpt/models/gpt.py`
- **Byte-level BPE & chuẩn hóa NFC tiếng Việt:** `src/minigpt/data/tokenizer.py`
- **Chia dữ liệu article-level & SFT loss masking:** `src/minigpt/data/corpus.py`, `src/minigpt/data/dataset.py`
- **Decoding (Greedy, Temperature, Top-k, Top-p, Repetition Penalty):** `src/minigpt/generate/sampler.py`
