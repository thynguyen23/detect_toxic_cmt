# Phát hiện bình luận độc hại tiếng Việt — `detect_toxic_cmt (2).ipynb`

Tài liệu hướng dẫn cho notebook huấn luyện **PhoBERT** phân loại bình luận 3 lớp, kèm **Responsible AI** (5 tiêu chí).

---

## 1. Tổng quan

| Mục | Chi tiết |
|-----|----------|
| **Mục tiêu** | Phát hiện bình luận độc hại tiếng Việt trên mạng xã hội / môi trường học đường |
| **Model** | Fine-tune `vinai/phobert-base-v2` |
| **Nhãn** | `0` CLEAN (Sạch) · `1` OFFENSIVE (Độc hại) · `2` HATE (Xúc phạm) |
| **Ngôn ngữ** | Tiếng Việt (có xử lý teen code) |
| **Script inference** | `inference_toxic.py` (sau khi export model) |

---

## 2. Cấu trúc thư mục

```
Data/
├── detect_toxic_cmt (2).ipynb      # Notebook chính
├── detect_toxic_cmt (2).md         # Tài liệu này
├── requirements.txt                # Local / venv
├── inference_toxic.py              # Dự đoán từ CLI
├── resources/
│   ├── SensitiveWords_dic/
│   │   ├── bad_words.json
│   │   └── bad_words_politics.json
│   └── TeenCode_dic/
│       └── TeenCode_words.json
├── data/
│   ├── Raw/                        # train.csv, dev.csv, test.csv
│   └── Cleaned/                    # *_cleaned.csv (tự sinh nếu chưa có)
├── models/phobert_toxic/           # Model export
├── results_phobert/                # Checkpoint huấn luyện
└── logs/toxic_audit/               # Audit log Responsible AI
```

Notebook tự tìm `PROJECT_ROOT` bằng cách kiểm tra tồn tại `resources/SensitiveWords_dic/bad_words.json`.

---

## 3. Yêu cầu môi trường

### Local

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
jupyter lab
```

### Google Colab

- **Runtime → Change runtime type → GPU** (T4 trở lên khuyến nghị)
- Upload/clone project; đảm bảo có `resources/` và `data/Cleaned/`
- Chạy **CELL 1 (pip)** một lần → **Restart session** nếu được báo → chạy cell Import

---

## 4. Luồng notebook (theo thứ tự cell)

### Phần A — Chuẩn bị

| Bước | Nội dung |
|------|----------|
| 1 | Cài thư viện (Colab / local) |
| 2 | Mount Google Drive (Colab, tùy chọn) |
| 3 | Import thư viện, cấu hình `PROJECT_ROOT`, hyperparameter |

### Phần B — Dữ liệu & tiền xử lý

| Bước | Nội dung |
|------|----------|
| 4 | `set_seed(42)` — reproducibility |
| 5 | `TextProcessor`: làm sạch, teen code, metadata `is_profane` / `is_political` |
| 6 | Load từ điển (bad words, politics, teencode) |
| 7 | Load train / dev / test (Cleaned hoặc Raw → Cleaned) |
| 8 | Phân bố nhãn |
| 9 | Loại bỏ `clean_text` null/rỗng |

### Phần C — Tokenize & huấn luyện

| Bước | Nội dung |
|------|----------|
| 10 | Tokenizer PhoBERT, chọn `MAX_LENGTH` (p95, cap 128) |
| 11 | Augmentation nhẹ cho OFFENSIVE/HATE + `HateSpeechDataset` |
| 12 | Encode train/dev/test |
| 13 | Class weight cân bằng nhãn thiểu số |
| 14 | **Huấn luyện** `CustomPhobertClassifier` |
| 15 | **Đánh giá** dev + test (hold-out) |

### Phần D — Responsible AI (sau khi train xong)

| Bước | Tiêu chí | Người |
|------|----------|-------|
| 0 | Helpers: `infer_comment`, `batch_predict_df`, `metrics_from_preds` | — |
| 1 | **Robustness** — stress test + ablation Clever Hans | Bảo |
| 2 | **Transparency** — Occlusion XAI | Quốc Anh |
| 3 | **AI Ethics** — markdown (đọc / báo cáo) | Quốc Anh |
| 4 | **Fairness** — FPR/F1 theo nhóm proxy | Đạt |
| 5 | **Responsible AI** — HITL + audit log + model card | Đạt |

### Phần E — Inference & export

| Bước | Nội dung |
|------|----------|
| — | `predict_comment()` — demo dự đoán |
| — | Export weights, tokenizer, `inference_config.json` |
| — | `load_saved_model()` — load lại không cần trainer |

---

## 5. Kiến trúc model

```
Input (free_text)
    ↓
TextProcessor
    ├── clean_text (segment + teen code normalize)
    ├── is_profane   (0/1)
    └── is_political (0/1)
    ↓
PhoBERT (mean pooling)  →  vector 768
    ↓
Concat [768 + is_profane + is_political]
    ↓
Linear classifier → 3 lớp (CLEAN / OFFENSIVE / HATE)
```

### Hyperparameter mặc định

| Tham số | Giá trị |
|---------|--------|
| `LEARNING_RATE` | `2e-5` |
| `NUM_TRAIN_EPOCHS` | `4` |
| `POOLING` | `mean` |
| `MAX_LENGTH` | ~96–128 (từ p95 token train) |
| `AUGMENT_COPIES` | `1` (OFFENSIVE/HATE) |
| Batch size | 16 nếu MAX_LENGTH ≥ 96, else 32 |
| Metric chọn model | `f1_macro` trên dev |
| Early stopping | patience = 2 (nếu transformers hỗ trợ) |

---

## 6. Tiền xử lý (`TextProcessor`)

1. Lowercase, xóa emoji, URL, @mention, hashtag, emoticon  
2. Rút gọn ký tự lặp (`nguuu` → `ngu`)  
3. `underthesea` word tokenize  
4. Chuẩn hóa teen code qua `TeenCode_words.json`  
5. Trích metadata: từ nhạy cảm (`bad_words.json`), chính trị (`bad_words_politics.json`)

---

## 7. Responsible AI — Tóm tắt tiêu chí & cách xử lý

### 7.1 Robustness (Bảo)

**Vấn đề:** Model yếu khi dữ liệu thực tế lệch train; học mẹo từ điển (Clever Hans).

**Xử lý:**
- Stress test 10 câu (teen code, typo, emoji, ngữ cảnh trung tính…)
- Ablation: **Full model** vs **Text-only** (`zero_metadata=True`)
- So sánh F1 / FPR trên ~800 mẫu test

### 7.2 Transparency (Quốc Anh)

**Vấn đề:** Black-box — không biết vì sao bị gắn nhãn.

**Xử lý:** `explain_comment()` — occlusion XAI (che từng token UNK, đo drop xác suất) + biểu đồ + giải thích tiếng Việt.

### 7.3 AI Ethics (Quốc Anh)

**Vấn đề:** Privacy, false positive, giám sát quá mức, lạm dụng kiểm duyệt.

**Xử lý:** Nguyên tắc vận hành + audit log hash text + AI chỉ gợi ý, giáo viên quyết định cuối.

### 7.4 Fairness (Đạt)

**Vấn đề:** Thiên vị nhóm hay dùng teen code / câu ngắn.

**Xử lý:** `fairness_report()` — chia nhóm proxy, metric chính **FPR trên CLEAN**:

| Nhóm | Tiêu chí |
|------|----------|
| `high_teencode` / `low_teencode` | ≥15% token teen code |
| `has_profane_flag` / `no_profane_flag` | Có từ trong bad_words |
| `short` / `long` | <6 vs ≥6 token |

**Equity:** FPR teen code cao → human review (cell 5).

### 7.5 Responsible AI (Đạt)

**Vấn đề:** AI không được tự quyết trong môi trường nhạy cảm.

**Xử lý:**

```
Input → predict + XAI → decide_action() → AUTO_PASS | AUTO_FLAG | HUMAN_REVIEW
                                              ↓
                                    audit_log.jsonl + MODEL_CARD.json
```

| Ngưỡng | Giá trị |
|--------|---------|
| `THRESHOLD_HIGH` | 0.85 |
| `THRESHOLD_LOW` | 0.60 |
| `TEENCODE_EQUITY_THRESHOLD` | 0.15 |

---

## 8. Output sau khi chạy

| File / thư mục | Mô tả |
|----------------|--------|
| `results_phobert/` | Checkpoint huấn luyện |
| `models/phobert_toxic/custom_phobert_weights.pth` | Trọng số model |
| `models/phobert_toxic/tokenizer/` | Tokenizer |
| `models/phobert_toxic/inference_config.json` | Cấu hình inference |
| `models/phobert_toxic/dictionaries/` | Copy từ điển |
| `models/phobert_toxic/MODEL_CARD.json` | Model card (Responsible AI) |
| `logs/toxic_audit/audit_log.jsonl` | Nhật ký quyết định (hash text) |

### Inference CLI

```bash
python inference_toxic.py "Tuyệt vời quá!"
python inference_toxic.py --model-dir models/phobert_toxic "câu cần kiểm tra"
```

---

## 9. Lỗi thường gặp (Colab)

| Lỗi | Cách xử lý |
|-----|------------|
| `cannot import name '_center' from numpy._core.umath` | CELL 1 pip → **Restart session** → cell Import (bỏ cell pip) |
| `numpy.dtype size changed` | Giống trên — pin numpy/pandas/sklearn cùng lúc |
| OOM khi train | Giảm batch (8) hoặc `MAX_LENGTH` (96) |
| `underthesea` lỗi lần đầu | Cần mạng; chạy lại cell |
| Không tìm thấy data | Kiểm tra `resources/` và `data/Cleaned/` trong `PROJECT_ROOT` |

---

## 10. Phân công nhóm (gợi ý báo cáo)

| Thành viên | Tiêu chí | Deliverable |
|------------|----------|-------------|
| **Bảo** | Robustness | Bảng stress test + ablation Full vs Text-only |
| **Quốc Anh** | Transparency + Ethics | Biểu đồ XAI + bảng rủi ro & biện pháp |
| **Đạt** | Fairness + Responsible AI | Bảng fairness + demo pipeline + audit log |

---

## 11. Hạn chế đã biết

- Fairness dùng **nhóm proxy**, chưa có nhãn vùng miền thật.
- Metadata `is_profane` có thể gây Clever Hans — đã có ablation kiểm tra.
- Robustness / Fairness chạy trên mẫu con (800–1200) để tiết kiệm thời gian Colab.
- `AUTO_FLAG` vẫn cần giáo viên xác nhận trước xử lý kỷ luật.

---

*Tài liệu đi kèm notebook `detect_toxic_cmt (2).ipynb` — UIT, nhóm phát hiện bình luận độc hại + Responsible AI.*
