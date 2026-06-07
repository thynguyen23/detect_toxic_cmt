"""
Dùng model đã export từ notebook (models/phobert_toxic/).

Ví dụ:
  python inference_toxic.py "Tuyệt vời quá!"
  python inference_toxic.py --model-dir models/phobert_toxic "câu cần kiểm tra"
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import emoji
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from underthesea import word_tokenize

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "phobert_toxic"
LABEL_NAMES = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}


class TextProcessor:
    def __init__(self, slang_dict, bad_words_dict, politics_dict):
        self.slang_map = {str(k).lower(): (v[0] if isinstance(v, list) else v) for k, v in slang_dict.items()}
        if self.slang_map:
            sorted_keys = sorted(self.slang_map.keys(), key=len, reverse=True)
            pattern_str = r"|".join([r"(?<!\w){}(?!\w)".format(re.escape(k)) for k in sorted_keys])
            self.slang_re = re.compile(pattern_str)
        else:
            self.slang_re = None
        self.url_pattern = re.compile(r"https?://\S+|www\.\S+")
        self.social_pattern = re.compile(r"@\w+|#\w+")
        self.emoticon_pattern = re.compile(
            r"[:=;]\s*[\-]?\s*[\)\(dpvo0|\\/[\]_]+|=[))]+|@@|\^\^|t_t|t\.t|:v|:3|xd|[-=]_[-=]"
        )
        self.elongate_pattern = re.compile(
            r"([a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ])\1{2,}"
        )
        bad_words_list = [re.escape(str(w)) for w in bad_words_dict.index]
        self.bad_words_pattern = re.compile(r"|".join([r"(?<!\w){}(?!\w)".format(w) for w in bad_words_list]))
        pol_list = [re.escape(str(k)) for k, v in politics_dict.items() if v.get("type") == 2]
        self.politics_pattern = (
            re.compile(r"|".join([r"(?<!\w){}(?!\w)".format(p) for p in pol_list])) if pol_list else None
        )

    def _normalize_teencode(self, text):
        if not self.slang_re:
            return text
        return self.slang_re.sub(lambda m: self.slang_map.get(m.group(0), m.group(0)), text)

    def _basic_cleaning(self, text):
        text = str(text).lower()
        text = emoji.replace_emoji(text, replace="")
        text = self.url_pattern.sub("", text)
        text = self.social_pattern.sub("", text)
        text = self.emoticon_pattern.sub("", text)
        text = self.elongate_pattern.sub(r"\1", text)
        return " ".join(text.split())

    def _extract_metadata(self, text):
        is_profane = 1 if self.bad_words_pattern.search(text) else 0
        is_political = 1 if (self.politics_pattern and self.politics_pattern.search(text)) else 0
        return is_profane, is_political

    def process(self, text):
        text = self._basic_cleaning(text)
        segmented_text = word_tokenize(text, format="text")
        clean_text = self._normalize_teencode(segmented_text)
        is_profane, is_political = self._extract_metadata(clean_text)
        return clean_text, is_profane, is_political


class CustomPhobertClassifier(nn.Module):
    def __init__(self, num_labels=3, class_weights=None, dropout=0.1, pooling="mean"):
        super().__init__()
        self.phobert = AutoModel.from_pretrained("vinai/phobert-base-v2")
        self.dropout = nn.Dropout(dropout)
        self.pooling = pooling
        self.classifier = nn.Linear(768 + 2, num_labels)
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def _encode_text(self, hidden, attention_mask):
        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).float()
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            return summed / counts
        return hidden[:, 0, :]

    def forward(self, input_ids, attention_mask, is_profane, is_political, labels=None):
        outputs = self.phobert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.dropout(self._encode_text(outputs.last_hidden_state, attention_mask))
        is_profane = is_profane.unsqueeze(1).float()
        is_political = is_political.unsqueeze(1).float()
        combined = torch.cat((pooled, is_profane, is_political), dim=1)
        logits = self.classifier(combined)
        if labels is None:
            return {"logits": logits}
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss = F.cross_entropy(logits, labels, weight=weight)
        return {"loss": loss, "logits": logits}


def load_bundle(model_dir: Path):
    model_dir = Path(model_dir)
    cfg_path = model_dir / "inference_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    max_length = cfg.get("max_length", 128)
    pooling = cfg.get("pooling", "mean")
    dict_dir = model_dir / "dictionaries"
    res = PROJECT_ROOT / "resources"
    if dict_dir.exists():
        res = dict_dir
    processor = TextProcessor(
        slang_dict=pd.read_json(res / "TeenCode_words.json", typ="series"),
        bad_words_dict=pd.read_json(res / "bad_words.json", typ="series"),
        politics_dict=pd.read_json(res / "bad_words_politics.json", typ="series"),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cw = cfg.get("class_weights")
    cw_t = torch.tensor(cw, dtype=torch.float) if cw else None
    model = CustomPhobertClassifier(num_labels=3, class_weights=cw_t, pooling=pooling)
    weights_file = model_dir / "custom_phobert_weights.pth"
    if not weights_file.exists():
        raise FileNotFoundError(f"Chưa có weights: {weights_file}. Chạy notebook cell export trước.")
    try:
        state = torch.load(weights_file, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(weights_file, map_location=device)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    return model, tokenizer, processor, device, max_length


def predict(text: str, model_dir: Path = DEFAULT_MODEL_DIR):
    model, tokenizer, processor, device, max_length = load_bundle(model_dir)
    clean_text, is_profane, is_political = processor.process(text)
    inputs = tokenizer(
        clean_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    profane_t = torch.tensor([is_profane], dtype=torch.float, device=device)
    political_t = torch.tensor([is_political], dtype=torch.float, device=device)
    with torch.no_grad():
        logits = model(input_ids, attention_mask, profane_t, political_t)["logits"]
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()
        pred_id = int(torch.argmax(logits, dim=1).item())
    return {
        "text": text,
        "clean_text": clean_text,
        "is_profane": is_profane,
        "is_political": is_political,
        "label_id": pred_id,
        "label": LABEL_NAMES[pred_id],
        "probabilities": {LABEL_NAMES[k]: probs[k] for k in range(3)},
    }


def main():
    parser = argparse.ArgumentParser(description="Phân loại bình luận độc hại (CLEAN/OFFENSIVE/HATE)")
    parser.add_argument("text", nargs="+", help="Câu cần phân loại")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    sentence = " ".join(args.text)
    result = predict(sentence, args.model_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
