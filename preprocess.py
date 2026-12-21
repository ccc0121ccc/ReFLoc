"""Encode one release of aligned source, AST, CFG and DFG rows."""
import argparse
from pathlib import Path
from typing import List, Optional
import pandas as pd
from torch import nn
from transformers import AutoTokenizer
VIEW_NAMES = ("text", "ast", "cfg", "dfg")
import ast
import json
import re
from typing import Any, Dict

import numpy as np
import torch


MISSING_TEXT = {
    "", "nan", "none", "null",
    "<empty_ast>", "<empty_cfg>", "<empty_dfg>",
    "[]", "null"
}


def _missing(value: Any) -> bool:
    if value is None:
        return True

    if isinstance(value, float) and np.isnan(value):
        return True

    return str(value).strip().lower() in MISSING_TEXT


def parse_ast_tokens(value: Any):
    if _missing(value):
        return []

    if isinstance(value, (list, tuple)):
        return [
            str(x).strip()
            for x in value
            if str(x).strip()
        ]

    text = str(value).strip()

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
            if isinstance(parsed, (list, tuple)):
                return [
                    str(x).strip()
                    for x in parsed
                    if str(x).strip()
                ]
        except Exception:
            pass

    # Keep compatibility with the original CSV parser.
    return [
        token.strip(" '\"")
        for token in text.strip("[]").split(",")
        if token.strip(" '\"")
    ]


def is_valid_ast(value: Any) -> bool:
    return len(parse_ast_tokens(value)) > 0


def is_valid_graph_context(value: Any, view: str) -> bool:
    if _missing(value):
        return False

    text = str(value).strip()

    if text.lower() in MISSING_TEXT:
        return False

    if view not in {"cfg", "dfg"}:
        raise ValueError("view must be cfg or dfg")

    # Empty graph placeholders.
    if re.fullmatch(
        rf"<empty_{view}>",
        text,
        flags=re.IGNORECASE
    ):
        return False

    # Remove only known CFG/DFG structural wrapper tags.
    # Do NOT remove arbitrary angle-bracket expressions:
    # Java operators such as "< (int)(...)" are real code.
    content = re.sub(
        r"</?(?:cfg|dfg)(?:_[a-zA-Z0-9_]+)?\\s*>",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    content = content.strip()

    return bool(content) and content.lower() not in MISSING_TEXT


def build_line_view_mask(frame, line_mask=None):
    """
    Return bool mask [N,4], ordered T/A/C/D.

    T is always considered available for a real source line.
    Padding rows, if supplied through line_mask, are invalid.
    """
    columns = set(frame.columns)

    ast_col = (
        "ast_tokens" if "ast_tokens" in columns
        else "ast" if "ast" in columns
        else None
    )

    required = ["cfg_context", "dfg_context"]

    missing = [c for c in required if c not in columns]

    if ast_col is None:
        missing.append("ast or ast_tokens")

    if missing:
        raise KeyError(
            f"Missing structural columns: {missing}"
        )

    n = len(frame)
    mask = np.ones((n, 4), dtype=np.bool_)

    mask[:, 1] = np.asarray(
        [is_valid_ast(x) for x in frame[ast_col]],
        dtype=np.bool_
    )
    mask[:, 2] = np.asarray(
        [
            is_valid_graph_context(x, "cfg")
            for x in frame["cfg_context"]
        ],
        dtype=np.bool_
    )
    mask[:, 3] = np.asarray(
        [
            is_valid_graph_context(x, "dfg")
            for x in frame["dfg_context"]
        ],
        dtype=np.bool_
    )

    if line_mask is not None:
        real = np.asarray(line_mask, dtype=np.bool_)

        if real.shape != (n,):
            raise ValueError("line_mask must have shape [N]")

        mask &= real[:, None]
        mask[:, 0] = real

    return mask


def _clean_text(value: object, empty: str = "") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return empty
    value = str(value).strip()
    if value.lower() in {"nan", "none", "null"}: return empty
    return value if value else empty


def _view_texts(frame: pd.DataFrame) -> Dict[str, List[str]]:
    required = ["ast_tokens", "cfg_context", "dfg_context"]
    missing = [c for c in required if c not in frame.columns]

    if missing:
        raise KeyError(
            "ReFLoc requires structural columns "
            f"{missing}; do not silently replace them"
        )

    text_values = [
        _clean_text(x, "<empty_code>")
        for x in frame["codelines"].tolist()
    ]

    ast_values = [
        " ".join(parse_ast_tokens(tokens)).strip() or "<empty_ast>"
        for tokens in frame["ast_tokens"].tolist()
    ]

    cfg_values = [
        _clean_text(x, "<empty_cfg>")
        for x in frame["cfg_context"].tolist()
    ]

    dfg_values = [
        _clean_text(x, "<empty_dfg>")
        for x in frame["dfg_context"].tolist()
    ]

    prefixes = {
        "text": "Source code: ",
        "ast": "Abstract syntax tree: ",
        "cfg": "Control flow context: ",
        "dfg": "Data flow context: ",
    }

    return {
        "text": [prefixes["text"] + x for x in text_values],
        "ast": [prefixes["ast"] + x for x in ast_values],
        "cfg": [prefixes["cfg"] + x for x in cfg_values],
        "dfg": [prefixes["dfg"] + x for x in dfg_values],
    }



class FrozenCodeT5ViewEncoder(nn.Module):
    """One frozen CodeT5 encoder called separately for Text/AST/CFG/DFG."""

    def __init__(self, model_name: str, cache_dir: Optional[str] = None,
                 local_files_only: bool = True, encode_batch_size: int = 32):
        super().__init__()

        from transformers import T5EncoderModel
        self.encoder = T5EncoderModel.from_pretrained(
            model_name, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self.hidden_size = int(self.encoder.config.d_model)
        self.encode_batch_size = int(encode_batch_size)
        if self.encode_batch_size <= 0:
            raise ValueError("encode_batch_size must be positive")
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    @staticmethod
    def _masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    @torch.no_grad()
    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        self.encoder.eval()
        pooled_views = []
        for view in VIEW_NAMES:
            ids = batch[f"{view}_input_ids"]
            mask = batch[f"{view}_attention_mask"]
            chunks = []
            for start in range(0, ids.size(0), self.encode_batch_size):
                end = min(start + self.encode_batch_size, ids.size(0))
                out = self.encoder(input_ids=ids[start:end], attention_mask=mask[start:end])
                chunks.append(self._masked_mean(out.last_hidden_state, mask[start:end]))
            if chunks:
                pooled_views.append(torch.cat(chunks, dim=0))
            else:
                pooled_views.append(torch.empty(
                    (0, self.hidden_size), dtype=next(self.encoder.parameters()).dtype,
                    device=ids.device,
                ))
        return torch.stack(pooled_views, dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("csv", "encoder", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv, keep_default_na=False, dtype={"filename": str})
    if "ast_tokens" not in frame:
        frame["ast_tokens"] = frame["ast"]
    if frame.empty or frame.duplicated(["filename", "line_number"]).any():
        raise ValueError("Expected nonempty, unique file and line identifiers")
    mask = build_line_view_mask(frame)
    tokenizer = AutoTokenizer.from_pretrained(str(args.encoder), local_files_only=True)
    encoder = FrozenCodeT5ViewEncoder(str(args.encoder), encode_batch_size=args.batch_size)
    encoder.to(args.device).eval()
    if encoder.hidden_size != 768:
        raise ValueError("ReFLoc requires 768-dimensional CodeT5 embeddings")
    args.output.mkdir(parents=True, exist_ok=False)
    features = np.lib.format.open_memmap(args.output / "features.npy", mode="w+",
                                         dtype=np.float16, shape=(len(frame), 4, 768))
    for start in range(0, len(frame), args.batch_size):
        end = min(start + args.batch_size, len(frame))
        batch = {}
        for view, values in _view_texts(frame.iloc[start:end]).items():
            tokens = tokenizer(values, padding=True, truncation=True, return_tensors="pt",
                               max_length=128 if view == "text" else 256)
            for key in ("input_ids", "attention_mask"):
                batch[f"{view}_{key}"] = tokens[key].to(args.device)
        with torch.autocast("cuda", enabled=args.device == "cuda"):
            features[start:end] = encoder(batch).half().cpu().numpy()
    features.flush()
    np.save(args.output / "view_mask.npy", mask)
    columns = ["filename", "line_number", "codelines", "line_label", "file_label"]
    frame[[c for c in columns if c in frame]].to_csv(args.output / "rows.csv", index=False)


if __name__ == "__main__":
    main()
