#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a FAISS article index from an exported article encoder.")
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tickers-file", type=Path, default=None)
    parser.add_argument("--article-text-field", type=str, default="body")
    parser.add_argument("--title-field", type=str, default="title")
    parser.add_argument("--id-field", type=str, default="id")
    parser.add_argument("--url-field", type=str, default="url")
    parser.add_argument("--date-field", type=str, default="date")
    parser.add_argument("--ticker-symbols-field", type=str, default="ticker_symbols")
    parser.add_argument("--metadata-field", action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--log-every-batches", type=int, default=50)
    parser.add_argument("--attn-implementation-override", type=str, default=None)
    parser.add_argument("--use-amp", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be > 0")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards")
    if args.log_every_batches <= 0:
        raise ValueError("--log-every-batches must be > 0")
    return args


def load_allowed_tickers(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    resolved = path.expanduser()
    if not resolved.exists():
        raise FileNotFoundError(f"Tickers file does not exist: {resolved}")
    tickers = {
        line.strip().upper()
        for line in resolved.read_text().splitlines()
        if line.strip()
    }
    if not tickers:
        raise ValueError(f"Tickers file is empty: {resolved}")
    return tickers


def load_export_metadata(checkpoint_dir: Path) -> dict[str, Any]:
    metadata_path = checkpoint_dir / "training_metadata.json"
    if not metadata_path.exists():
        raise ValueError(f"Missing training_metadata.json in {checkpoint_dir}")
    return json.loads(metadata_path.read_text())


def load_tokenizer(path: Path, *, padding_side: str, truncation_side: str):
    tokenizer = AutoTokenizer.from_pretrained(path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    tokenizer.truncation_side = truncation_side
    return tokenizer


def load_projection_state(projection: nn.Module, projection_path: Path) -> None:
    if isinstance(projection, nn.Identity):
        if projection_path.exists():
            raise ValueError(f"Unexpected projection weights for identity projection: {projection_path}")
        return
    if not projection_path.exists():
        raise ValueError(f"Missing projection weights: {projection_path}")
    state_dict = torch.load(projection_path, map_location="cpu", weights_only=False)
    projection.load_state_dict(state_dict)


def normalize_article_text(text: str) -> str:
    cleaned = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_date_to_ordinal(value: str) -> int:
    text = str(value or "").strip()
    if not text:
        raise ValueError("Article date is empty.")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).date().toordinal()
    except Exception as exc:
        raise ValueError(f"Could not parse article date: {value!r}") from exc


def pad_1d_tensors(
    tensors: Sequence[torch.Tensor],
    *,
    pad_value: int,
    pad_to_multiple_of: int,
    padding_side: str,
) -> torch.Tensor:
    max_len = max(tensor.shape[0] for tensor in tensors)
    if pad_to_multiple_of > 1 and max_len % pad_to_multiple_of != 0:
        max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    batch = torch.full((len(tensors), max_len), pad_value, dtype=tensors[0].dtype)
    for index, tensor in enumerate(tensors):
        if padding_side == "left":
            batch[index, max_len - tensor.shape[0] :] = tensor
        else:
            batch[index, : tensor.shape[0]] = tensor
    return batch


class LastTokenEncoder(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        output_dim: int,
        model_torch_dtype: str,
        attn_implementation: str,
    ) -> None:
        super().__init__()
        torch_dtype = "auto" if model_torch_dtype == "auto" else getattr(torch, model_torch_dtype)
        self.base_model, self.resolved_attn_implementation = self._load_base_model(
            model_name_or_path=model_name_or_path,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
        )
        hidden_dim = getattr(self.base_model.config, "hidden_size", None)
        if hidden_dim is None:
            raise ValueError(f"Unable to infer hidden_size from model config at {model_name_or_path}.")
        base_model_dtype = next(self.base_model.parameters()).dtype
        if output_dim == hidden_dim:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Linear(hidden_dim, output_dim, dtype=base_model_dtype)

    def _load_base_model(
        self,
        *,
        model_name_or_path: str,
        torch_dtype: str | torch.dtype,
        attn_implementation: str,
    ):
        candidates = [attn_implementation]
        if attn_implementation == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
            candidates.append("sdpa")
        last_exc: Exception | None = None
        for candidate in candidates:
            try:
                if candidate == "auto":
                    base_model_config = AutoConfig.from_pretrained(model_name_or_path)
                    attn_kwargs: dict[str, Any] = {}
                else:
                    base_model_config = AutoConfig.from_pretrained(
                        model_name_or_path,
                        attn_implementation=candidate,
                    )
                    attn_kwargs = {"attn_implementation": candidate}
                model = AutoModel.from_pretrained(
                    model_name_or_path,
                    torch_dtype=torch_dtype,
                    config=base_model_config,
                    **attn_kwargs,
                )
                return model, candidate
            except ImportError as exc:
                last_exc = exc
                if candidate == "flash_attention_2" and "flash_attn" in str(exc):
                    continue
                raise
        if last_exc is None:
            raise RuntimeError("Failed to load base model for an unknown reason.")
        raise last_exc

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        sequence_lengths = attention_mask.shape[1] - 1 - attention_mask.flip(dims=[1]).argmax(dim=1)
        batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[batch_indices, sequence_lengths]
        projected = self.projection(pooled)
        return F.normalize(projected, p=2, dim=-1)


class ExportedArticleEncoder(nn.Module):
    def __init__(self, *, checkpoint_dir: Path, metadata: dict[str, Any]) -> None:
        super().__init__()
        base_model_path = checkpoint_dir / "article_encoder" / "base_model"
        projection_path = checkpoint_dir / "article_encoder" / "projection.pt"
        self.encoder = LastTokenEncoder(
            model_name_or_path=str(base_model_path),
            output_dim=int(metadata["output_dim"]),
            model_torch_dtype=metadata["model_torch_dtype"],
            attn_implementation=metadata["resolved_attn_implementation_for_index_build"],
        )
        load_projection_state(self.encoder.projection, projection_path)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids, attention_mask)


class JsonlArticleDataset(Dataset):
    def __init__(
        self,
        *,
        input_jsonl: Path,
        tokenizer,
        article_max_length: int,
        article_text_field: str,
        title_field: str,
        id_field: str,
        url_field: str,
        date_field: str,
        ticker_symbols_field: str,
        metadata_fields: Sequence[str],
        max_records: int,
        allowed_tickers: set[str] | None,
        shard_index: int,
        num_shards: int,
    ) -> None:
        self.input_jsonl = input_jsonl
        self.tokenizer = tokenizer
        self.article_max_length = article_max_length
        self.article_text_field = article_text_field
        self.title_field = title_field
        self.id_field = id_field
        self.url_field = url_field
        self.date_field = date_field
        self.ticker_symbols_field = ticker_symbols_field
        self.metadata_fields = list(metadata_fields)
        self.allowed_tickers = allowed_tickers
        self.shard_index = shard_index
        self.num_shards = num_shards
        self.offsets: List[int] = []
        self._file_handle = None

        matched_records = 0
        with input_jsonl.open() as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if self.allowed_tickers is not None:
                    record = json.loads(line)
                    ticker_symbols_raw = record.get(self.ticker_symbols_field, [])
                    if isinstance(ticker_symbols_raw, str):
                        ticker_symbols = {ticker_symbols_raw.strip().upper()} if ticker_symbols_raw.strip() else set()
                    elif isinstance(ticker_symbols_raw, list):
                        ticker_symbols = {str(item).strip().upper() for item in ticker_symbols_raw if str(item).strip()}
                    else:
                        ticker_symbols = set()
                    if not ticker_symbols.intersection(self.allowed_tickers):
                        continue
                if matched_records % self.num_shards != self.shard_index:
                    matched_records += 1
                    continue
                self.offsets.append(offset)
                matched_records += 1
                if max_records > 0 and len(self.offsets) >= max_records:
                    break

        if not self.offsets:
            raise ValueError(f"No records found in {input_jsonl}")

    def __len__(self) -> int:
        return len(self.offsets)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file_handle"] = None
        return state

    def _get_file_handle(self):
        if self._file_handle is None:
            self._file_handle = self.input_jsonl.open()
        return self._file_handle

    def _load_record(self, index: int) -> Dict[str, Any]:
        handle = self._get_file_handle()
        handle.seek(self.offsets[index])
        line = handle.readline()
        if not line:
            raise ValueError(f"Failed to read record {index} from {self.input_jsonl}")
        return json.loads(line)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self._load_record(index)
        article_text = record.get(self.article_text_field)
        if not isinstance(article_text, str) or not article_text.strip():
            raise ValueError(
                f"Record {index} missing non-empty article text field '{self.article_text_field}'."
            )
        title = str(record.get(self.title_field, "") or "")
        article_id = record.get(self.id_field)
        if not isinstance(article_id, str) or not article_id:
            article_id = str(index)
        article_date = str(record.get(self.date_field, "") or "")
        published_ordinal = parse_date_to_ordinal(article_date)
        ticker_symbols_raw = record.get(self.ticker_symbols_field, [])
        if isinstance(ticker_symbols_raw, str):
            ticker_symbols = [ticker_symbols_raw] if ticker_symbols_raw else []
        elif isinstance(ticker_symbols_raw, list):
            ticker_symbols = [str(item).upper() for item in ticker_symbols_raw if str(item).strip()]
        else:
            ticker_symbols = []
        if self.allowed_tickers is not None:
            ticker_symbols = [ticker for ticker in ticker_symbols if ticker in self.allowed_tickers]
        cleaned_article_text = normalize_article_text(article_text)

        tokens = self.tokenizer(
            cleaned_article_text,
            truncation=True,
            max_length=self.article_max_length,
        )

        corpus_record: Dict[str, Any] = {
            "row_id": index,
            "article_id": article_id,
            "title": title,
            "url": str(record.get(self.url_field, "") or ""),
            "date": article_date,
            "published_ordinal": published_ordinal,
            "ticker_symbols": ticker_symbols,
            "contents": f"{title}\n{cleaned_article_text}" if title else cleaned_article_text,
        }
        for field in self.metadata_fields:
            corpus_record[field] = record.get(field)

        return {
            "input_ids": torch.tensor(tokens["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(tokens["attention_mask"], dtype=torch.long),
            "corpus_record": corpus_record,
        }


class ArticleBatchCollator:
    def __init__(self, *, pad_token_id: int, pad_to_multiple_of: int, padding_side: str) -> None:
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of
        self.padding_side = padding_side

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "input_ids": pad_1d_tensors(
                [item["input_ids"] for item in batch],
                pad_value=self.pad_token_id,
                pad_to_multiple_of=self.pad_to_multiple_of,
                padding_side=self.padding_side,
            ),
            "attention_mask": pad_1d_tensors(
                [item["attention_mask"] for item in batch],
                pad_value=0,
                pad_to_multiple_of=self.pad_to_multiple_of,
                padding_side=self.padding_side,
            ),
            "corpus_records": [item["corpus_record"] for item in batch],
        }


def get_amp_dtype(model: nn.Module) -> torch.dtype:
    model_dtype = next(model.parameters()).dtype
    if model_dtype == torch.float16:
        return torch.float16
    return torch.bfloat16


def main() -> None:
    args = parse_args()
    import faiss
    overall_start = time.perf_counter()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_export_metadata(args.checkpoint_dir)
    requested_attn_implementation = args.attn_implementation_override or metadata["attn_implementation"]
    metadata["resolved_attn_implementation_for_index_build"] = requested_attn_implementation
    allowed_tickers = load_allowed_tickers(args.tickers_file)
    tokenizer = load_tokenizer(
        args.checkpoint_dir / "article_encoder" / "tokenizer",
        padding_side=metadata.get("question_padding_side", "left"),
        truncation_side=metadata.get("article_truncation_side", "right"),
    )
    dataset = JsonlArticleDataset(
        input_jsonl=args.input_jsonl,
        tokenizer=tokenizer,
        article_max_length=int(metadata["article_max_length"]),
        article_text_field=args.article_text_field,
        title_field=args.title_field,
        id_field=args.id_field,
        url_field=args.url_field,
        date_field=args.date_field,
        ticker_symbols_field=args.ticker_symbols_field,
        metadata_fields=args.metadata_field,
        max_records=args.max_records,
        allowed_tickers=allowed_tickers,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    collator = ArticleBatchCollator(
        pad_token_id=tokenizer.pad_token_id,
        pad_to_multiple_of=int(metadata.get("pad_to_multiple_of", 8)),
        padding_side=metadata.get("question_padding_side", "left"),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ExportedArticleEncoder(checkpoint_dir=args.checkpoint_dir, metadata=metadata).to(device)
    model.eval()
    amp_dtype = get_amp_dtype(model)
    amp_enabled = args.use_amp and device.type == "cuda"

    corpus_path = args.output_dir / "corpus.jsonl"
    offsets_path = args.output_dir / "corpus_offsets.npy"
    index_path = args.output_dir / "index.faiss"
    embeddings_path = args.output_dir / "embeddings.npy"
    published_ordinals_path = args.output_dir / "published_ordinals.npy"
    ticker_to_row_ids_path = args.output_dir / "ticker_to_row_ids.json"
    manifest_path = args.output_dir / "manifest.json"

    embedding_chunks: List[np.ndarray] = []
    offsets: List[int] = []
    published_ordinals: List[int] = []
    ticker_to_rows: Dict[str, List[int]] = {}

    encode_start = time.perf_counter()
    with torch.no_grad(), corpus_path.open("w") as corpus_handle:
        processed_records = 0
        for batch_index, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            amp_context = torch.autocast(device_type="cuda", dtype=amp_dtype) if amp_enabled else torch.no_grad()
            with amp_context:
                embeddings = model(input_ids=input_ids, attention_mask=attention_mask)
            embedding_chunks.append(embeddings.detach().cpu().to(torch.float32).numpy())
            for record in batch["corpus_records"]:
                offsets.append(corpus_handle.tell())
                corpus_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                published_ordinals.append(int(record["published_ordinal"]))
                for ticker in record.get("ticker_symbols", []):
                    ticker_to_rows.setdefault(str(ticker).upper(), []).append(int(record["row_id"]))
            processed_records += len(batch["corpus_records"])
            if batch_index % args.log_every_batches == 0:
                elapsed_s = time.perf_counter() - overall_start
                print(
                    json.dumps(
                        {
                            "event": "article_index_progress",
                            "shard_index": args.shard_index,
                            "num_shards": args.num_shards,
                            "batch_index": batch_index,
                            "processed_records": processed_records,
                            "elapsed_s": round(elapsed_s, 2),
                            "records_per_s": round(processed_records / max(elapsed_s, 1e-9), 2),
                        }
                    ),
                    flush=True,
                )
    encode_elapsed_s = time.perf_counter() - encode_start

    index_write_start = time.perf_counter()
    embeddings_np = np.concatenate(embedding_chunks, axis=0)
    if embeddings_np.dtype != np.float32:
        embeddings_np = embeddings_np.astype(np.float32, copy=False)

    index = faiss.IndexFlatIP(embeddings_np.shape[1])
    index.add(embeddings_np)
    faiss.write_index(index, str(index_path))
    np.save(embeddings_path, embeddings_np)
    np.save(offsets_path, np.asarray(offsets, dtype=np.int64))
    np.save(published_ordinals_path, np.asarray(published_ordinals, dtype=np.int32))
    ticker_to_row_ids_path.write_text(json.dumps(ticker_to_rows, sort_keys=True))
    index_write_elapsed_s = time.perf_counter() - index_write_start
    total_elapsed_s = time.perf_counter() - overall_start

    manifest = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "input_jsonl": str(args.input_jsonl),
        "shard_index": int(args.shard_index),
        "num_shards": int(args.num_shards),
        "record_count": int(embeddings_np.shape[0]),
        "embedding_dim": int(embeddings_np.shape[1]),
        "index_path": str(index_path),
        "embeddings_path": str(embeddings_path),
        "corpus_path": str(corpus_path),
        "offsets_path": str(offsets_path),
        "published_ordinals_path": str(published_ordinals_path),
        "ticker_to_row_ids_path": str(ticker_to_row_ids_path),
        "article_text_field": args.article_text_field,
        "title_field": args.title_field,
        "id_field": args.id_field,
        "url_field": args.url_field,
        "date_field": args.date_field,
        "ticker_symbols_field": args.ticker_symbols_field,
        "metadata_fields": list(args.metadata_field),
        "requested_attn_implementation": requested_attn_implementation,
        "resolved_attn_implementation": getattr(model.encoder, "resolved_attn_implementation", requested_attn_implementation),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "event": "article_index_complete",
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "record_count": int(embeddings_np.shape[0]),
                "embedding_dim": int(embeddings_np.shape[1]),
                "encode_elapsed_s": round(encode_elapsed_s, 2),
                "index_write_elapsed_s": round(index_write_elapsed_s, 2),
                "total_elapsed_s": round(total_elapsed_s, 2),
                "records_per_s": round(float(embeddings_np.shape[0]) / max(total_elapsed_s, 1e-9), 2),
                "resolved_attn_implementation": getattr(
                    model.encoder, "resolved_attn_implementation", requested_attn_implementation
                ),
            }
        ),
        flush=True,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
