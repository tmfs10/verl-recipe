#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoConfig, AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


def load_export_metadata(checkpoint_dir: Path) -> dict[str, Any]:
    metadata_path = checkpoint_dir / "training_metadata.json"
    if not metadata_path.exists():
        raise ValueError(f"Missing training_metadata.json in {checkpoint_dir}")
    return json.loads(metadata_path.read_text())


def load_index_manifest(index_path: Path) -> dict[str, Any]:
    manifest_path = index_path.parent / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"Missing manifest.json next to index: {manifest_path}")
    return json.loads(manifest_path.read_text())


def parse_date_to_ordinal(value: str) -> int:
    text = str(value or "").strip()
    if not text:
        raise ValueError("Date value is empty.")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).date().toordinal()
    except Exception as exc:
        raise ValueError(f"Could not parse date: {value!r}") from exc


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
        if attn_implementation == "auto":
            base_model_config = AutoConfig.from_pretrained(model_name_or_path)
            attn_kwargs: dict[str, Any] = {}
        else:
            base_model_config = AutoConfig.from_pretrained(
                model_name_or_path,
                attn_implementation=attn_implementation,
            )
            attn_kwargs = {"attn_implementation": attn_implementation}

        self.base_model = AutoModel.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            config=base_model_config,
            **attn_kwargs,
        )
        hidden_dim = getattr(self.base_model.config, "hidden_size", None)
        if hidden_dim is None:
            raise ValueError(f"Unable to infer hidden_size from model config at {model_name_or_path}.")
        base_model_dtype = next(self.base_model.parameters()).dtype
        if output_dim == hidden_dim:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Linear(hidden_dim, output_dim, dtype=base_model_dtype)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state
        sequence_lengths = attention_mask.shape[1] - 1 - attention_mask.flip(dims=[1]).argmax(dim=1)
        batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[batch_indices, sequence_lengths]
        projected = self.projection(pooled)
        return F.normalize(projected, p=2, dim=-1)


class ExportedQuestionEncoder(nn.Module):
    def __init__(self, *, checkpoint_dir: Path, metadata: dict[str, Any]) -> None:
        super().__init__()
        base_model_path = checkpoint_dir / "question_encoder" / "base_model"
        projection_path = checkpoint_dir / "question_encoder" / "projection.pt"
        self.encoder = LastTokenEncoder(
            model_name_or_path=str(base_model_path),
            output_dim=int(metadata["output_dim"]),
            model_torch_dtype=metadata["model_torch_dtype"],
            attn_implementation=metadata["attn_implementation"],
        )
        load_projection_state(self.encoder.projection, projection_path)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids, attention_mask)


class JsonlCorpus:
    def __init__(self, corpus_path: Path, offsets_path: Path) -> None:
        self.corpus_path = corpus_path
        self.offsets = np.load(offsets_path)
        self._handle = corpus_path.open()
        self._lock = threading.Lock()

    def get(self, row_id: int) -> Dict[str, Any]:
        with self._lock:
            self._handle.seek(int(self.offsets[row_id]))
            line = self._handle.readline()
        if not line:
            raise ValueError(f"Missing corpus row {row_id} in {self.corpus_path}")
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"Corpus row {row_id} decoded to {type(record).__name__}, expected object.")
        return record


class QueryRequest(BaseModel):
    question: str | None = None
    query: str | None = None
    ticker: str
    cutoff_date: str
    window_start: str | None = None
    window_end: str | None = None
    topk: int | None = None
    return_retrievals: bool = True


def get_amp_dtype(model: nn.Module) -> torch.dtype:
    model_dtype = next(model.parameters()).dtype
    if model_dtype == torch.float16:
        return torch.float16
    return torch.bfloat16


class ArticleRagService:
    def __init__(
        self,
        *,
        checkpoint_dir: Path,
        index_path: Path,
        corpus_path: Path,
        offsets_path: Path,
        answer_model: str,
        answer_api_url: str = "",
        answer_api_base: str = "",
        answer_api_key_env: str = "OPENAI_API_KEY",
        answer_timeout_seconds: int = 120,
        answer_temperature: float = 0.0,
        answer_max_tokens: int = 512,
        topk: int = 1,
        use_faiss: bool = True,
        faiss_gpu: bool = False,
        faiss_initial_k: int = 256,
        faiss_max_k: int = 0,
        exact_search_max_candidates: int = 8192,
        use_amp: bool = True,
        system_prompt: str = "",
        debug_logging: bool = False,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.index_path = index_path
        self.corpus_path = corpus_path
        self.offsets_path = offsets_path
        self.answer_model = answer_model
        self.answer_timeout_seconds = answer_timeout_seconds
        self.answer_temperature = answer_temperature
        self.answer_max_tokens = answer_max_tokens
        self.topk = topk
        self.system_prompt = system_prompt
        self.debug_logging = debug_logging
        self.use_faiss = use_faiss
        self.faiss_gpu = faiss_gpu
        self.faiss_initial_k = faiss_initial_k
        self.faiss_max_k = faiss_max_k
        self.exact_search_max_candidates = exact_search_max_candidates
        self.index_manifest = load_index_manifest(index_path)

        self.export_metadata = load_export_metadata(checkpoint_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.question_tokenizer = load_tokenizer(
            checkpoint_dir / "question_encoder" / "tokenizer",
            padding_side=self.export_metadata.get("question_padding_side", "left"),
            truncation_side=self.export_metadata.get("question_truncation_side", "right"),
        )
        self.question_encoder = ExportedQuestionEncoder(
            checkpoint_dir=checkpoint_dir,
            metadata=self.export_metadata,
        ).to(self.device)
        self.question_encoder.eval()
        self.amp_dtype = get_amp_dtype(self.question_encoder)
        self.amp_enabled = use_amp and self.device.type == "cuda"
        self.corpus = JsonlCorpus(corpus_path, offsets_path)
        self._faiss_search_lock = threading.Lock()

        self.embeddings = np.load(self._resolve_manifest_path("embeddings_path"), mmap_mode="r")
        self.published_ordinals = np.load(self._resolve_manifest_path("published_ordinals_path"), mmap_mode="r")
        self.ticker_to_row_ids = self._load_ticker_to_row_ids()
        if self.embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {self.embeddings.shape}")
        if len(self.published_ordinals) != self.embeddings.shape[0]:
            raise ValueError(
                "published_ordinals length does not match embeddings row count: "
                f"{len(self.published_ordinals)} vs {self.embeddings.shape[0]}"
            )
        self.faiss_index = self._load_faiss_index() if self.use_faiss else None

        self.completion_url = self._build_completion_url(answer_api_url, answer_api_base)
        self.answer_api_key_env = answer_api_key_env

    def _debug_log(self, message: str, *args: Any) -> None:
        if self.debug_logging:
            logger.warning(message, *args)

    def _load_faiss_index(self):
        try:
            import faiss
        except ImportError as exc:
            raise RuntimeError(
                "ask_server_use_faiss=true but Python could not import faiss in this container."
            ) from exc

        index = faiss.read_index(str(self.index_path))
        if int(index.ntotal) != int(self.embeddings.shape[0]):
            raise ValueError(
                f"FAISS index row count does not match embeddings: {index.ntotal} vs {self.embeddings.shape[0]}"
            )
        if self.faiss_gpu:
            if not hasattr(faiss, "StandardGpuResources") or not hasattr(faiss, "index_cpu_to_gpu"):
                raise RuntimeError("ask_server_faiss_gpu=true but this faiss build does not expose GPU APIs.")
            resources = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(resources, 0, index)
            self._faiss_gpu_resources = resources
        logger.warning(
            "article_rag_runtime retrieval_backend=faiss gpu=%s ntotal=%d dim=%d",
            self.faiss_gpu,
            int(index.ntotal),
            int(self.embeddings.shape[1]),
        )
        return index

    def _resolve_manifest_path(self, key: str) -> Path:
        raw = self.index_manifest.get(key)
        if not raw:
            raise ValueError(f"manifest.json is missing required key {key!r}")
        path = Path(str(raw))
        if not path.is_absolute():
            path = (self.index_path.parent / path).resolve()
        if not path.exists():
            raise ValueError(f"Resolved manifest path does not exist for {key!r}: {path}")
        return path

    def _load_ticker_to_row_ids(self) -> dict[str, np.ndarray]:
        path = self._resolve_manifest_path("ticker_to_row_ids_path")
        try:
            raw = json.loads(path.read_text())
        except Exception as exc:
            raise ValueError(f"Could not load ticker row-id map: {path}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Ticker row-id map must be a JSON object: {path}")

        mapping: dict[str, np.ndarray] = {}
        row_count = int(self.embeddings.shape[0])
        for ticker_raw, row_ids_raw in raw.items():
            ticker = str(ticker_raw).strip().upper()
            if not ticker:
                continue
            if not isinstance(row_ids_raw, list):
                raise ValueError(f"Ticker row-id map value for {ticker!r} must be a list.")
            row_ids = np.asarray([int(row_id) for row_id in row_ids_raw], dtype=np.int64)
            if row_ids.size and (int(row_ids.min()) < 0 or int(row_ids.max()) >= row_count):
                raise ValueError(
                    f"Ticker row-id map for {ticker!r} contains out-of-bounds ids for {row_count} rows."
                )
            mapping[ticker] = np.unique(row_ids)
        logger.warning("article_rag_runtime loaded ticker row-id map tickers=%d", len(mapping))
        return mapping

    @staticmethod
    def _build_completion_url(answer_api_url: str, answer_api_base: str) -> str:
        if answer_api_url:
            return answer_api_url
        if not answer_api_base:
            raise ValueError("Provide either answer_api_url or answer_api_base.")
        return answer_api_base.rstrip("/") + "/chat/completions"

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        tokenized = self.question_tokenizer(
            list(queries),
            truncation=True,
            max_length=int(self.export_metadata["question_max_length"]),
        )
        input_ids = [torch.tensor(item, dtype=torch.long) for item in tokenized["input_ids"]]
        attention_mask = [torch.tensor(item, dtype=torch.long) for item in tokenized["attention_mask"]]
        batch_input_ids = pad_1d_tensors(
            input_ids,
            pad_value=self.question_tokenizer.pad_token_id,
            pad_to_multiple_of=int(self.export_metadata.get("pad_to_multiple_of", 8)),
            padding_side=self.question_tokenizer.padding_side,
        ).to(self.device)
        batch_attention_mask = pad_1d_tensors(
            attention_mask,
            pad_value=0,
            pad_to_multiple_of=int(self.export_metadata.get("pad_to_multiple_of", 8)),
            padding_side=self.question_tokenizer.padding_side,
        ).to(self.device)

        with torch.no_grad():
            amp_context = torch.autocast(device_type="cuda", dtype=self.amp_dtype) if self.amp_enabled else nullcontext()
            with amp_context:
                embeddings = self.question_encoder(batch_input_ids, batch_attention_mask)
        return embeddings.detach().cpu().to(torch.float32).numpy()

    def _search_exact(
        self,
        query_embedding: np.ndarray,
        valid_row_ids: np.ndarray,
        topk: int,
    ) -> Tuple[List[Tuple[int, float]], dict[str, float]]:
        search_start = time.perf_counter()
        candidate_embeddings = np.asarray(self.embeddings[valid_row_ids], dtype=np.float32)
        scores = candidate_embeddings @ query_embedding
        topk = max(1, min(int(topk), int(valid_row_ids.size)))
        if topk == int(valid_row_ids.size):
            top_positions = np.argsort(-scores)
        else:
            partial = np.argpartition(-scores, topk - 1)[:topk]
            top_positions = partial[np.argsort(-scores[partial])]
        matches = [(int(valid_row_ids[position]), float(scores[position])) for position in top_positions.tolist()]
        return matches, {"search_ms": (time.perf_counter() - search_start) * 1000.0, "faiss_search_k": 0.0}

    def _search_faiss(
        self,
        query_embedding: np.ndarray,
        cutoff_ordinal: int,
        topk: int,
    ) -> Tuple[List[Tuple[int, float]], dict[str, float]]:
        if self.faiss_index is None:
            raise RuntimeError("FAISS retrieval requested but faiss_index was not initialized.")

        search_start = time.perf_counter()
        query = np.ascontiguousarray(query_embedding.reshape(1, -1).astype(np.float32))
        ntotal = int(self.faiss_index.ntotal)
        max_k = ntotal if self.faiss_max_k <= 0 else min(ntotal, int(self.faiss_max_k))
        search_k = min(max_k, max(int(topk), int(self.faiss_initial_k)))
        matches: List[Tuple[int, float]] = []
        seen: set[int] = set()
        iterations = 0

        while True:
            iterations += 1
            # FAISS GPU indexes backed by a single StandardGpuResources instance
            # are not safe for concurrent searches from FastAPI's thread pool.
            with self._faiss_search_lock:
                scores, row_ids = self.faiss_index.search(query, search_k)
            matches.clear()
            seen.clear()
            for row_id_raw, score_raw in zip(row_ids[0].tolist(), scores[0].tolist(), strict=True):
                row_id = int(row_id_raw)
                if row_id < 0 or row_id in seen:
                    continue
                seen.add(row_id)
                if int(self.published_ordinals[row_id]) <= cutoff_ordinal:
                    matches.append((row_id, float(score_raw)))
                    if len(matches) >= topk:
                        break
            if len(matches) >= topk or search_k >= max_k:
                break
            search_k = min(max_k, max(search_k * 2, search_k + int(topk)))

        return matches, {
            "search_ms": (time.perf_counter() - search_start) * 1000.0,
            "faiss_search_k": float(search_k),
            "faiss_iterations": float(iterations),
        }

    def _valid_ticker_row_ids(self, ticker: str, cutoff_ordinal: int) -> np.ndarray:
        row_ids = self.ticker_to_row_ids.get(ticker.strip().upper())
        if row_ids is None or row_ids.size == 0:
            return np.asarray([], dtype=np.int64)
        return row_ids[np.asarray(self.published_ordinals[row_ids] <= cutoff_ordinal)]

    def _row_id_has_ticker(self, row_id: int, ticker: str) -> bool:
        row_ids = self.ticker_to_row_ids.get(ticker.strip().upper())
        if row_ids is None or row_ids.size == 0:
            return False
        position = int(np.searchsorted(row_ids, int(row_id)))
        return position < int(row_ids.size) and int(row_ids[position]) == int(row_id)

    def _make_retrieval(self, *, row_id: int, score: float, slot: str) -> Dict[str, Any]:
        document = self.corpus.get(row_id)
        self._debug_log(
            "article_rag_debug retrieved slot=%s row_id=%d score=%.6f date=%s article_id=%s tickers=%s title=%r",
            slot,
            row_id,
            score,
            document.get("date", ""),
            document.get("article_id", ""),
            document.get("ticker_symbols", []),
            str(document.get("title", ""))[:180],
        )
        return {
            "row_id": row_id,
            "score": score,
            "retrieval_slot": slot,
            "document": document,
        }

    def retrieve_articles(self, question: str, ticker: str, cutoff_date: str, topk: int) -> Tuple[List[Dict[str, Any]], dict[str, float]]:
        retrieve_start = time.perf_counter()
        ticker = ticker.strip().upper()
        cutoff_ordinal = parse_date_to_ordinal(cutoff_date)
        valid_row_ids = np.flatnonzero(self.published_ordinals <= cutoff_ordinal)
        self._debug_log(
            "article_rag_debug retrieve cutoff_date=%s valid_candidates=%d topk=%s question=%r",
            cutoff_date,
            int(valid_row_ids.size),
            topk,
            question[:240],
        )
        if valid_row_ids.size == 0:
            return [], {
                "retrieve_total_ms": (time.perf_counter() - retrieve_start) * 1000.0,
                "encode_ms": 0.0,
                "search_ms": 0.0,
                "valid_candidates": 0.0,
                "retrieval_method": "none",
            }

        encode_start = time.perf_counter()
        query_embedding = self.encode_queries([question])[0]
        topk = max(1, int(topk))
        encode_ms = (time.perf_counter() - encode_start) * 1000.0

        ticker_valid_row_ids = self._valid_ticker_row_ids(ticker, cutoff_ordinal)
        ticker_matches: List[Tuple[int, float]] = []
        ticker_search_timing = {"search_ms": 0.0}
        if ticker_valid_row_ids.size > 0:
            ticker_matches, ticker_search_timing = self._search_exact(
                query_embedding,
                ticker_valid_row_ids,
                min(topk, int(ticker_valid_row_ids.size)),
            )

        if self.use_faiss and int(valid_row_ids.size) > int(self.exact_search_max_candidates):
            method = "faiss"
            global_matches, search_timing = self._search_faiss(
                query_embedding,
                cutoff_ordinal,
                min(topk, int(valid_row_ids.size)),
            )
        else:
            method = "exact"
            global_matches, search_timing = self._search_exact(
                query_embedding,
                valid_row_ids,
                min(topk, int(valid_row_ids.size)),
            )

        results: List[Dict[str, Any]] = []
        seen_row_ids: set[int] = set()
        for row_id, score in ticker_matches:
            if row_id in seen_row_ids:
                continue
            results.append(self._make_retrieval(row_id=row_id, score=score, slot="ticker_best"))
            seen_row_ids.add(row_id)

        for row_id, score in global_matches:
            if row_id in seen_row_ids:
                continue
            # The second slot is only useful when the globally closest article
            # is not already an article for the focal ticker.
            if ticker_matches and self._row_id_has_ticker(row_id, ticker):
                continue
            results.append(self._make_retrieval(row_id=row_id, score=score, slot="global_best"))
            seen_row_ids.add(row_id)
        timing = {
            "retrieve_total_ms": (time.perf_counter() - retrieve_start) * 1000.0,
            "encode_ms": encode_ms,
            "search_ms": float(ticker_search_timing.get("search_ms", 0.0)) + float(search_timing["search_ms"]),
            "ticker_search_ms": float(ticker_search_timing.get("search_ms", 0.0)),
            "global_search_ms": float(search_timing["search_ms"]),
            "valid_candidates": float(valid_row_ids.size),
            "ticker_valid_candidates": float(ticker_valid_row_ids.size),
            "retrieved_count": float(len(results)),
            "retrieval_method": f"ticker_exact+{method}",
            "faiss_search_k": float(search_timing.get("faiss_search_k", 0.0)),
            "faiss_iterations": float(search_timing.get("faiss_iterations", 0.0)),
        }
        return results, timing

    @staticmethod
    def build_context(retrievals: Sequence[Dict[str, Any]]) -> str:
        parts: List[str] = []
        for index, item in enumerate(retrievals, start=1):
            document = item["document"]
            parts.append(
                "\n".join(
                    [
                        f"[Article {index}]",
                        f"retrieval_slot: {item.get('retrieval_slot', '')}",
                        f"article_id: {document.get('article_id', '')}",
                        f"title: {document.get('title', '')}",
                        f"date: {document.get('date', '')}",
                        f"url: {document.get('url', '')}",
                        f"ticker_symbols: {', '.join(str(ticker) for ticker in document.get('ticker_symbols', []))}",
                        f"retrieval_score: {item['score']:.6f}",
                        "",
                        str(document.get("contents", "")),
                    ]
                )
            )
        return "\n\n".join(parts)

    def call_answer_model(
        self,
        question: str,
        retrievals: Sequence[Dict[str, Any]],
        *,
        ticker: str,
        cutoff_date: str,
        window_start: str | None,
        window_end: str | None,
    ) -> str:
        system_prompt = self.system_prompt or (
            "You answer the user's question using only the provided retrieved articles. "
            "If the articles do not contain enough evidence, answer exactly INSUFFICIENT_EVIDENCE."
        )
        metadata_lines = [
            f"Ticker: {ticker}",
            f"Retrieval cutoff date: {cutoff_date}",
        ]
        if window_start:
            metadata_lines.append(f"Prediction window start: {window_start}")
        if window_end:
            metadata_lines.append(f"Prediction window end: {window_end}")
        user_prompt = "\n\n".join(
            [
                "\n".join(metadata_lines),
                f"Question:\n{question}",
                "Retrieved articles:",
                self.build_context(retrievals),
                (
                    "Answer the question using only the retrieved articles. "
                    "The retrieval service already excluded articles after the cutoff date. "
                    "Be concise, factual, and grounded in the retrieved evidence."
                ),
            ]
        )
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv(self.answer_api_key_env, "") if self.answer_api_key_env else ""
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: Dict[str, Any] = {
            "model": self.answer_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.answer_temperature,
        }
        if self.answer_max_tokens > 0:
            payload["max_tokens"] = self.answer_max_tokens

        response = requests.post(
            self.completion_url,
            headers=headers,
            json=payload,
            timeout=self.answer_timeout_seconds,
        )
        response.raise_for_status()
        response_json = response.json()
        try:
            content = response_json["choices"][0]["message"]["content"]
        except Exception as exc:
            raise ValueError(f"Unexpected answer model response shape: {response_json}") from exc

        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
            return "".join(text_parts).strip()
        return str(content).strip()

    def ask(
        self,
        question: str,
        *,
        ticker: str,
        cutoff_date: str,
        window_start: str | None = None,
        window_end: str | None = None,
        topk: int | None = None,
        return_retrievals: bool = True,
    ) -> Dict[str, Any]:
        question = question.strip()
        if not question:
            return {"error": "question must be a non-empty string."}
        ask_start = time.perf_counter()
        topk = topk or self.topk
        retrievals, timing = self.retrieve_articles(question, ticker, cutoff_date, topk)
        if retrievals:
            answer_start = time.perf_counter()
            answer = self.call_answer_model(
                question,
                retrievals,
                ticker=ticker,
                cutoff_date=cutoff_date,
                window_start=window_start,
                window_end=window_end,
            )
            timing["answer_ms"] = (time.perf_counter() - answer_start) * 1000.0
        else:
            answer = "INSUFFICIENT_EVIDENCE"
            timing["answer_ms"] = 0.0
        timing["total_ms"] = (time.perf_counter() - ask_start) * 1000.0
        self._debug_log(
            "article_rag_debug ask ticker=%s cutoff_date=%s method=%s valid_candidates=%d retrieved_count=%d encode_ms=%.3f search_ms=%.3f answer_ms=%.3f total_ms=%.3f answer_preview=%r",
            ticker,
            cutoff_date,
            timing.get("retrieval_method", ""),
            int(timing.get("valid_candidates", 0.0)),
            len(retrievals),
            float(timing.get("encode_ms", 0.0)),
            float(timing.get("search_ms", 0.0)),
            float(timing.get("answer_ms", 0.0)),
            float(timing.get("total_ms", 0.0)),
            answer[:240],
        )
        payload: Dict[str, Any] = {
            "question": question,
            "ticker": ticker,
            "cutoff_date": cutoff_date,
            "window_start": window_start,
            "window_end": window_end,
            "answer": answer,
            "timing_ms": timing,
            "citations": [
                {
                    "article_id": item["document"].get("article_id", ""),
                    "title": item["document"].get("title", ""),
                    "url": item["document"].get("url", ""),
                    "date": item["document"].get("date", ""),
                    "score": item["score"],
                }
                for item in retrievals
            ],
        }
        if return_retrievals:
            payload["retrievals"] = retrievals
        return payload


def build_fastapi_app(service: ArticleRagService) -> FastAPI:
    app = FastAPI()

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok"}

    @app.post("/ask")
    def ask_endpoint(request: QueryRequest) -> dict[str, Any]:
        question = (request.question or request.query or "").strip()
        return service.ask(
            question,
            ticker=request.ticker,
            cutoff_date=request.cutoff_date,
            window_start=request.window_start,
            window_end=request.window_end,
            topk=request.topk,
            return_retrievals=request.return_retrievals,
        )

    return app


class nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a local article-grounded ask() API backed by the exported embedder.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--index-path", type=Path, required=True)
    parser.add_argument("--corpus-path", type=Path, required=True)
    parser.add_argument("--offsets-path", type=Path, required=True)
    parser.add_argument("--answer-model", type=str, required=True)
    parser.add_argument("--answer-api-url", type=str, default="")
    parser.add_argument("--answer-api-base", type=str, default="")
    parser.add_argument("--answer-api-key-env", type=str, default="OPENAI_API_KEY")
    parser.add_argument("--answer-timeout-seconds", type=int, default=120)
    parser.add_argument("--answer-temperature", type=float, default=0.0)
    parser.add_argument("--answer-max-tokens", type=int, default=512)
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--use-faiss", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--faiss-gpu", action="store_true")
    parser.add_argument("--faiss-initial-k", type=int, default=256)
    parser.add_argument("--faiss-max-k", type=int, default=0)
    parser.add_argument("--exact-search-max-candidates", type=int, default=8192)
    parser.add_argument("--use-amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--system-prompt", type=str, default="")
    parser.add_argument("--debug-logging", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    service = ArticleRagService(
        checkpoint_dir=args.checkpoint_dir,
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        offsets_path=args.offsets_path,
        answer_model=args.answer_model,
        answer_api_url=args.answer_api_url,
        answer_api_base=args.answer_api_base,
        answer_api_key_env=args.answer_api_key_env,
        answer_timeout_seconds=args.answer_timeout_seconds,
        answer_temperature=args.answer_temperature,
        answer_max_tokens=args.answer_max_tokens,
        topk=args.topk,
        use_faiss=args.use_faiss,
        faiss_gpu=args.faiss_gpu,
        faiss_initial_k=args.faiss_initial_k,
        faiss_max_k=args.faiss_max_k,
        exact_search_max_candidates=args.exact_search_max_candidates,
        use_amp=args.use_amp,
        system_prompt=args.system_prompt,
        debug_logging=args.debug_logging,
    )
    app = build_fastapi_app(service)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
