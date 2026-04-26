#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge sharded article-index artifacts into one final index.")
    parser.add_argument("--shards-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-num-shards", type=int, default=0)
    return parser.parse_args()


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing manifest: {path}")
    return json.loads(path.read_text())


def main() -> None:
    args = parse_args()
    import faiss
    overall_start = time.perf_counter()

    shard_dirs = sorted(
        path for path in args.shards_root.iterdir() if path.is_dir() and (path / "manifest.json").exists()
    )
    if not shard_dirs:
        raise ValueError(f"No shard directories with manifest.json found under {args.shards_root}")
    if args.expected_num_shards > 0 and len(shard_dirs) != args.expected_num_shards:
        raise ValueError(
            f"Expected {args.expected_num_shards} shard directories under {args.shards_root}, found {len(shard_dirs)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = args.output_dir / "corpus.jsonl"
    offsets_path = args.output_dir / "corpus_offsets.npy"
    published_ordinals_path = args.output_dir / "published_ordinals.npy"
    embeddings_path = args.output_dir / "embeddings.npy"
    index_path = args.output_dir / "index.faiss"
    ticker_to_row_ids_path = args.output_dir / "ticker_to_row_ids.json"
    manifest_path = args.output_dir / "manifest.json"

    offsets: list[int] = []
    published_ordinals: list[int] = []
    ticker_to_rows: dict[str, list[int]] = {}
    embedding_chunks: list[np.ndarray] = []
    global_row_id = 0

    base_manifest: dict[str, Any] | None = None
    merge_records_start = time.perf_counter()
    with corpus_path.open("w") as corpus_handle:
        for shard_dir in shard_dirs:
            shard_manifest = load_manifest(shard_dir / "manifest.json")
            if base_manifest is None:
                base_manifest = shard_manifest

            shard_embeddings = np.load(shard_dir / "embeddings.npy")
            shard_published_ordinals = np.load(shard_dir / "published_ordinals.npy")
            if shard_embeddings.shape[0] != shard_published_ordinals.shape[0]:
                raise ValueError(f"Shard {shard_dir} has mismatched embeddings and published ordinals lengths")

            with (shard_dir / "corpus.jsonl").open() as shard_corpus_handle:
                shard_records = [json.loads(line) for line in shard_corpus_handle]

            if len(shard_records) != shard_embeddings.shape[0]:
                raise ValueError(f"Shard {shard_dir} has mismatched corpus and embeddings lengths")

            embedding_chunks.append(shard_embeddings.astype(np.float32, copy=False))

            for local_index, record in enumerate(shard_records):
                record["row_id"] = global_row_id
                offsets.append(corpus_handle.tell())
                corpus_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                published_ordinals.append(int(shard_published_ordinals[local_index]))
                for ticker in record.get("ticker_symbols", []):
                    ticker_to_rows.setdefault(str(ticker).upper(), []).append(global_row_id)
                global_row_id += 1
            print(
                json.dumps(
                    {
                        "event": "article_index_merge_progress",
                        "shard_dir": str(shard_dir),
                        "processed_records": global_row_id,
                        "elapsed_s": round(time.perf_counter() - overall_start, 2),
                    }
                ),
                flush=True,
            )

    if base_manifest is None:
        raise RuntimeError("No shard manifest loaded")
    merge_records_elapsed_s = time.perf_counter() - merge_records_start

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
        "checkpoint_dir": base_manifest["checkpoint_dir"],
        "input_jsonl": base_manifest["input_jsonl"],
        "record_count": int(embeddings_np.shape[0]),
        "embedding_dim": int(embeddings_np.shape[1]),
        "index_path": str(index_path),
        "embeddings_path": str(embeddings_path),
        "corpus_path": str(corpus_path),
        "offsets_path": str(offsets_path),
        "published_ordinals_path": str(published_ordinals_path),
        "ticker_to_row_ids_path": str(ticker_to_row_ids_path),
        "article_text_field": base_manifest["article_text_field"],
        "title_field": base_manifest["title_field"],
        "id_field": base_manifest["id_field"],
        "url_field": base_manifest["url_field"],
        "date_field": base_manifest["date_field"],
        "ticker_symbols_field": base_manifest["ticker_symbols_field"],
        "metadata_fields": base_manifest["metadata_fields"],
        "merged_from_shards_root": str(args.shards_root),
        "merged_num_shards": len(shard_dirs),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "event": "article_index_merge_complete",
                "record_count": int(embeddings_np.shape[0]),
                "embedding_dim": int(embeddings_np.shape[1]),
                "merge_records_elapsed_s": round(merge_records_elapsed_s, 2),
                "index_write_elapsed_s": round(index_write_elapsed_s, 2),
                "total_elapsed_s": round(total_elapsed_s, 2),
                "records_per_s": round(float(embeddings_np.shape[0]) / max(total_elapsed_s, 1e-9), 2),
                "merged_num_shards": len(shard_dirs),
            }
        ),
        flush=True,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
