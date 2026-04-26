# Article RAG Tool

This recipe adds an `ask` tool for VeRL multi-turn rollouts.

The stack is:

1. Build a FAISS index offline from the exported `article_encoder`.
2. Let VeRL rollout startup launch:
   - a local `vllm` answer server
   - a local embedder-backed `ask` FastAPI service inside a rollout-managed sidecar actor
3. The `ask` service:
   - embeds the question with `question_encoder`
   - filters to indexed articles with `published_date <= cutoff_date`
   - scores only that valid subset
   - calls an OpenAI-compatible chat completion endpoint to answer from the retrieved article context
4. Register `ask_tool.py` through `ask_tool_config.yaml`.

## Files

- `build_article_index.py`: offline corpus + FAISS builder
- `ask_server.py`: local retrieval + RAG answer server
- `ask_tool.py`: VeRL tool wrapper that calls `/ask`
- `ask_tool_config.yaml`: tool registration YAML

## Build the article index

```bash
python recipe/article_rag/build_article_index.py \
  --input-jsonl /path/to/article_level_dataset.jsonl \
  --checkpoint-dir /home/siddjain/lustre/nemo-run/output/s_embedding/retrieval_embedder_qwen3emb8b_ctx40k_bs128_mb4_lr1e5_v2 \
  --output-dir /path/to/article_rag_index
```

This writes:

- `index.faiss`
- `corpus.jsonl`
- `corpus_offsets.npy`
- `manifest.json`

## Runtime model

You do not need to start the embedder service or the answer-model server separately.
When VeRL launches the rollout replica, it starts both sidecars automatically if the
tool config points at `recipe.article_rag.ask_tool.AskTool`.

The rollout startup path will:

1. Start a local `vllm.entrypoints.openai.api_server` process for the answer LLM.
2. Start a rollout-managed sidecar actor that loads the exported `question_encoder`
   and serves the local `ask` endpoint.
3. Export the resolved local `ask` URL into the rollout process environment.
4. Instantiate `AskTool` as a thin HTTP client.

## Register the tool in VeRL

Point your rollout config at:

`recipe/article_rag/ask_tool_config.yaml`

The tool schema is:

```json
{
  "question": "your question here",
  "ticker": "AAPL",
  "cutoff_date": "2024-04-07",
  "window_start": "2024-04-08",
  "window_end": "2024-04-15"
}
```

Retrieval is still over the full indexed article universe subject to the cutoff date, but the returned evidence is split into two slots:

- `ticker_best`: the closest article whose `ticker_symbols` contains the focal ticker, when available.
- `global_best`: the closest overall article, included only when it is not already from the focal ticker.

The tool returns JSON text containing:

- `answer`
- `citations`
- optionally `retrievals`

## Notes

- Retrieval uses the exported `question_encoder` and the FAISS index built from `article_encoder`.
- The offline index build also writes `embeddings.npy`, `published_ordinals.npy`, and `ticker_to_row_ids.json`; runtime retrieval uses the ticker map for the focal-ticker slot and FAISS/date filtering for the global slot.
- `contents` in the corpus sidecar contains the full article text, so the answer model receives the full retrieved article context.
- The rollout startup path manages both the answer-model server and the embedder-backed `ask` service; the tool itself is just a client.
- If the sidecars should not share the rollout GPUs, set `service_cuda_visible_devices` in the tool config.
