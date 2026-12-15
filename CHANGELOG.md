# Changelog

## 1.1.0 (unreleased)

First public release of the engine, for the StartLux-Decision v1.1 models (Instant and AutoThink) and the earlier v1
models.

- `--backend llamacpp-pool` now has two clocks: `LLAMACPP_REQUEST_TIMEOUT_S` (default 10 s) is the per-call compute
  budget that judges a child and starts when the child actually computes, while `LLAMACPP_SERVE_TIMEOUT_S` (default
  60 s) only answers 504 and never marks a child. `LLAMACPP_MAX_COMPUTE` (default 2) caps how many children compute at
  once. A cancelled call (the 504 or a client that closed its connection) closes the upstream request so llama-server
  stops its task; the pool releases its lane lock and GPU permit at once and does not judge the child (no suspect,
  no lane move, no cooldown residue). Pool children are built with `attempts` fixed at 1. `cache_prompt:false` is now
  documented as a bidirectional-correctness requirement, not parity with vLLM.
- `serve` now cancels a request handler when the client disconnects, so abandoned requests stop their inference and
  free the GPU permit instead of running on. Such a request is logged with status 499 in the access log and, with
  `--request-log`, as status 499 with `"response": null` and `"cancelled": true`.
- llama.cpp image requests now send the client's raw bytes: the business process no longer decodes, resizes or
  re-encodes images (3 maps of 832×704: about 113 ms saved per request, upload down from 0.84 MB to 0.24 MB). The
  server interpolates the pixels, so the llama.cpp path is no longer pixel-identical to vLLM/transformers (option
  probabilities differed by at most 0.003). `Media.images` now decodes on first access; the fine-tuning path is
  unchanged.
- Decision server with the `/v1/systemone` request format (also served as `/v1/decisions`), typed questions
  (`choice`, `noul`, `score`) and a probability for every option.
- AutoThink path: confidence gate, thought generation with a loop check, second read-out and mixture, with request
  controls `think_mode`, `gate`, `think_budget` and `mix`.
- `allow_none`: an opt-in "None of the above" option for choice questions, with `none_probability` in the answer.
- Default gate 0.6, so that more requests are answered in one pass. The published numbers used 0.9 (`--gate 0.9`).
- Engines: vLLM 0.19.1 and 0.31 (with a plugin for prompt-bidirectional Instant models), transformers, llama.cpp
  (GGUF, with patches for Instant models) and MLX (mlx-vlm).
- `--backend llamacpp-pool`: one business process that reads a `.env` (or `--config`) and spawns and supervises a pool
  of `llama-server` children on one GPU, growing the pool one process at a time until VRAM runs out (per-PID
  measurement, 1.2 x headroom over a reserve), behind a `/health` + `/props` readiness gate that refuses a build
  without patch 0003, with backoff restarts, suspect-child probes, and one lane per question that moves a failed call
  to another live child. `GET /pool/status` reports the pool; a request over `LLAMACPP_SERVE_TIMEOUT_S` gets 504 with
  `Retry-After`. `serve` takes its defaults from the configuration file, so `python -m startlux_decide serve` with no
  arguments is a deployment (`docs/llamacpp_pool.md`, `.env.example`).
- The `vllm` extra installs vLLM 0.31.0, which fixes the security advisories against 0.19.1. The engine still runs
  on 0.19.1, the version of the published numbers.
- Images in the evidence and prompts up to 262,144 tokens.
- Production serving: API keys, TLS, early 429 responses, an access log and an optional request log.
- Tools: `launch-vllm`, `bench`, `eval` and `quantize` (FP8, GGUF and MLX builds).
- Choice options given as a list, or under `options`, are knocked out like `{option: description}`. Before, a list of
  more than 26 options, or of 26 when the extra "None of the above" option was added (`none_check` is on by default),
  was refused with a 422.
- `finetune/finetune_lora.py`: a target key that is not an option id now raises with the file, line, question and key
  instead of being read as zero, so a typo cannot train on the wrong label. The training log also counts the two skip
  causes separately (over 26 options, too long).
- `finetune/check_data.py`: a single-file data checker for the people who prepare fine-tuning data (standard library
  + Pillow; no repository, no model folder, no training dependency). It reports blocking and observation findings with
  stable rule ids and file:line, renders the prompt the model will read, writes the normalized record set, checks
  train/dev overlap, converts the dev split to eval data, and emits a handoff report; `--tokenizer <model folder>` adds
  exact prompt lengths during acceptance. The contract it enforces is `docs/zh/finetune_data.md` (Chinese, for the data
  provider).
- `finetune/check_data.py` also reports advisory image-quality observations (`W05`): actual transparency, non-RGB pixel
  modes, EXIF orientation, JPEG quality estimated from the quantization tables below 90, data-URI MIME that disagrees
  with the decoded format, and originals below `--min-pixels`. They never change the exit code. `data/decision_sample/`
  ships fixtures with expected rule ids for the image rules (`out/image_cases.jsonl` and
  `out/image_quality_cases.jsonl`, each with an `_expected.json`).
