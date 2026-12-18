# Change Log

## December, 18th 2026 (v0.12.1)

* Compatible versions:
  * `rebel-compiler`: v0.12.1
  * `optimum-rbln`: v0.12.1
  * `vllm-rbln`: v0.12.1
  * `docs.rbln.ai`: v0.12.1
* **Added new examples**
  * **ATOM™**
    * `text2text-generation`: **GLM-4-9B-0414**, **GLM-Z1-9B-0414**, **Granite-3.3-8B-Instruct**, **OLMo-2-1124-7B-Instruct**, **Phi-3.5-mini-instruct**, **Phi-4**, **Phi-4-mini-instruct**, **SmolLM3-3B**, **StarCoder2 (3B, 7B, 15B)**.
    * `image-text-to-text`: **Llama Guard 4 12B**, **SmolVLM (256M, 500M, 2.2B)**, **Florence-2 (base, large)**, **AesCode-8B**.
    * `sentence-similarity`: **Qwen3-VL Embedding (2B, 8B)**, **Qwen3-VL Reranker (2B, 8B)**, **all-mpnet-base-v2**, **e5-base-v2**, **multilingual-e5-base**, **nli-roberta-base-v2**, **msmarco-distilbert-base-v4**.
    * `feature-extraction`: **DistilBERT (base-uncased)**.
    * `text-to-video`: **CogVideoX (2b, 5b)**.
    * `image-to-video`: **CogVideoX-5b-I2V**.
  * **Rebel100™**
    * `text2text-generation`: **GLM-4-9B-0414**, **GLM-Z1-9B-0414**, **Granite-3.3-8B-Instruct**, **OLMo-2-1124-7B-Instruct**, **Phi-3.5-mini-instruct**, **Phi-4**, **Phi-4-mini-instruct**, **SmolLM3-3B**, **StarCoder2 (3B, 7B, 15B)**.
    * `image-text-to-text`: **Llama Guard 4 12B**, **SmolVLM (256M, 500M, 2.2B)**, **Florence-2 (base, large)**, **AesCode-8B**.
    * `sentence-similarity`: **Qwen3-VL Embedding (2B, 8B)**, **Qwen3-VL Reranker (2B, 8B)**, **all-mpnet-base-v2**, **BGE v1.5 (small, base, large)**, **BGE-M3 (dense, sparse, multi-vector)**, **BGE Reranker (base, large, v2-m3)**, **Qwen3 Embedding (0.6B, 4B)**, **Qwen3 Reranker (0.6B, 4B)**, **e5-base-v2**, **multilingual-e5-base**, **nli-roberta-base-v2**, **msmarco-distilbert-base-v4**, **sentence-t5-xxl**.
    * `feature-extraction`: **DistilBERT (base-uncased)**.
    * `question-answering`: **DistilBERT**.
    * `image-classification`: **ViT**.
    * `audio-classification`: **AST**.
* **Added new recipes** — vLLM serving, on [docs.rbln.ai](https://docs.rbln.ai/latest/software/model_serving/vllm_support/recipes/index.html)
  * **ATOM™**
    * `--model-impl transformers`
      * `text2text-generation`: **GLM-4-9B-0414**, **GLM-Z1-9B-0414**, **Granite-3.3-8B**, **OLMo-2-1124-7B**, **Phi-3.5-mini**, **Phi-4**, **Phi-4-mini**, **SmolLM3-3B**, **StarCoder2-3B**, **StarCoder2-7B**, **StarCoder2-15B**.
      * `image-text-to-text`: **AesCode-8B**, **Llama-Guard-4-12B**, **SmolVLM-256M**, **SmolVLM-500M**, **SmolVLM-2.2B**.
      * `sentence-similarity`: **Qwen3-VL-Embedding-2B**, **Qwen3-VL-Embedding-8B**, **Qwen3-VL-Reranker-2B**, **Qwen3-VL-Reranker-8B**, **e5-base-v2**, **multilingual-e5-base**, **nli-roberta-base-v2**, **SecureBERT**.
  * **Rebel100™**
    * `--model-impl transformers`
      * `text2text-generation`: **GLM-4-9B-0414**, **GLM-Z1-9B-0414**, **Granite-3.3-8B**, **OLMo-2-1124-7B**, **Phi-3.5-mini**, **Phi-4**, **Phi-4-mini**, **SmolLM3-3B**, **StarCoder2-3B**, **StarCoder2-7B**, **StarCoder2-15B**.
      * `image-text-to-text`: **AesCode-8B**, **Llama-Guard-4-12B**, **SmolVLM-256M**, **SmolVLM-500M**, **SmolVLM-2.2B**, **EXAONE-4.5-33B**.
      * `sentence-similarity`: **Qwen3-VL-Embedding-2B**, **Qwen3-VL-Embedding-8B**, **Qwen3-VL-Reranker-2B**, **Qwen3-VL-Reranker-8B**, **BGE-small-en-v1.5**, **BGE-base-en-v1.5**, **BGE-large-en-v1.5**, **BGE-M3**, **BGE-Reranker-base**, **BGE-Reranker-large**, **BGE-Reranker-v2-m3**, **Qwen3-Embedding-0.6B**, **Qwen3-Embedding-4B**, **Qwen3-Reranker-0.6B**, **Qwen3-Reranker-4B**, **e5-base-v2**, **multilingual-e5-base**, **nli-roberta-base-v2**, **SecureBERT**.
    * `--model-impl vllm`
      * `text2text-generation`: **Qwen3-30B-A3B-Thinking-2507**.
      * `image-text-to-text`: **Gemma-4-26B-A4B-it**, **Gemma-4-31B-it**, **Qwen3.5-0.8B**, **Qwen3.5-2B**, **Qwen3.5-4B**, **Qwen3.5-9B**, **Qwen3.5-27B**, **Qwen3.6-27B**, **Qwen3.8-27B**, **MiniMax-M3**, **GLM-5.3-Flash**.
* **Dependency updates**
  * `vllm-rbln`: vLLM wheels index `wheels.vllm.ai/0.30.0/cpu` → `repo.rebellions.ai/repository/pypi-public/simple`, for `vllm==0.31.0+empty`.
  * `qwen-vl-utils`: `0.0.11` → `0.0.14` — the lock, and the Qwen2-VL-7B example's `requirements.txt`.
* **Changes**
  * `Python`: supported range `3.10–3.14` → `3.11–3.14` — 3.10 is no longer supported.
  * Rebel100™: the `rbln_device=0` pin is gone from the examples — behaviour is identical with or without it, so the argument carried nothing.
* **Fixes**
  * `cosmos-predict2-2b` (`video-to-video`): V2W VAE encoder and decoder on devices 4 and 5 — clear of the transformer on device 0.
  * `cosmos-predict1` (7B, 14B): prompt upsampler wrapper defers to the `optimum-rbln` initializer; its two mirrored copies held identical by a test.
  * `bge-m3`, `convtasnet`, `motionbert`, `time-series-transformer`, `Depth-Anything-3`, `cosmos_transfer1`: `torch.load(..., weights_only=True)`, `tar.extractall(..., filter="data")` — no code execution or path traversal when loading assets.
  * `torchvision` segmentation (eager, `torch.compile`): `putpalette` gets a flat palette.

## October, 15th 2026 (v0.12.0)

* Compatible versions:
  * `rebel-compiler`: v0.12.0
  * `optimum-rbln`: v0.12.0
  * `vllm-rbln`: v0.12.0
  * `docs.rbln.ai`: v0.12.0
* **Rebel100™**
  * **Rebel100™ (`RBLN-CR13`): 79 LLM and VLM examples, under `Rebel100/`.** Each is its `ATOM/` counterpart on a single NPU — `rbln_num_devices=1`, and `attn_impl="flash_attn"` with `kvcache_partition_len=8_192`, because the Rebel100™ KV-cache window is half ATOM™'s.
  * `rbln-zoo` knows both products: examples carry the cards of their product tree — `rbln-zoo list -c RBLN-CR13`, `rbln-zoo cards`.
* **Upgrade**
  * **Every example moved under its product directory.** `huggingface/`, `pytorch/`, `pytorch_dynamo/`, `tensorflow/`, `cpp/` and `serving/` are now `ATOM/<framework>/...` — update saved paths and scripts.
  * The standalone `vllm/` examples were dropped in the same move. Serve with `vllm serve` instead, as the Deployment section shows.
* **Added new examples**
  * `text-to-image`: **Cosmos-Predict2 (2B, 14B)**.
  * `text-to-video`: **Cosmos-Predict2.5 (2B, 14B)**.
  * `image-to-video`: **Cosmos-Predict2.5 (2B, 14B)**.
  * `video-to-video`: **Cosmos-Predict2 (2B, 14B)**, **Cosmos-Predict2.5 (2B, 14B)** and **Cosmos-Transfer2.5 (2B)**.
  * `image-text-to-text`: **Cosmos-Reason2 (2B, 8B, 32B)**.
  * `automatic-speech-recognition`: **Qwen3-ASR**.
* **Dependency updates**
  * `torch`: `2.11.0+cpu` → `2.13.0+cpu` (with `torchvision` `0.26.0` → `0.28.0` and `torchcodec` `0.11.0` → `0.16.0`).
  * `transformers`: `5.8.1` → `5.15.1`.
  * `optimum-rbln`: `0.11.2` → `0.12.0`.
  * `vllm-rbln`: `0.11.2` → `0.12.0` (vLLM wheels index `0.24.0/cpu` → `0.30.0/cpu`).
  * Python support widened to `>=3.10,<3.15`. The TensorFlow examples stay below 3.13, where their wheels end.
  * `colpali` submodule: `v0.3.18`, for transformers 5.x weight loading.
* **Fixes**
  * `cosmos_transfer1`: the prompt upsampler builds its tokenizer with the upstream `convert_tekken_tokenizer`, which transformers 5 reshaped.
  * `cosmos_transfer1`: the RoPE sin and cos tables are computed with numpy and reused across steps.
  * `cosmos_transfer1`: `nltk` is pinned in the example's own `requirements.txt`, not only in the lock.
  * `cosmos-reason2` (2B): compile saves the model where inference reads it.
  * `gemma4`: `parse_response` is given the prompt it parses against.
  * `triposr`: `torchmcubes` pin that builds against torch 2.6 and newer.
* **Removed**
  * **EEVE-Korean-10.8B** (`eeve`).

## August, 28th 2026 (v0.11.2)

* Compatible versions:
  * `rebel-compiler`: v0.11.2
  * `optimum-rbln`: v0.11.2
  * `vllm-rbln`: v0.11.2
  * `docs.rbln.ai`: v0.11.2
* **Added new examples**
  * `image-text-to-text`: **Qwen3.8 (27B)**.
  * `fill-mask`: **ModernBERT** — first fill-mask example in the zoo.
* **Changes**
  * Diffusers: all compile scripts now pass an explicit `torch_dtype=torch.float16` to `from_pretrained` (plus `variant="fp16"` where the checkpoint publishes fp16 weight shards). Diffusers loads weights as fp32 unless `torch_dtype` is set, and `optimum-rbln` compiles in the loaded dtype — the explicit argument is required for the pipelines to compile and run in 16-bit.
  * Diffusers: SDXL ControlNet i2i prompt kept in sync with the input images.
  * **Qwen3.5 27B / Qwen3.6 27B** moved to TP16 (`num_devices=16`; LM and `visual` split across devices).
  * Serving: vLLM wheels index bumped to **0.24.0** (Triton `setup.sh`, RayServe `requirements.txt`).
* **Fixes**
  * `yolov5-face`: skip the Google Drive download when the weight file is already present.
  * `yolov5` (torch.compile): bypass an untraceable version check in the dynamo path.
  * `cosmos_transfer1`: pin `nltk==3.10.2` so the Cosmos Guardrail loads from the HF cache.

## July, 31st 2026 (v0.11.1)

* Compatible versions:
  * `rebel-compiler`: v0.11.1
  * `optimum-rbln`: v0.11.1
  * `vllm-rbln`: v0.11.1
  * `docs.rbln.ai`: v0.11.1
* **Added new examples**
  * `text2text-generation`: **Qwen3-30B-A3B-Thinking-2507** (Qwen3 MoE, 256K).
  * `image-text-to-text`: **Qwen3.5 (0.8B, 2B, 4B, 9B, 27B)** and **Qwen3.6 (27B)** — natively multimodal, hybrid GatedDeltaNet + full-attention decoder.
* **Features**
  * New `rbln-zoo` CLI to discover and list the zoo's examples.
* **Fixes**
  * `yolov5` detection: load from the pinned submodule instead of the moving upstream `master`.
* **Removed**
  * **Gemma 4** bucketing examples (`gemma-4-26b-a4b-bucketing`, `gemma-4-31b-bucketing`).

## June, 26th 2026 (v0.11.0)

* Compatible versions:
  * `rebel-compiler`: v0.11.0
  * `optimum-rbln`: v0.11.0
  * `vllm-rbln`: v0.11.0
  * `docs.rbln.ai`: v0.11.0
* **Added new examples**
  * `image-text-to-text`: **EXAONE 4.5 VL (33B)**, **Gemma 4 (26B-A4B MoE, 31B)**.
* **Upgrade**
  * Migrated all examples to **Hugging Face Transformers v5** (v5 `apply_chat_template` interface).
* **Dependency updates**
  * `transformers`: `4.57.6` → `5.8.1`
  * `torch`: `2.10.0+cpu` → `2.11.0+cpu`
  * `torchvision`: `0.25.0+cpu` → `0.26.0+cpu`
  * `torchaudio`: `2.10.0+cpu` → `2.11.0+cpu`
  * `torchcodec`: `0.10.0` → `0.11.0+cpu` (Transformers v5 video decoding)
* **Changes**
  * Renamed `tensor_parallel_size` → `num_devices` across examples (deprecated alias retained).
  * Cosmos: device map, Qwen3Guard guardrail, and Mistral upsampler updates.
  * Serving: vLLM RBLN (`vllm-rbln` v0.11.0) examples updated to the vLLM 0.22.0 wheels index.
* **Removed**
  * `pytorch/nlp/bge` (use the Hugging Face Transformers BGE-M3 examples instead), `tensorflow/nlp/bert`, `cpp/text_generation`.

## May, 29th 2026 (v0.10.4)

* Compatible versions:
  * `rebel-compiler`: v0.10.4
  * `optimum-rbln`: v0.10.4
  * `vllm-rbln`: v0.10.4
  * `docs.rbln.ai`: v0.10.4
* **Added new examples**
  * `pose_estimation` (new PyTorch task area): **YOLOv8-pose**, **YOLOv11-pose** (each ships with an `ultralytics` submodule).
* **Fixes**
  * `cosmos-guardrail` git source: dead `codeJRV/cosmos-guardrail` repo → `rebel-seinpark/cosmos-guardrail` fork pinned to `86d24a8f4303f9f55d553f61be07d0e579cc26ec`. Applied to **cosmos-predict1-7b / cosmos-predict1-14b** (text-to-video & video-to-video) and **cosmos_transfer1**.
  * VLM `compile`/`inference` arg name: `max_seq_lens` → `max_seq_len` (Visual config). Touches **Qwen2-VL-7B**, **Qwen2.5-VL-7B**, **Qwen3-VL-2B/4B/8B/30B-A3B/32B**, **Cosmos-Reason1**, **ColQwen2**, **ColQwen2.5**.
  * `yolov3` / `yolov5` / `yolov6` detection (and `pytorch_dynamo` variants): pin `setuptools<81` to keep `pkg_resources` available.
  * `motionbert` (action-recognition / pose-estimation): trim `requirements.txt` to entry-reachable deps.
* **Notes**
  * `cosmos_transfer1` compile/inference: support `RBLN_CKPT_DIR` env var to override the preset `checkpoint_dir`.
  * `.gitmodules`: new submodules for `pytorch/vision/pose_estimation/{yolov8,yolov11}/ultralytics`.

## April, 29th 2026 (v0.10.3)

* Compatible versions:
  * `rebel-compiler`: v0.10.3
  * `optimum-rbln`: v0.10.3
  * `vllm-rbln`: v0.10.3
  * `docs.rbln.ai`: v0.10.3
* **Added new examples**
  * `3D mesh reconstruction` (new task area): **TripoSR, Stable-Fast-3D**.
  * `image-text-to-text`: **Qwen3-VL-30B-A3B (MoE), Qwen3-VL-32B**.
* **Dependency updates**
  * `torch`: pin to `2.10.0+cpu`
  * `torchvision`: pin to `0.25.0+cpu`
  * `transformers`: bump to `4.57.6`
  * vLLM wheels index: `0.13.0/cpu` → `0.18.0/cpu` (Ray Serve / TorchServe llama3 examples)
* **Notes**
  * vLLM serving examples (rayserve / torchserve `llama3-8b`, `llama3.1-8b`) updated to the **vLLM 0.18 entrypoints layout** (`vllm.entrypoints.openai.{chat_completion,completion,models,engine}.{protocol,serving}`).
  * C++ `cpp/text_generation/llama_class_example.cc`: introduces `check_success` / `check_nonnull` helpers for safer rebel-runtime error handling.

## March, 27th 2026 (v0.10.2)

* Compatible versions:
  * `rebel-compiler`: v0.10.2
  * `optimum-rbln`: v0.10.2
  * `vllm-rbln`: v0.10.2
  * `docs.rbln.ai`: v0.10.2
* **Added new examples**
  * `image-text-to-text`: **Qwen3-VL-2B, Qwen3-VL-4B, Qwen3-VL-8B**.
* **Dependency updates**
  * `torch`: pin to `2.9.1+cpu`
  * `torchvision`: pin to `0.24.1+cpu`
  * `torchaudio`: pin to `2.9.1+cpu`
* **Notes**
  * Install guide: add `--extra-index-url https://download.pytorch.org/whl/cpu`

## February, 26th 2026 (v0.10.1)

* Compatible versions:
  * `rebel-compiler`: v0.10.1
  * `optimum-rbln`: v0.10.1
  * `vllm-rbln`: v0.10.1
  * `docs.rbln.ai`: v0.10.1
* **Added new examples**
  * `Depth estimation`: **Depth-Anything-3**
* **Dependency updates**
  * `torch`: pin to `2.9.0`
* **Notes**
  * Install guide: remove `--extra-index-url https://download.pytorch.org/whl/cpu`

## February, 9th 2026 (v0.10.0.post1)

* Compatible version:
  * `rebel-compiler`: v0.10.0
  * `optimum-rbln`: v0.10.0.post2
  * `vllm-rbln`: v0.10.0
  * `docs.rbln.ai`: v0.10.0
* **Hotfix**
  * `EXAONE-3.5`: Pin revisions for Hugging Face loading and align EXAONE-3.5 scripts with model-zoo
* **Dependency updates**
  * `N/A`
* **Notes**
  * Compatibility unchanged; this is a post-release hotfix on top of `v0.10.0`

## January, 30th 2025 (v0.10.0)

* Compatible version:
  * `rebel-compiler`: v0.10.0
  * `optimum-rbln`: v0.10.0.post2
  * `vllm-rbln`: v0.10.0
  * `docs.rbln.ai`: v0.10.0
* **Added new examples**
  * `Text2Text-generation`: **GPT-OSS-20B (MoE)**
* **Dependency updates**
  * `transformers`: `4.57.1` → `4.57.3`
  * `cosmos-guardrail`: Git source/commit updated (Cosmos Predict1 examples)
* **Notes**
  * MoE spotlight (first MoE-class example): 21B params / 3.6B active, MXFP4 MoE-weights, Harmony format (per [model card](https://huggingface.co/openai/gpt-oss-20b))

## December, 26th 2025 (v0.9.4)

* Compatible version:
  * `rebel-compiler`: v0.9.4
  * `optimum-rbln`: v0.9.4
  * `vllm-rbln`: v0.9.4
  * `docs.rbln.ai`: v0.9.4
* **Added new examples**
  * `Vision2Seq`: **PaliGemma (3B) and PaliGemma2 (3B)**
  * `Text-generation`: **Gemma2-9B-IT**
  * `Object-detection`: **YOLOv11**
* **Dependency updates**
  * `N/A`
* **Notes**
  * `N/A`

## November, 27th 2025 (v0.9.3)

* Compatible version:
  * `rebel-compiler`: v0.9.3
  * `optimum-rbln`: v0.9.3
  * `vllm-rbln`: v0.9.3
  * `docs.rbln.ai`: v0.9.3
* **Added new examples**
  * `Image-to-video`: **Stable Video Diffusion**
  * `rayserve` serving framework
    * Decoder-only: llam3-8b, llama3.1-8b
    * Vision: yolov8, resnet50
* **Dependency updates**
  * `N/A`
* **Notes**
  * Enhanced the user experience and convenience of cosmos-transfer1.

## October, 31th 2025 (v0.9.2)

* Compatible version:
  * `rebel-compiler`: v0.9.2
  * `optimum-rbln`: v0.9.2
  * `vllm-rbln`: v0.9.2
  * `docs.rbln.ai`: v0.9.2
* **Added new examples**
  * `Visual reasoning`: **Cosmos-Reason1**
  * `Visual document retrieval`: **ColQwen2**, **ColQwen2.5**
* **Dependency updates**
  * `torch`==2.8.0
  * `transformers`==4.57.1
  * `diffusers`==0.35.1
  * `numpy`>=2.0.2
  * `torchvision`<=0.23.0
  * `torchaudio`<=2.8.0
  * `imageio`==2.37.0
* **Notes**
  * Tooling: refreshed `pre-commit` / `ruff` pins

## September, 30th 2025 (v0.9.1)

* Compatible version:
  * `rebel-compiler`: v0.9.1
  * `optimum-rbln`: v0.9.1
  * `vllm-rbln`: v0.9.1
  * `docs.rbln.ai`: v0.9.1
* **Added new examples**
  * `video-to-video`: **Cosmos-Transfer1** (Multi-Control, Regional Prompting, Multiview, LVG, 4K Upscaler).
  * `zero-shot-detection`: **Grounding DINO** (base, tiny).
  * `multimodal`: **Qwen2-VL**.
* **Dependency updates**
  * `loguru` ≥ 0.7.3.
* **Notes**
  * Added `huggingface/third-party-models/` to host unofficial models **outside the standard Hugging Face Transformers and Diffusers ecosystem**.

## Aug., 28th 2025 (v0.8.3)

* Compatible version:
  * `rebel-compiler`: v0.8.3
  * `optimum-rbln`: v0.8.3
  * `vllm-rbln`: v0.8.3
  * `docs.rbln.ai`: v0.8.3
* **Added new examples**
  * `video-segmentation`: **SAM2**.
  * `depth-estimation`: **Depth-Anything-v2**.
  * `segmentation`: **Yolo11-seg**.
  * `text2text-generation`: **Qwen2.5** (32B, 72B); **Qwen3** (32B).
* **Dependency updates**
  * No updates to requirements.txt.

## July, 31th 2025 (v0.5.12)

* Compatible version:
  * `rebel-compiler`: v0.8.2
  * `optimum-rbln`: v0.8.2
  * `vllm-rbln`: v0.8.2
  * `docs.rbln.ai`: v0.8.2
* **Added new examples**
  * `video-to-video`: Cosmos‑7B / Cosmos‑14B + **Pixtral‑12B** prompt upsampler path.
  * `image-text-to-text`: **LLaVA‑1.5‑7B**.
  * `image-text-to-text`: **Pixtral‑12B**.
  * `sentence-similarity`: **Qwen3 Embedding** (0.6B, 4B) and **Qwen3 Reranker** (0.6B, 4B).
  * `text2text-generation`: **Qwen2.5** (0.5B, 1.5B, 3B); **Qwen3** (0.6B, 1.7B, 4B, 8B).
  * `text2text-generation`: **Pegasus** (e.g., `google/pegasus-xsum`).
* **Dependency updates**

  * **CMake ≥ 3.22** required for all C++ samples (`cpp/*/requirements.txt`).
  * **FFmpeg ≥ 5** required when using **torchcodec**.
  * **torchcodec ≥ 0.4.0** added to AST/Wav2Vec/Whisper examples.

## July, 4th 2025 (v0.5.11)

* Compatible version:
  * `rebel-compiler`: v0.8.1
  * `optimum-rbln`: v0.8.1
  * `vllm-rbln`: v0.8.1
* Added new models:
  * `Video Generation`:
    * Cosmos-7B (Text-to-Video / Video-to-Video)
    * Cosmos-14B (Text-to-Video / Video-to-Video)
  * `Multimodal`:
    * Gemma-3 (4B / 12B) – Image-Text-to-Text
    * ColPali – Visual Document Retrieval
  * `Natural Language Processing`:
    * A.X-4.0-light – Text2text-generation
    * Midm-2.0 – Text2text-generation
  * `vLLM` Toolkit
    * Encoder-Decoder: T5
    * Multimodal: BLIP-2, Gemma-3, Idefics-3, Qwen-2.5-VL
* Dependency updates
  * PyTorch updated to **v2.7.0**
  * TorchVision updated to **≤ 0.22.0**
  * TorchAudio updated to **≤ 2.7.0**
  * `peft` updated to **≥ 0.15.0**
  * `huggingface-hub` updated to **≥ 0.23.0**
* Codebase improvements
  * Removed redundant `torch._dynamo.config.inline_inbuilt_nn_modules = False` overrides (now handled centrally).

## May, 30th 2025 (v0.5.10)
- Compatible version:
    - `rebel-compiler`: v0.8.0
    - `optimum-rbln`: v0.8.0
- Added new models:
    - `Natural Language Processing`:
        - OPT-2.7B/6.7B
    - `Multimodal`
        - Gemma3-27B
        - BLIP2-OPT-2.7B/6.7B
- Inference script update to sync with `optimum-rbln`
    - huggingface/diffusers/image-to-image/stable_diffusion_i2i/sd-v1.5-controlnet/inference.py
    - huggingface/diffusers/image-to-image/stable_diffusion_xl_i2i/sdxl-base-1.0-controlnet/inference.py
    - huggingface/transformers/speech-recognition/wav2vec
    - huggingface/transformers/depth-estimation/dpt/inference.py

## April, 30th 2025 (v0.5.9)
- Compatible version:
    - `rebel-compiler`: v0.7.4
    - `optimum-rbln`: v0.7.4
- Added new models:
    - `Natural Language Processing`:
        - Idefics3-8B-Llama3
        - Qwen2.5-VL-7B
        - T5-11B
        - Sentence-T5-XXL
        - TimeSeriesTransformer
- Dependency updates
    - PyTorch updated to version v2.6.0 
    - Transformers updated to version v4.50.3
- Renamed the direcotry from `embedding retrieval` to `sentence similarity`

## March, 28th 2025 (v0.5.8)
- Compatible version:
    - `rebel-compiler`: v0.7.3
    - `optimum-rbln`: v0.7.3.post2
- Added new models:
    - `Natural Language Processing`:
        - EXAONE-3.5-32B
        - BGE-Small-en-v1.5
        - BGE-Base-en-v1.5
        - BGE-Large-en-v1.5
    - `Generative AI`
        - Kandinsky v2.2
            - Text2Image
            - Image2Image 
- Updated to restructure the directories for the HuggingFace models, differentiating between the diffusers and transformers models
- Changed the default input image size from 512 to 768 for knadinsky v2.2 Inpaint examples

## Feburary, 28th 2025 (v0.5.7)
- Compatible version:
    - `rebel-compiler`: v0.7.2
    - `optimum-rbln`: v0.7.2
- Added new models:
    - `Natural Language Processing`:
        - DeepSeek-R1-Distill-Llama-8B
        - DeepSeek-R1-Distill-Llama-70B
        - DeepSeek-R1-Distill-Qwen-1.5B
        - DeepSeek-R1-Distill-Qwen-7B
        - DeepSeek-R1-Distill-Qwen-14B
        - DeepSeek-R1-Distill-Qwen-32B
        - Ko-Reranker
        - KR-SBERT
        - LaBSE
    - `Generative AI`
        - Kandinsky v2.2 - Inpainting
- Added supplementary guides for the model serving tutorial
    -  [Software > Model Serving > Nvidia Triton Infernece Server](https://docs.rbln.ai/software/model_serving/torchserve/torchserve.html)
- Updated to support the latest transformers (v4.48.3) and diffusers (v0.31.0)  

## Feburary, 4th 2025 (v0.5.6)
- Compatible version:
    - `rebel-compiler`: v0.7.1
    - `optimum-rbln`: v0.2.0
- Added new models:
    - `Natural Language Processing`:
        - Llama3.1-8B/70B
        - Llama3.2-3B
        - Llama3.3-70B
        - KONI-Llama3.1-8B
    - `Computer Vision`
        - YOLOv10-n/s/m/b/l/x

## December, 27th 2024 (v0.5.5)
- Compatible version:
    - `rebel-compiler`: v0.6.2
    - `optimum-rbln`: v0.1.15
- Added new models:
    - `Natural Language Processing`:
        - EXAONE-3.5-2.4b
        - EXAONE-3.5-7.8b
    - `Generative AI`
        - Stable Diffusion
            - Inpainting
        - Stable Diffusion XL
            - Inpainting
            - Text to Image + ControlNet
            - Image to Image + ControlNet
        - Stable Diffusion V3
            - Text to Image
            - Image to Image
            - Inpainting
    - `Computer Vision`
        - YOLOv5-Face
    - `vLLM`
        - Llama3
        - BART
        - Llava-Next
- Improved the formatting of all model code for better readability and maintainability
- Added supplementary guides for the model serving tutorials, [Tutorial > Advanced > LLM Serving > LLM Serving with Continous Batching](https://docs.rbln.ai/tutorial/advanced/llm_serving_vllm.html) and [Software > Model Serving > Nvidia Triton Infernece Server](https://docs.rbln.ai/software/model_serving/tritonserver.html)

## November, 27th 2024 (v0.5.4)
- Compatible version:
    - `rebel-compiler`: v0.6.1
    - `optimum-rbln`: v0.1.13
- Added new models:
    - `Natural Language Processing`:
        - Qwen2.5-7b
        - Qwen2.5-14b
        - LLama3-8b + LoRA
    - `Generative AI`
        - StableDiffusion + LCM LoRA
        - StableDiffusionXL + LCM LoRA + Pixel LoRA
- Dependency updates:
    - PyTorch: udpated to version `v2.5.1`
    - TensorFlow: updated to version `v2.18.0`
        - TensorFlow has adopted Keras 3.0 starting from version `v2.16.0`. To ensure compatibility with existing models using Keras 2, we have incorporated the `tf_keras` package into the existing TensorFlow codebase. This allows seamless integration and maintains backward compatibility with the legacy models 
- Model deprecation:
    - 3DDFA  

## October, 30th 2024 (v0.5.3)
- Compatible version:
    - `rebel-compiler`: v0.5.12
    - `optimum-rbln`: v0.1.12
- Added new models:
    - `Natural Language Processing`:
        - Qwen2-7b
        - EXAONE-3.0-7.8b
        - Salamandra-7b
        - Phi-2
        - Whisper-large-v3-turbo
    - `Computer Vision`
        - ViT-large
        - SAM2.1_hiera_large 

## September, 27th 2024 (v0.5.2)
- Compatible version:
    - `rebel-compiler`: v0.5.10
    - `optimum-rbln`: v0.1.11
- Added new models:
    - `Multi Modal`:
        - Llava-Next
    - `Natural Language Processing`:
        - E5-Base-4k
        - KoBART
        - BGE-Reranker-Base/Large
    - `Computer Vision`
        - MotionBERT Action Recognition
- Updated Whisper models to support generating token timestamps and long-form transcription

## August, 30th 2024 (v0.5.1)
- Compatible version:
    - `rebel-compiler`: v0.5.9
    - `optimum-rbln`: v0.1.9
- Added new models:
    - `Natural Language Processing`:
        - Gemma-2B/7B
        - Mistral-7B
        - DistilBERT
    - `Computer Vision`
        - MotionBERT Pose Estimation
        - pytorch_dynamo
            - YOLOv3/4/5/6/X

## August, 16th 2024 (v0.5.0)
- Compatible version:
    - `rebel-compiler`: v0.5.8
    - `optimum-rbln`: v0.1.8
- We are excited to announce support for pytorch2.0 dynamic feature, i.e. torch.compile(). Sample code can be found in `rbln-model-zoo/pytorch_dynamo`.
- Added new models:
    - `Natural Language Processing`:
        - Mi:dm-7b
        - BGE-M3
        - BGE-Reranker-v2-m3
        - SecureBERT
        - RoBERTa

## July, 25th 2024 (v0.4.1)
- Compatible version:
    - `rebel-compiler`: v0.5.7
    - `optimum-rbln`: v0.1.7
- Added a new model:
    - `Computer Vision`:
        - DPT-large

## July, 10th 2024 (v0.4.0)
- Compatible version:
    - `rebel-compiler`: v0.5.2
    - `optimum-rbln`: v0.1.4
- Added the following models:
    - `Computer Vision`:
        - `Image Classification`: EfficientNet-b0/1/2/3/4/5/6/7, EfficientNetV2-b0/b1/b2/b3/small/medium/large, WideResNet50_2/101_2, MnasNet0_5/0_75/1_0/1_3, NasNetMobile/Large, MobileNet, MobileNetV2, MobileNetV3-small/large, ResNet18/34/50/101/152, ResNetV2-50/101/152, AlexNet, VGG11/13/16/19, VGG_BN_11/13/16/19, SqueezeNet1_0/1_1, GoogLeNet, InceptionV3, ShuffleNetV2_x0_5/x1_0/x1_5/x2_0, DenseNet121/161/169/201, InceptionResNetV2, Xception, ResNetRS50/101/152/200/270/350/420, ResNext50_32x4d/101_32x8d/101_64x4d, ConvNext-tiny/small/base/large/xlarge, RegNetY-200MF/400MF/600MF/800MF/1.6GF/3.2GF/4GF/6.4GF/8GF/12GF/16GF/32GF/128GF, RegNetX-200MF/400MF/600MF/800MF/1.6GF/3.2GF/4GF/6.4GF/8GF/12GF/16GF/32GF, 
        - `Object Detection`: YOLOv3/v4/v5/v6/v7/v8/X
        - `Face Alignment`: 3DDFA_V2
        - `Segmentation`: FCN_ResNet50/101, DeepLabV3_ResNet50/101, DeepLabV3_MobileNetV3Large, UNet
        - `Video Classification`: S3D, R3D_18, MC3_18, R(2+1)D_18
        - `Depth Estimation`: UNet-DenseNet201
    - `Natural Language Processing`:
        - `Large Language Model`: LLama3-8b, Llama2-7b/13b, Solar-10.7b, EEVE-Korean-10.8b, T5-small/base/large/3b, BART-base/large, GPT2-base/medium/large/xlarge
        - `Question & Answering`: BERT-base/large
        - `Masked Language Model`: BERT-base/large
    - `Speech Processing`:
        - `Speech Recognition`: Wav2Vec2, Whisper-Tiny/Small/Base/Large
        - `Audio Classification`: Audio-Spectogram-Transformer
        - `Speech Seperation`: ConvTasNet
    - `Generative AI`:
        - `Image Generation`: StableDiffusionV1.5, Controlnet, StableDiffusionXL-Base-1.0, SDXL-Turbo
