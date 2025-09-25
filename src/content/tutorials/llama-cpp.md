---
title: "llama.cpp on Jetson: Local LLMs with CUDA"
description: "Build, run, and serve GGUF models on Jetson with llama.cpp - from a clean flash to first token"
difficulty: "Beginner"
duration: "25 min"
tags: ["llama.cpp", "llm", "gguf", "cuda", "qwen", "nemotron"]
model: "llama.cpp"
publishedAt: 2025-09-25
author: "Asier Arranz"
featured: true
---

`llama.cpp` is a lightweight C/C++ inference stack that runs LLMs locally with minimal dependencies - and it now ships an OpenAI-compatible server, so you can wire it into your apps the same way you would any cloud API. It is a great fit for Jetson: small, efficient, and CUDA-accelerated.

In this guide, we will take the steps that were automated in your demo menu and turn them into a clean, repeatable tutorial - assuming a freshly flashed Jetson and a Python 3.10 environment (Conda or uv optional). We will do it without using your wrapper script, but we will mirror its model choices and runtime flags so your developers see the same behavior.

## 🎯 Overview

You will learn how to:

- Build llama.cpp with CUDA and libcurl (so it can pull models directly from Hugging Face).
- Run models like Cosmos-Reason1, Nemotron Mini 4B, Qwen2.5-7B, DeepSeek R1-Distill 7B, Mathstral-7B, Phi-4-mini, and QwQ-32B using `llama-cli` with the same flags your script uses.
- Serve an OpenAI-compatible API with `llama-server`.
- (Optional) Use containers via `jetson-containers` if you prefer not to touch your host.

## 📋 Prerequisites

### Hardware (pick one)

- Jetson AGX Orin 32-64GB - best experience
- Jetson Orin NX 16GB - solid
- Jetson Orin Nano 8GB - stick to smaller models or lower quants

Tip (storage): NVMe SSD strongly recommended for faster model loads.

### Software

- JetPack 5/6 (L4T r35.x / r36.x) with CUDA and cuDNN preinstalled
- Ubuntu aarch64 (as provided by JetPack)
- Internet (to fetch sources/models)

### Swap (recommended on lower-RAM systems)

Your demo bootstraps a 32 GB swapfile before launching the UI. Mirroring that here helps with large downloads and spikes.

```bash
# One-time swap setup (requires sudo)
sudo fallocate -l 32G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=32768 status=progress
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

---

## 🚀 Method 1: Native Build (CUDA + libcurl)

We will compile llama.cpp with CUDA for GPU offload and libcurl so the binaries can pull GGUF models directly from Hugging Face (no Python required).

### 1) Install build deps

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake libcurl4-openssl-dev
```

Why libcurl? Without it, llama.cpp cannot download from Hugging Face (you will see "built without libcurl" errors).

### 2) Clone & build

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp

# CMake build (recommended)
cmake -S . -B build -DGGML_CUDA=ON -DLLAMA_CURL=ON
cmake --build build --config Release -j"$(nproc)"
```

- `GGML_CUDA=ON` is the current way to enable the CUDA backend (the older `LLAMA_CUDA` is deprecated).
- `LLAMA_CURL=ON` links libcurl so `--hf-repo` works from the CLI/server.

> If you prefer the Makefile, an equivalent build is commonly done with:
> `LLAMA_CUBLAS=1 LLAMA_CURL=1 make -j"$(nproc)"` (cuBLAS/CUDA + curl).

### 3) Quick smoke test (Hugging Face direct)

```bash
~/llama.cpp/build/bin/llama-cli \
  --hf-repo Qwen/Qwen2.5-7B-Instruct-GGUF:q4_k_m \
  -ngl 999 -c 2048 -n 64 -i --simple-io \
  -p "Hello Jetson! One short sentence, please."
```

- `--hf-repo` tells llama.cpp to fetch GGUF from Hugging Face; `--hf-file` lets you pin a specific file if needed.
- `-ngl 999` offloads all layers to GPU (same flag your script uses).
- `-c 2048 -n 64 -i --simple-io` match the demo defaults for context, max tokens, and a simple interactive loop.

If that prints a short reply, you’re ready.

---

## 🐳 Method 2: Container (no host changes)

Prefer containers? `jetson-containers` carries an up-to-date llama.cpp image with CUDA enabled and helpers like `autotag` to pick the right tag for your JetPack.

```bash
# One-time setup
git clone https://github.com/dusty-nv/jetson-containers ~/jetson-containers
bash ~/jetson-containers/install.sh

# Run llama.cpp with persistent model cache
jetson-containers run --name llama-cpp \
  -v ~/hf:/root/.cache/huggingface \
  $(autotag llama.cpp)
```

Inside the container:

```bash
llama-cli --hf-repo Qwen/Qwen2.5-7B-Instruct-GGUF:q4_k_m \
  -ngl 999 -c 2048 -n 64 -i --simple-io \
  -p "Hello from Jetson container!"
```

---

## 🌐 Serve an OpenAI-compatible API

`llama-server` exposes REST endpoints compatible with many OpenAI clients.

```bash
# Start server on port 8000 and pull a model on-demand
~/llama.cpp/build/bin/llama-server \
  --hf-repo Qwen/Qwen2.5-7B-Instruct-GGUF:q4_k_m \
  -c 2048 -ngl 999 --host 0.0.0.0 --port 8000
```

Test it:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "qwen2.5-7b-instruct",
        "messages": [{"role":"user","content":"Explain CUDA streams in 2 lines."}],
        "stream": false
      }'
```

---

## 📦 Ready-to-Run Model Examples (same picks as your menu)

Below are one-liners that mirror your script's flags and model set. They all use GGUF repos on Hugging Face.

> All commands assume: `cd ~/llama.cpp` and the binaries are under `./build/bin/`.

### Text-only (CLI)

```bash
# Qwen 2.5 (7B) - general chat, fast on Orin
./build/bin/llama-cli --hf-repo Qwen/Qwen2.5-7B-Instruct-GGUF:q4_k_m \
  -no-cnv -ngl 999 -c 2048 -n 64 -i --simple-io \
  -p "Give me three practical Jetson LLM ideas."
```

```bash
# Nemotron Mini (4B) - small, edge-friendly
./build/bin/llama-cli --hf-repo bartowski/Nemotron-Mini-4B-Instruct-GGUF:q4_k_m \
  -no-cnv -ngl 999 -c 2048 -n 64 -i --simple-io \
  -p "Summarize: Jetson edge AI uses."
```

```bash
# DeepSeek-R1 Distill (7B) - reasoning-tuned
./build/bin/llama-cli --hf-repo eaddario/DeepSeek-R1-Distill-Qwen-7B-GGUF:q4_k_m \
  -no-cnv -ngl 999 -c 2048 -n 64 -i --simple-io \
  -p "Solve: 24*17 in your head and explain."
```

```bash
# Mathstral (7B) - math leaning
./build/bin/llama-cli --hf-repo MaziyarPanahi/mathstral-7B-v0.1-GGUF:q4_k_m \
  -no-cnv -ngl 999 -c 2048 -n 64 -i --simple-io \
  -p "Show a quick proof sketch of the Pythagorean theorem."
```

```bash
# Phi-4-mini (3.8B) - tiny reasoning model (third-party GGUF ports)
./build/bin/llama-cli --hf-repo lm-kit/phi-4-mini-3.8b-instruct-gguf:q4_k_m \
  -no-cnv -ngl 999 -c 1024 -n 64 -i --simple-io \
  -p "One practical tip to optimize CUDA kernels."
```

```bash
# QwQ-32B - heavy, AGX Orin class (use low-bit quants)
./build/bin/llama-cli --hf-repo bartowski/QwQ-32B-Preview-GGUF:q4_k_m \
  -no-cnv -ngl 999 -c 2048 -n 64 -i --simple-io \
  -p "Reason step-by-step: why does GPU memory matter for LLMs?"
```

### Vision/LMM (text-only sanity check)

```bash
# Cosmos-Reason1 (7B VLM) - will answer text; image I/O requires VLM examples
./build/bin/llama-cli --hf-repo mradermacher/Cosmos-Reason1-7B-GGUF:q4_k_m \
  -no-cnv -ngl 999 -c 2048 -n 128 -i --simple-io \
  -p "What makes a good step-by-step tutorial?"
```

> These command lines intentionally mirror the flags from your menu (`-ngl 999`, `-c 2048`, interactive/simple-io).

---

## ⚙️ Tuning for Jetson

- GPU offload: `-ngl 999` offloads all layers; lower it if you run out of VRAM (same pattern used by your script).
- Context length: start with `-c 2048` and grow cautiously - long contexts multiply memory use.
- Quantization choice: start with Q4_K_M; drop to Q3/IQ variants on Orin Nano; raise to Q5/Q6/Q8 on AGX Orin for quality. (Repo cards list sizes and quants.)
- Swap: keep the 32 GB swapfile on low-RAM devices (same rationale as the demo).

---

## 🌐 Using `llama-server` with apps

Most OpenAI-client SDKs let you set a base URL. Point them to `http://<JETSON_IP>:8000/v1` and use any dummy API key. The endpoints and JSON schema follow the OpenAI Chat Completions API.

---

## 🧪 Sanity checks

```bash
# Tokens/sec smoke test
time ./build/bin/llama-cli --hf-repo Qwen/Qwen2.5-7B-Instruct-GGUF:q4_k_m \
  -ngl 999 -c 2048 -n 100 -p "Write a 100-word story about a robot barista on Jetson."
```

If throughput looks low, try:

- lowering context (`-c 1024`)
- using a smaller/leaner quant (e.g., `q3_k_m` on the repo)
- confirming CUDA build flags (and that GPU is visible)

---

## 🐛 Troubleshooting

- "built without libcurl / Hugging Face not supported" - Install `libcurl4-openssl-dev` and rebuild with `-DLLAMA_CURL=ON`.
- GPU is not used - Ensure you built with `-DGGML_CUDA=ON` (CMake) or CUDA flags in Makefile.
- OOM (VRAM/RAM) - Use smaller quants (Q3/IQ*), reduce `-c`, or lower `-ngl`.
- Slow first run - The model is downloaded once to cache (e.g., `~/.cache/llama.cpp`) when using `--hf-repo`.

---

## 📚 Why these models?

Your original menu featured these families for good Jetson coverage - tiny to large, general chat to math/reasoning and VLM. The commands above re-use the same Hugging Face repos and flags you encoded.

---

## ✅ What you accomplished

- Built llama.cpp with CUDA + libcurl on Jetson.
- Pulled and ran GGUF models directly from Hugging Face using `llama-cli`.
- Served an OpenAI-compatible API locally with `llama-server`.
- Mirrored your demo's runtime flags and model set without relying on the menu script.

---

### Next steps

- Add Open WebUI or your own front-end pointing to `llama-server`.
- Experiment with Qwen and Nemotron variants at different quants for your specific Jetson SKU.
- Consider a containerized workflow in CI using `jetson-containers` for reproducible builds on all dev kits.

---

Notes:

- Respect each model's license/usage terms on Hugging Face.
- VLM/image input requires the specific multimodal examples in llama.cpp (the CLI commands above just validate text).


