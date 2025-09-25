---
title: "Ollama on Jetson: Local LLM Deployment Made Easy"
description: "Deploy and run large language models locally on Jetson devices using Ollama with CUDA support"
difficulty: "Beginner"
duration: "20 min"
tags: ["ollama", "llm", "local", "cuda", "llama3", "phi3"]
model: "ollama"
publishedAt: 2024-09-15
author: "Asier Arranz"
featured: true
---

[Ollama](https://ollama.com) is a popular open-source tool that allows users to easily run large language models (LLMs) locally on their own computer, serving as an accessible entry point to LLMs for many developers and enthusiasts.

It now offers out-of-the-box support for the Jetson platform with CUDA support, enabling Jetson users to seamlessly install Ollama with a single command and start using it immediately.

In this tutorial, we'll explore two installation methods: (1) the default native installation using the official Ollama installer, and (2) the Docker container method, which allows users to avoid making changes to their existing system.

## 🎯 Overview

This tutorial will guide you through:

- **🚀 Installing Ollama** on Jetson devices with CUDA support
- **📦 Running models** like Llama 3.2 and Phi-3 Mini
- **🌐 Setting up Open WebUI** for browser-based interaction
- **⚡ Optimizing performance** for Jetson hardware

## 📋 Prerequisites

### Hardware Requirements
- **Jetson AGX Orin** (32GB or 64GB) - **Recommended**
- **Jetson Orin NX** (16GB) - **Supported**
- **Jetson Orin Nano** (8GB) - **Supported**
- **NVMe SSD** highly recommended for storage speed and space

### Software Requirements
- **JetPack 5** (L4T r35.x) or **JetPack 6** (L4T r36.x)
- **Docker** (for containerized installation)
- **At least 5GB** of free storage space for models

## 🚀 Method 1: Native Installation

Ollama's official installer already supports Jetson and can easily install CUDA-supporting Ollama.

### Step 1: Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

This creates a service to run `ollama serve` on startup, so you can start using the `ollama` command right away.

### Step 2: Verify Installation

```bash
ollama
```

You should see the Ollama help menu with available commands.

### Step 3: Run Your First Model

```bash
# Run Llama 3.2 3B model
ollama run llama3.2:3b

# Or try Phi-3 Mini
ollama run phi3
```

## 🐳 Method 2: Docker Container Installation

For users who prefer containerized deployment, you can use the `jetson-containers` project.

### Step 1: Set Up jetson-containers

```bash
# Clone jetson-containers repository
git clone https://github.com/dusty-nv/jetson-containers
bash jetson-containers/install.sh
```

### Step 2: Launch Ollama Container

```bash
# Option 1: Models cached under jetson-containers/data
jetson-containers run --name ollama $(autotag ollama)

# Option 2: Models cached under your user's home directory
docker run --runtime nvidia --rm --network=host \
  -v ~/ollama:/ollama \
  -e OLLAMA_MODELS=/ollama \
  dustynv/ollama:r36.2.0
```

### Step 3: Use Ollama Client

Start the Ollama command-line chat client with your desired [model](https://ollama.com/library):

```bash
# If running inside the same container as launched above
/bin/ollama run phi3

# If launching a new container for the client in another terminal
jetson-containers run $(autotag ollama) /bin/ollama run phi3
```

### Alternative: Install Client Binary

You can also install Ollama's [binaries](https://github.com/ollama/ollama/releases) for arm64 outside of container (without CUDA, which only the server needs):

```bash
# Download the latest ollama release for arm64 into /bin
sudo wget https://github.com/ollama/ollama/releases/download/$(git ls-remote --refs --sort="version:refname" --tags https://github.com/ollama/ollama | cut -d/ -f3- | sed 's/-rc.*//g' | tail -n1)/ollama-linux-arm64 -O /bin/ollama
sudo chmod +x /bin/ollama

# Use the client like normal outside container
/bin/ollama run phi3
```

## 🌐 Setting Up Open WebUI

To run an [Open WebUI](https://github.com/open-webui/open-webui) server for browser-based interaction:

```bash
docker run -it --rm --network=host \
  --add-host=host.docker.internal:host-gateway \
  ghcr.io/open-webui/open-webui:main
```

You can then navigate your browser to `http://JETSON_IP:8080` and create a local account to login (these credentials are only local).

## 📊 Supported Models

Ollama supports a wide variety of models. Here are some popular ones that work well on Jetson:

### Small Models (Good for Orin Nano)
- **`phi3`** - Microsoft's Phi-3 Mini (3.8B parameters)
- **`llama3.2:1b`** - Meta's Llama 3.2 1B model
- **`gemma2:2b`** - Google's Gemma 2 2B model

### Medium Models (Good for Orin NX/AGX Orin)
- **`llama3.2:3b`** - Meta's Llama 3.2 3B model
- **`mistral:7b`** - Mistral AI's 7B model
- **`llama3.1:8b`** - Meta's Llama 3.1 8B model

### Large Models (AGX Orin 32GB+)
- **`llama3.1:70b`** - Meta's Llama 3.1 70B model
- **`qwen2.5:72b`** - Alibaba's Qwen 2.5 72B model

## ⚡ Performance Optimization

### Memory Management

```bash
# Monitor memory usage
nvidia-smi

# Set model context size for memory optimization
ollama run llama3.2:3b --context-size 2048
```

### GPU Utilization

Ollama uses llama.cpp for inference, which provides good performance on Jetson devices. While it gets roughly half of peak performance versus faster APIs like NanoLLM, it's generally considered fast enough for text chat.

### Storage Optimization

```bash
# Check available models
ollama list

# Remove unused models to free space
ollama rm model_name

# Pull models with specific quantization
ollama pull llama3.2:3b-q4_K_M
```

## 🔧 Advanced Configuration

### Custom Model Configuration

Create a `Modelfile` for custom model configurations:

```dockerfile
FROM llama3.2:3b

# Set system prompt
SYSTEM "You are a helpful AI assistant specialized in Jetson development."

# Set parameters
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
```

Build and run your custom model:

```bash
ollama create my-assistant -f Modelfile
ollama run my-assistant
```

### API Integration

Ollama provides a REST API for integration with other applications:

```bash
# Start Ollama with API enabled
ollama serve

# Make API requests
curl -X POST http://localhost:11434/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3.2:3b",
    "prompt": "Hello, how are you?",
    "stream": false
  }'
```

## 🧪 Testing Your Setup

### Basic Functionality Test

```bash
# Test basic chat functionality
ollama run phi3
```

Then try these prompts:
- "What is the capital of France?"
- "Write a simple Python function to calculate fibonacci numbers"
- "Explain how CUDA works on Jetson devices"

### Performance Benchmark

```bash
# Test generation speed
time ollama run llama3.2:3b -p "Generate a 100-word story about a robot"
```

## 🔧 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
```bash
# Reduce model size or context
ollama run phi3 --context-size 1024
```

#### 2. Model Download Fails
```bash
# Check internet connection
ping ollama.com

# Try pulling with verbose output
ollama pull llama3.2:3b --verbose
```

#### 3. Container Issues
```bash
# Check container status
docker ps

# View container logs
docker logs ollama
```

#### 4. Permission Issues
```bash
# Fix permissions for Ollama directory
sudo chown -R $USER:$USER ~/.ollama
```

## 📈 Performance Benchmarks

| Model | Jetson Orin Nano | Jetson Orin NX | Jetson AGX Orin |
|-------|------------------|----------------|-----------------|
| phi3 | 8-12 tokens/s | 15-20 tokens/s | 25-35 tokens/s |
| llama3.2:3b | 5-8 tokens/s | 12-18 tokens/s | 20-30 tokens/s |
| llama3.2:1b | 12-18 tokens/s | 20-30 tokens/s | 35-50 tokens/s |

*Performance may vary based on system configuration and model quantization*

## 🚀 Next Steps

### Explore More Models
- Try different model families (Mistral, Gemma, Qwen)
- Experiment with different quantization levels
- Test multilingual models

### Integrate with Applications
- Connect Ollama to your Python applications
- Set up a web interface with Open WebUI
- Create custom model configurations

### Optimize for Your Use Case
- Fine-tune models for specific tasks
- Implement RAG (Retrieval-Augmented Generation)
- Build conversational AI applications

## 🎉 Conclusion

Congratulations! You now have Ollama running on your Jetson device with full CUDA support. This gives you access to a wide variety of large language models that can run entirely locally, providing privacy and low-latency inference.

### ✅ What You've Accomplished

- **🚀 Installed Ollama** with CUDA support on Jetson
- **📦 Deployed multiple LLM models** locally
- **🌐 Set up web interface** with Open WebUI
- **⚡ Optimized performance** for edge deployment

### 🚀 Key Benefits

- **🔒 Privacy**: All processing happens locally
- **⚡ Low Latency**: No network delays
- **💰 Cost Effective**: No API fees
- **🔧 Customizable**: Full control over models and configurations

Ollama on Jetson represents a powerful combination of edge computing and AI, enabling sophisticated language model applications that can run anywhere, anytime!

---

*This tutorial demonstrates the capabilities of NVIDIA Jetson for local AI deployment. For more tutorials and resources, visit the [Jetson AI Lab](/tutorials).* 