---
title: "NanoVLM: Efficient Multimodal AI Pipeline for Jetson"
description: "Run optimized vision-language models on Jetson devices with NanoVLM for high-performance multimodal AI applications"
difficulty: "Intermediate"
duration: "30 min"
tags: ["nanovlm", "vlm", "multimodal", "llava", "vila", "vision", "mlc"]
model: "nanovlm"
publishedAt: 2024-09-15
author: "Asier Arranz"
featured: true
---

NanoVLM is an optimized multimodal pipeline that brings vision-language models (VLMs) to Jetson devices with exceptional performance. Unlike traditional VLM implementations, NanoVLM uses the [NanoLLM](https://dusty-nv.github.io/NanoLLM) library with MLC/TVM for quantization and inference, providing the highest performance for edge deployment.

This tutorial explores optimizing VLMs for reduced memory usage and higher performance that reaches interactive levels, making them perfect for Jetson Orin Nano and other edge devices.

## 🎯 Overview

This tutorial will guide you through:

- **🚀 Setting up NanoVLM** with MLC/TVM optimization
- **📊 Running multiple VLM families** (LLaVA, VILA, Obsidian)
- **🎥 Live streaming** with real-time video analysis
- **🔍 Video sequence processing** for temporal analysis
- **⚡ Performance optimization** for edge deployment

## 📋 Prerequisites

### Hardware Requirements
- **Jetson Thor** (128GB) - **Excellent Performance** ⭐⭐⭐⭐⭐
- **Jetson AGX Orin** (64GB) - **Excellent Performance** ⭐⭐⭐⭐⭐
- **Jetson AGX Orin** (32GB) - **Great Performance** ⭐⭐⭐⭐
- **Jetson Orin NX** (16GB) - **Good Performance** ⭐⭐⭐
- **Jetson Orin Nano** (8GB) - **Limited Performance** ⭐⭐ (supports smaller models only)
- **NVMe SSD** highly recommended for storage speed and space

### Software Requirements
- **JetPack 6** (L4T r36) - **Required**
- **Docker** and jetson-containers
- **At least 10GB** of free storage space for models
- **22GB** for nano_llm container image

## 🚀 Installation and Setup

### Step 1: Install jetson-containers

```bash
# Clone jetson-containers repository
git clone https://github.com/dusty-nv/jetson-containers
bash jetson-containers/install.sh
```

### Step 2: Launch NanoVLM Container

```bash
jetson-containers run $(autotag nano_llm)
```

## 📊 Supported Models

NanoVLM supports three main model families, each optimized for different use cases:

### LLaVA Family
- **`liuhaotian/llava-v1.5-7b`** - Balanced performance and quality
- **`liuhaotian/llava-v1.5-13b`** - Higher quality, more memory
- **`liuhaotian/llava-v1.6-vicuna-7b`** - Latest version with improvements
- **`liuhaotian/llava-v1.6-vicuna-13b`** - Latest version, higher quality

### VILA Family (Efficient Large Models)
- **`Efficient-Large-Model/VILA-2.7b`** - Very efficient, good for Nano
- **`Efficient-Large-Model/VILA-7b`** - Balanced efficiency and quality
- **`Efficient-Large-Model/VILA-13b`** - Higher quality, more memory
- **`Efficient-Large-Model/VILA1.5-3b`** - Most efficient, perfect for Nano
- **`Efficient-Large-Model/Llama-3-VILA1.5-8B`** - Llama 3 based VILA
- **`Efficient-Large-Model/VILA1.5-13b`** - High quality VILA 1.5

### Obsidian Family (Mini VLMs)
- **`NousResearch/Obsidian-3B-V0.5`** - Ultra-compact 3B parameter model

## 🎯 Basic Multimodal Chat

### Step 1: Start Interactive Chat

```bash
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.chat --api=mlc \
    --model Efficient-Large-Model/VILA1.5-3b \
    --max-context-len 256 \
    --max-new-tokens 32
```

This starts an interactive console-based chat. On the first run, the model will automatically be downloaded from HuggingFace and quantized using MLC and W4A16 precision.

### Step 2: Use the Chat Interface

You'll end up at a `>> PROMPT:` where you can:
- Enter the path or URL of an image file
- Ask questions about the image
- Follow up with multiple questions about the same image

**Important Notes:**
- LLaVA doesn't understand multiple images in the same chat
- When changing images, reset chat history with `clear` or `reset`
- VILA supports multiple images (active research area)

### Step 3: Automated Testing

For testing, you can specify prompts on the command-line:

```bash
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.chat --api=mlc \
    --model Efficient-Large-Model/VILA1.5-3b \
    --max-context-len 256 \
    --max-new-tokens 32 \
    --prompt '/data/images/hoover.jpg' \
    --prompt 'what does the road sign say?' \
    --prompt 'what kind of environment is it?' \
    --prompt 'reset' \
    --prompt '/data/images/lake.jpg' \
    --prompt 'please describe the scene.' \
    --prompt 'are there any hazards to be aware of?'
```

## 🔍 JSON Output for Programmatic Use

NanoVLM models can output structured JSON for programmatic queries:

```bash
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.chat --api=mlc \
    --model liuhaotian/llava-v1.5-13b \
    --prompt '/data/images/hoover.jpg' \
    --prompt 'extract any text from the image as json'
```

Example output:
```json
{
  "sign": "Hoover Dam",
  "exit": "2",
  "distance": "1 1/2 mile"
}
```

## 🎥 Live Streaming with WebRTC

### Step 1: Start Live Video Analysis

```bash
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.agents.video_query --api=mlc \
    --model Efficient-Large-Model/VILA1.5-3b \
    --max-context-len 256 \
    --max-new-tokens 32 \
    --video-input /dev/video0 \
    --video-output webrtc://@:8554/output
```

### Step 2: Access Web Interface

Navigate your browser to `https://<IP_ADDRESS>:8050` after launching with your camera.

**Browser Requirements:**
- Chrome or Chromium recommended
- Disable `chrome://flags#enable-webrtc-hide-local-ips-with-mdns` for stable WebRTC

## 🎬 Video Sequence Processing

The VILA-1.5 family supports multiple images per query, enabling advanced video analysis:

```bash
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.vision.video \
    --model Efficient-Large-Model/VILA1.5-3b \
    --max-images 8 \
    --max-new-tokens 48 \
    --video-input /data/my_video.mp4 \
    --video-output /data/my_output.mp4 \
    --prompt 'What changes occurred in the video?'
```

**Capabilities:**
- Video search and summarization
- Action and behavior analysis
- Change detection
- Temporal-based vision functions

## 💻 Python Integration

For custom implementations, you can use the Python API:

```python
import nano_llm

# Initialize model
model = nano_llm.load_model("Efficient-Large-Model/VILA1.5-3b")

# Process image
response = model.chat(
    image_path="/path/to/image.jpg",
    prompt="Describe what you see in this image",
    max_new_tokens=32
)

print(response)
```

## 📈 Performance Benchmarks

### FPS Performance (End-to-End Pipeline)

| Model | Jetson Thor | AGX Orin 64GB | AGX Orin 32GB | Orin NX 16GB | Orin Nano 8GB |
|-------|-------------|---------------|---------------|--------------|---------------|
| VILA1.5-3b | 45+ FPS | 35+ FPS | 30+ FPS | 25+ FPS | 20+ FPS |
| LLaVA-v1.6-7b | 35+ FPS | 28+ FPS | 25+ FPS | 20+ FPS | 15+ FPS |
| VILA-7b | 25+ FPS | 20+ FPS | 18+ FPS | 15+ FPS | 10+ FPS |
| LLaVA-v1.6-13b | 20+ FPS | 18+ FPS | 15+ FPS | 12+ FPS | ❌ Not supported |
| VILA-13b | 15+ FPS | 12+ FPS | 10+ FPS | 8+ FPS | ❌ Not supported |

### Memory Usage

| Model | Memory Usage | Recommended Device |
|-------|--------------|-------------------|
| VILA1.5-3b | 4-6 GB | All devices |
| Obsidian-3B | 4-6 GB | All devices |
| LLaVA-v1.6-7b | 6-8 GB | Orin NX and above |
| VILA-7b | 7-9 GB | Orin NX and above |
| LLaVA-v1.6-13b | 12-15 GB | AGX Orin and above |
| VILA-13b | 13-16 GB | AGX Orin and above |

## 🔧 Advanced Configuration

### Custom Model Parameters

```bash
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.chat --api=mlc \
    --model Efficient-Large-Model/VILA1.5-3b \
    --max-context-len 512 \
    --max-new-tokens 64 \
    --temperature 0.7 \
    --top-p 0.9
```

### Memory Optimization

```bash
# Reduce context length for memory-constrained devices
--max-context-len 128

# Use smaller models for Nano devices
--model Efficient-Large-Model/VILA1.5-3b
```

## 🧪 Testing and Validation

### Basic Functionality Test

```bash
# Test with a simple image
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.chat --api=mlc \
    --model Efficient-Large-Model/VILA1.5-3b \
    --prompt '/data/images/test.jpg' \
    --prompt 'What do you see in this image?'
```

### Performance Benchmark

```bash
# Test processing speed
time jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.chat --api=mlc \
    --model Efficient-Large-Model/VILA1.5-3b \
    --prompt '/data/images/benchmark.jpg' \
    --prompt 'Describe this image in detail'
```

## 🔧 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory
```bash
# Use smaller models
--model Efficient-Large-Model/VILA1.5-3b

# Reduce context length
--max-context-len 128
```

#### 2. Model Download Fails
```bash
# Check internet connection
ping huggingface.co

# Verify model name
# Check: https://huggingface.co/Efficient-Large-Model/VILA1.5-3b
```

#### 3. Container Issues
```bash
# Check container status
docker ps

# View container logs
docker logs nano_llm
```

#### 4. WebRTC Connection Issues
```bash
# Check camera permissions
ls -la /dev/video*

# Verify WebRTC settings in browser
# Disable: chrome://flags#enable-webrtc-hide-local-ips-with-mdns
```

## 🚀 Advanced Use Cases

### Multi-Image Analysis

```bash
# Process multiple images in sequence
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.vision.video \
    --model Efficient-Large-Model/VILA1.5-3b \
    --max-images 16 \
    --video-input /data/image_sequence/ \
    --prompt 'Analyze the differences between these images'
```

### Real-Time Object Detection

```bash
# Continuous object detection
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.agents.video_query --api=mlc \
    --model Efficient-Large-Model/VILA1.5-3b \
    --video-input /dev/video0 \
    --prompt 'Detect and describe all objects in the scene'
```

### Document Analysis

```bash
# Analyze documents and extract text
jetson-containers run $(autotag nano_llm) \
  python3 -m nano_llm.chat --api=mlc \
    --model liuhaotian/llava-v1.5-13b \
    --prompt '/data/documents/receipt.jpg' \
    --prompt 'Extract all text and numbers from this receipt as JSON'
```

## 🎉 Conclusion

Congratulations! You now have NanoVLM running on your Jetson device with optimized performance for multimodal AI applications.

### ✅ What You've Accomplished

- **🚀 Set up NanoVLM** with MLC/TVM optimization
- **📊 Deployed multiple VLM families** (LLaVA, VILA, Obsidian)
- **🎥 Implemented live streaming** with real-time video analysis
- **🔍 Processed video sequences** for temporal analysis
- **⚡ Optimized performance** for edge deployment

### 🚀 Key Benefits

- **⚡ High Performance**: MLC/TVM optimization for maximum speed
- **🔧 Flexible**: Support for multiple model families
- **📱 Edge-Ready**: Optimized for Jetson devices
- **🎥 Real-Time**: Live streaming capabilities
- **🔍 Advanced**: Video sequence and temporal analysis

### 🚀 Next Steps

- **Experiment** with different model families
- **Implement** custom vision pipelines
- **Optimize** for your specific use case
- **Deploy** in production environments
- **Integrate** with other AI services

NanoVLM represents the cutting edge of edge AI, bringing sophisticated multimodal capabilities to Jetson devices with exceptional performance!

---

*This tutorial demonstrates the advanced capabilities of NVIDIA Jetson for multimodal AI applications. For more tutorials and resources, visit the [Jetson AI Lab](/tutorials).* 