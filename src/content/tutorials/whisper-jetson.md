---
title: "Run Whisper on Jetson"
description: "Complete guide to set up and run OpenAI Whisper on Jetson devices for real-time audio transcription"
difficulty: "Beginner"
duration: "15 min"
tags: ["whisper", "audio", "transcription"]
model: "whisper"
publishedAt: 2024-01-15
author: "NVIDIA Team"
---

# Run Whisper on Jetson

OpenAI Whisper is a speech recognition model that can transcribe audio to text with high accuracy. In this tutorial, you'll learn how to run Whisper on Jetson devices for real-time audio transcription.

## Prerequisites

- Jetson device (Orin Nano, NX or AGX)
- JetPack 5.1 or higher
- At least 2GB of available RAM
- Python 3.8+

## Installation

### 1. Update the system

```bash
sudo apt update && sudo apt upgrade -y
```

### 2. Install dependencies

```bash
sudo apt install -y python3-pip python3-venv ffmpeg
```

### 3. Create virtual environment

```bash
python3 -m venv whisper_env
source whisper_env/bin/activate
```

### 4. Install Whisper

```bash
pip install openai-whisper
```

## Basic Configuration

### Download the model

Whisper offers several model sizes. For Jetson, we recommend using `base` or `small`:

```bash
# Base model (74M parameters) - Recommended for Orin Nano
whisper --model base

# Small model (244M parameters) - Recommended for Orin NX/AGX
whisper --model small
```

### Verify installation

```bash
python3 -c "import whisper; print('Whisper installed successfully')"
```

## Basic Usage

### Transcribe audio file

```python
import whisper

# Load model
model = whisper.load_model("base")

# Transcribe file
result = model.transcribe("audio.mp3")
print(result["text"])
```

### Real-time transcription

```python
import whisper
import pyaudio
import wave
import numpy as np

def record_audio(duration=5, sample_rate=16000):
    """Record audio from microphone"""
    chunk = 1024
    format = pyaudio.paInt16
    channels = 1
    
    p = pyaudio.PyAudio()
    stream = p.open(format=format,
                   channels=channels,
                   rate=sample_rate,
                   input=True,
                   frames_per_buffer=chunk)
    
    print("Recording...")
    frames = []
    for i in range(0, int(sample_rate / chunk * duration)):
        data = stream.read(chunk)
        frames.append(data)
    
    print("Recording completed")
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    return b''.join(frames)

def transcribe_realtime():
    """Real-time transcription"""
    model = whisper.load_model("base")
    
    while True:
        # Record audio
        audio_data = record_audio(duration=5)
        
        # Save temporarily
        with wave.open("temp.wav", "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(audio_data)
        
        # Transcribe
        result = model.transcribe("temp.wav")
        print(f"Transcription: {result['text']}")

if __name__ == "__main__":
    transcribe_realtime()
```

## Jetson Optimizations

### 1. Use TensorRT

To improve performance, you can convert the model to TensorRT:

```python
import torch
import whisper

# Load model
model = whisper.load_model("base")

# Convert to TensorRT (requires torch2trt)
from torch2trt import torch2trt

model_trt = torch2trt(model, [torch.randn(1, 80, 3000)])
```

### 2. Quantization

Reduce precision to improve speed:

```python
# Use FP16
model = whisper.load_model("base").half()

# Or use INT8 (experimental)
model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)
```

## Use Cases

### 1. Meeting transcription

```python
def transcribe_meeting(audio_file):
    """Transcribe a complete meeting"""
    model = whisper.load_model("base")
    
    # Configure for English
    result = model.transcribe(
        audio_file,
        language="en",
        task="transcribe",
        verbose=True
    )
    
    # Save with timestamps
    with open("transcription.txt", "w", encoding="utf-8") as f:
        for segment in result["segments"]:
            start = segment["start"]
            end = segment["end"]
            text = segment["text"]
            f.write(f"[{start:.2f}s - {end:.2f}s] {text}\n")
    
    return result["text"]
```

### 2. Automatic subtitles

```python
def generate_subtitles(video_file):
    """Generate subtitles for a video"""
    model = whisper.load_model("base")
    
    result = model.transcribe(
        video_file,
        language="en",
        task="transcribe",
        verbose=True
    )
    
    # Generate SRT file
    with open("subtitles.srt", "w", encoding="utf-8") as f:
        for i, segment in enumerate(result["segments"], 1):
            start = format_timestamp(segment["start"])
            end = format_timestamp(segment["end"])
            text = segment["text"].strip()
            
            f.write(f"{i}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")

def format_timestamp(seconds):
    """Convert seconds to SRT format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millisecs = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"
```

## Performance

### Jetson Orin Benchmarks

| Model | Device | Transcription Time | Memory |
|-------|--------|-------------------|--------|
| base  | Orin Nano   | 2.3x real-time    | 1.2GB  |
| small | Orin NX     | 1.8x real-time    | 2.1GB  |
| base  | Orin AGX    | 1.2x real-time    | 1.2GB  |

### Optimization tips

1. **Use base model** for most use cases
2. **Reduce sampling rate** to 16kHz if possible
3. **Process in batches** for long files
4. **Use TensorRT** for maximum speed

## Troubleshooting

### Error: "CUDA out of memory"

```python
# Reduce batch size
model.transcribe(audio_file, batch_size=1)

# Or use CPU
model.transcribe(audio_file, fp16=False)
```

### Error: "No module named 'whisper'"

```bash
# Verify virtual environment is activated
source whisper_env/bin/activate

# Reinstall whisper
pip install --force-reinstall openai-whisper
```

### Audio not detected

```python
# Verify audio format
import librosa
audio, sr = librosa.load("audio.mp3", sr=16000)
```

## Next Steps

- [VoiceCraft Tutorial](/tutorials/voicecraft-setup) - Voice synthesis
- [Model Optimization](/tutorials/llama-3-2-optimization) - Advanced techniques
- [Audio Models Comparison](/posts/audio-models-comparison) - Complete analysis

## Additional Resources

- [Official Whisper Documentation](https://github.com/openai/whisper)
- [NVIDIA Developer Forums](https://forums.developer.nvidia.com/)
- [Examples Repository](https://github.com/nvidia/jetson-ai-lab)

---

Have any questions or need help? Join our community on the NVIDIA developer forums! 