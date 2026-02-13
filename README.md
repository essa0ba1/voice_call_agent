# Voice Call Agent

A **real-time voice assistant** that runs entirely on local ONNX models. Speak into your microphone, get transcribed with speech-to-text, receive a response from a local Qwen LLM, and hear the reply via Piper text-to-speech—all in a single streaming pipeline with a simple UI.

## Features

- **End-to-end voice pipeline**: Microphone → STT → LLM → TTS → speakers
- **Fully local**: ONNX Runtime GenAI (Qwen), Piper ONNX TTS, and FastRTC STT—no cloud APIs required
- **Streaming TTS**: Sentence-by-sentence synthesis for lower perceived latency
- **LangChain-compatible LLM**: `ONNXQwenLLM` wrapper with stop sequences and system prompt support
- **Simple UI**: FastRTC `Stream` for push-to-talk or continuous audio

## Architecture

```
[Microphone] → STT (FastRTC) → [Text]
                                    → LLM (ONNX Qwen) → [Response text]
                                    → TTS (Piper ONNX) → [Audio chunks] → [Speakers]
```

- **STT**: `fastrtc.get_stt_model()` for speech-to-text
- **LLM**: `onnx_llm.ONNXQwenLLM` — Qwen 0.6B 4-bit via ONNX Runtime GenAI
- **TTS**: `PiperTTSModel` — Piper ONNX (e.g. `en_US-joe-medium`) with streaming

## Prerequisites

- **Python 3.10+**
- **Microphone** and **speakers/headphones**
- Sufficient RAM/VRAM for the Qwen model (roughly 1–2 GB depending on quantization)

## Installation

1. **Clone or download** this repository.

2. **Create a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   # or:  .venv\Scripts\activate   # Windows
   ```

3. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

4. **Models** (must be present before running):

   - **Qwen LLM**: Place the ONNX Qwen model (e.g. `qwen_0.6b_4bit`) so that the path points to the folder containing `model.onnx`, tokenizer files, and `chat_template.jinja`. You can export or download compatible ONNX Qwen models from [ONNX Model Zoo](https://github.com/microsoft/onnxruntime-genai/blob/main/docs/models.md) or similar sources.
   - **Piper TTS**: The repo includes `piper_onnx/en_US-joe-medium.onnx` and its JSON config. To use another voice, set `PIPER_ONNX_PATH` (and optionally `PIPER_CONFIG_PATH`) as described in **Configuration** below.

## Usage

From the project root (with the virtual environment activated):

```bash
python run_fastrtc.py
```

- The FastRTC UI will launch. Use your microphone to speak; the agent will transcribe, run the query through the LLM, and play back the response with TTS.
- Model paths and behavior can be changed via environment variables or by editing `config.py` (see **Configuration**).

## Project Structure

```
voice_call_agent/
├── README.md
├── requirements.txt
├── config.py           # Model path configuration (env: LLM_PATH, PIPER_ONNX_PATH, PIPER_CONFIG_PATH)
├── run_fastrtc.py      # Entry point: STT → LLM → TTS pipeline and FastRTC Stream UI
├── onnx_llm.py         # ONNXQwenLLM: LangChain-style wrapper for ONNX Runtime GenAI Qwen
├── piper_onnx/         # Piper ONNX TTS models (e.g. en_US-joe-medium)
├── qwen_0.6b_4bit/    # ONNX Qwen LLM (model.onnx, tokenizer, chat_template.jinja)
└── llm_play.ipynb     # Optional notebook for experimenting with the LLM
```

## Configuration

Model paths are configurable via **environment variables** (or by editing `config.py`):

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PATH` | Directory containing Qwen ONNX model (`model.onnx`, tokenizer, `chat_template.jinja`) | `qwen_0.6b_4bit` |
| `PIPER_ONNX_PATH` | Path to Piper `.onnx` file | `piper_onnx/en_US-joe-medium.onnx` |
| `PIPER_CONFIG_PATH` | Path to Piper `.onnx.json` file | Derived from `PIPER_ONNX_PATH` (same base + `.onnx.json`) |

Example (bash):

```bash
export LLM_PATH=/path/to/qwen_0.6b_4bit
export PIPER_ONNX_PATH=/path/to/piper_onnx/en_US-ljspeech-high.onnx
python run_fastrtc.py
```

- **System prompt / behavior**: Edit `DEFAULT_SYSTEM` in `onnx_llm.py` or the logic that builds the prompt passed to `llm._call()`.

## License

See the repository or author for license terms. Model weights (Qwen, Piper) may have their own licenses; ensure compliance when distributing or commercializing.
