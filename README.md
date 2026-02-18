# Voice Call Agent

A **real-time voice assistant** that runs entirely on local ONNX models. Speak into your microphone, get transcribed with speech-to-text, receive a response from a local Qwen LLM, and hear the reply via Piper text-to-speech—all in a single streaming pipeline with conversation memory and a simple UI.

## Features

- **End-to-end voice pipeline**: Microphone → STT → LLM → TTS → speakers
- **Fully local**: ONNX Runtime GenAI (Qwen), Piper ONNX TTS, and FastRTC STT—no cloud APIs required
- **Conversation memory**: LangChain `ConversationBufferMemory` + `ChatPromptTemplate`; the LLM receives full history (user/assistant turns) so it can follow context across utterances
- **Streaming TTS**: Sentence-by-sentence synthesis for lower perceived latency
- **LangChain-compatible LLM**: `ONNXQwenLLM` accepts both a **string** prompt and a **list of messages** (e.g. from memory), with stop sequences and configurable system prompt
- **Simple UI**: FastRTC `Stream` for push-to-talk or continuous audio

## Architecture

```
[Microphone] → STT (FastRTC) → [Text]
                                    → [History + new input] → LLM (ONNX Qwen) → [Response text]
                                    → TTS (Piper ONNX) → [Audio chunks] → [Speakers]
```

- **STT**: `fastrtc.get_stt_model()` for speech-to-text
- **LLM**: `onnx_llm.ONNXQwenLLM` — Qwen via ONNX Runtime GenAI. Supports:
  - **String input**: single user message (optionally wrapped with system prompt)
  - **Message list**: full conversation from `ChatPromptTemplate.format_messages(history=..., input=...)`; the model sees system prompt + prior turns + current user input
- **TTS**: Piper ONNX (e.g. `en_US-joe-medium`) with streaming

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

   - **Qwen LLM**: Place the ONNX Qwen model (e.g. `qwen_0.6b_4bit`) so that the path in `config.json` points to the folder containing `model.onnx`, tokenizer files, and `chat_template.jinja`. You can export or download compatible ONNX Qwen models from [ONNX Model Zoo](https://github.com/microsoft/onnxruntime-genai/blob/main/docs/models.md) or similar sources.
   - **Piper TTS**: The repo includes `piper_onnx/en_US-joe-medium.onnx` and its JSON config. To use another voice, set the Piper paths in `config.json` (see **Configuration**).

## Usage

From the project root (with the virtual environment activated):

```bash
python run_fastrtc.py
```

- The FastRTC UI will launch. Use your microphone to speak; the agent will transcribe, send **history + current input** to the LLM (so it remembers the conversation), and play back the response with TTS.

## Project Structure

```
voice_call_agent/
├── README.md
├── requirements.txt
├── config.json         # Model paths and system prompt (see Configuration)
├── config.py           # Loads config.json into LLM_PATH, PIPER_*, SYSTEM_PROMPT
├── run_fastrtc.py      # Entry point: STT → memory + prompt → LLM → TTS pipeline and FastRTC Stream UI
├── onnx_llm.py         # ONNXQwenLLM: LangChain LLM wrapper; accepts str or list of messages (memory-friendly)
├── piper_onnx/         # Piper ONNX TTS models (e.g. en_US-joe-medium)
├── qwen_0.6b_4bit/     # ONNX Qwen LLM (model.onnx, tokenizer, chat_template.jinja)
└── llm_play.ipynb      # Optional notebook for experimenting with the LLM
```

## Configuration

Settings are read from **`config.json`** in the project root. `config.py` loads them for use in `run_fastrtc.py` and the LLM.

| Key | Description | Example |
|-----|-------------|---------|
| `llm_path` | Directory containing Qwen ONNX model (`model.onnx`, tokenizer, `chat_template.jinja`) | `qwen_0.6b_4bit` |
| `piper_onnx_path` | Path to Piper `.onnx` file | `piper_onnx/en_US-joe-medium.onnx` |
| `piper_config_path` | Path to Piper `.onnx.json` config | `piper_onnx/en_US-joe-medium.onnx.json` |
| `system_prompt` | Default persona/instructions for the voice assistant | Short, clear, speech-friendly text |

Example `config.json`:

```json
{
  "llm_path": "qwen_0.6b_4bit",
  "piper_onnx_path": "piper_onnx/en_US-joe-medium.onnx",
  "piper_config_path": "piper_onnx/en_US-joe-medium.onnx.json",
  "system_prompt": "You are a helpful, concise, intelligent voice assistant. Give short, clear answers suitable for speech output. Avoid emojis and markdown symbols."
}
```

- **System prompt / behavior**: Edit `system_prompt` in `config.json`, or pass `system_prompt=...` when creating `ONNXQwenLLM` in code. When using conversation memory, the LLM automatically prepends this system message if the first message in the list is not already a system message.

## License

See the repository or author for license terms. Model weights (Qwen, Piper) may have their own licenses; ensure compliance when distributing or commercializing.
