"""
Model path configuration.
Paths can be set via environment variables; otherwise defaults are used.

Environment variables:
  LLM_PATH           – Directory containing Qwen ONNX model (model.onnx, tokenizer, etc.)
  PIPER_ONNX_PATH    – Path to Piper .onnx file
  PIPER_CONFIG_PATH  – Path to Piper .onnx.json file (default: PIPER_ONNX_PATH with .onnx → .onnx.json)
"""
import os

# LLM (ONNX Qwen) – directory containing model.onnx, tokenizer, chat_template.jinja
LLM_PATH = os.environ.get("LLM_PATH", "qwen_0.6b_4bit")

# Piper TTS
PIPER_ONNX_PATH = os.environ.get("PIPER_ONNX_PATH", "piper_onnx/en_US-joe-medium.onnx")
if "PIPER_CONFIG_PATH" in os.environ:
    PIPER_CONFIG_PATH = os.environ["PIPER_CONFIG_PATH"]
else:
    # Default: same base path with .onnx.json (e.g. voice.onnx → voice.onnx.json)
    base, _ = os.path.splitext(PIPER_ONNX_PATH)
    PIPER_CONFIG_PATH = base + ".onnx.json"
