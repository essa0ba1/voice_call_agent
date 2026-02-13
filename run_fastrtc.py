from onnx_llm import ONNXQwenLLM
from piper_onnx import Piper
import re
import numpy as np
import asyncio
from typing import Generator, AsyncGenerator
from numpy.typing import NDArray
from fastrtc import (ReplyOnPause, Stream, get_stt_model)
import emoji
import logging

from config import LLM_PATH, PIPER_ONNX_PATH, PIPER_CONFIG_PATH



logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

class PiperTTSModel:
    def __init__(self, model_path: str, config_path: str):
        # We assume piper_onnx is the library you are using
        from piper_onnx import Piper
        self.model = Piper(model_path, config_path)
        self.sample_rate = 22050
        # Piper models usually have a fixed sample rate (e.g., 22050)
    async def stream_tts(
        self, text: str
    ) -> AsyncGenerator[tuple[int, NDArray[np.int16]], None]:
        # Split text into sentences for "streaming" effect
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())

        for sentence in sentences:
            if not sentence.strip():
                continue
            
            # Piper's synthesize returns an iterator of raw audio bytes
            # Note: Depending on your specific wrapper, this might be 
            # self.model.synthesize_stream_raw(sentence) or similar.
            audio_array , _  = self.model.create(sentence,length_scale=1.2)
            
            # Convert the bytes to a numpy array (int16 is standard for Piper)
            #audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
            
            yield self.sample_rate, audio_array

    def stream_tts_sync(
        self, text: str
    ) -> Generator[tuple[int, NDArray[np.int16]], None, None]:
        """Synchronous wrapper for the async generator."""
        loop = asyncio.new_event_loop()
        iterator = self.stream_tts(text).__aiter__()
        while True:
            try:
                yield loop.run_until_complete(iterator.__anext__())
            except StopAsyncIteration:
                break
            finally:
                # Optional: clean up loop if needed, though usually handled by garbage collection
                pass

    def tts(self, text: str) -> tuple[int, NDArray[np.int16]]:
        """Non-streaming version."""
        audio_bytes , _ = self.model.create(text)
        return self.sample_rate , np.frombuffer(audio_bytes, dtype=np.int16)

# Initialize the ONNX Qwen LLM
llm = ONNXQwenLLM(model_path=LLM_PATH, enable_thinking=False)

stt_model = get_stt_model()
tts_model = PiperTTSModel(PIPER_ONNX_PATH, PIPER_CONFIG_PATH)

def echo(audio):
    
    prompt = stt_model.stt(audio)
    logging.info(f"Transcribed text: {prompt}")
    response = llm._call(prompt)
    response = emoji.replace_emoji(response, replace="")  # Convert emoji aliases to actual emojis
    logging.info(f"LLM response: {response}")
    for audio_chunk in tts_model.stream_tts_sync(response):

        yield audio_chunk

stream = Stream(ReplyOnPause(echo), modality="audio", mode="send-receive")
stream.ui.launch()
