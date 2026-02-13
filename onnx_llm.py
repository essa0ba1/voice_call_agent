import os

from typing import Any, Optional, List, Dict, Iterator, ClassVar
from jinja2 import Template
import onnxruntime_genai as og
from langchain_core.language_models.llms import LLM

class ONNXQwenLLM(LLM):
    """
    LangChain-compatible wrapper for ONNXRuntime Qwen model.
    Optimized for Agents with Stop Sequence support and Persona management.
    """

    # Pydantic fields
    model_path: str
    model: Any = None
    tokenizer: Any = None
    tokenizer_stream: Any = None

    # Pydantic config
    model_config = {
        "extra": "allow"
    }

    def __init__(self, enable_thinking=True, **kwargs):
        super().__init__(**kwargs)
        # Initialize ONNXRuntime GenAI
        self.model = og.Model(self.model_path)
        self.tokenizer = og.Tokenizer(self.model)
        self.tokenizer_stream = self.tokenizer.create_stream()
        self.enable_thinking = enable_thinking

    @property
    def _llm_type(self) -> str:
        return "onnx-qwen"

    # Default personality (can be overridden if using an Agent)
    DEFAULT_SYSTEM: ClassVar[str] = (
        "You are a helpful assistant. Answer the user's questions concisely and accurately. If you don't know the answer, say you don't know. Always be polite and professional and do not answer with imojis."
        
    )

    def _format_messages(self, messages: List[Dict[str, str]]) -> str:
        """Render conversation using the local Jinja chat template."""
        jinja_path = os.path.join(self.model_path, "chat_template.jinja")
        if not os.path.exists(jinja_path):
            # Fallback if template is missing: basic ChatML
            prompt = ""
            for msg in messages:
                prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
            prompt += "<|im_start|>assistant\n"
            return prompt

        with open(jinja_path, "r", encoding="utf-8") as f:
            template_str = f.read()
        return Template(template_str).render(messages=messages,
        add_generation_prompt=True,enable_thinking =self.enable_thinking,  tools=[])

    def _make_params(self, stop: Optional[List[str]] = None) -> Any:
        """Configures generation parameters."""
        params = og.GeneratorParams(self.model)
        params.set_search_options(
            do_sample=True,
            max_length=2048,
            top_p=0.95,
            top_k=20,
            
            temperature=0.6,
            repetition_penalty=1.1 # Slight penalty helps prevent loops
        )
        return params

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        """
        Generate full response. 
        If 'stop' is provided, it interrupts generation to allow Agent tool execution.
        """
        # If the prompt looks like a raw string (no ChatML tags), wrap it in our persona
        if "<|im_start|>" not in prompt:
            rendered = self._format_messages([
                {"role": "system", "content": self.DEFAULT_SYSTEM},
                {"role": "user", "content": prompt}
            ])
        else:
            rendered = prompt

        input_ids = self.tokenizer.encode(rendered)
        generator = og.Generator(self.model, self._make_params())
        generator.append_tokens(input_ids)

        full_text = ""
        while not generator.is_done():
            generator.generate_next_token()
            # Decode the last generated token
            new_token = self.tokenizer_stream.decode(generator.get_next_tokens()[0])
            full_text += new_token
            
            # --- Stop Sequence Logic ---
            if stop:
                for s in stop:
                    if s in full_text:
                        # Return text up until the stop word (e.g., "Observation:")
                        return full_text[:full_text.find(s)]

        return full_text

    def stream(self, prompt: str, stop: Optional[List[str]] = None) -> Iterator[str]:
        """Token-by-token streaming version."""
        rendered = self._format_messages([
            {"role": "system", "content": self.DEFAULT_SYSTEM},
            {"role": "user", "content": prompt}
        ])
        input_ids = self.tokenizer.encode(rendered)
        generator = og.Generator(self.model, self._make_params())
        generator.append_tokens(input_ids)

        accumulated = ""
        while not generator.is_done():
            generator.generate_next_token()
            token = self.tokenizer_stream.decode(generator.get_next_tokens()[0])
            accumulated += token
            
            # Check for stop sequences in stream
            if stop and any(s in accumulated for s in stop):
                break
                
            yield token