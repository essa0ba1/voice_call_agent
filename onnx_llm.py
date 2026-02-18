import os
from typing import Any, Optional, List, Dict, Iterator, Union
from jinja2 import Template
import onnxruntime_genai as og
from langchain_core.language_models.llms import LLM
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage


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
    system_prompt: str = "You are a helpful assistant. Answer the user's questions concisely and accurately. If you don't know the answer, say you don't know. Always be polite and professional and do not answer with imojis."
    do_sample: bool = True
    max_length : int = 2048
    top_k: int = 20
    top_p: float = 0.95
    temperature: float = 0.6
    repetition_penalty: float = 1.1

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

    def _messages_to_dicts(self, messages: List[Any]) -> List[Dict[str, str]]:
        """Convert LangChain message list (from memory/prompt) to list of role/content dicts."""
        out = []
        for m in messages:
            if isinstance(m, dict) and "role" in m and "content" in m:
                out.append(m)
            elif isinstance(m, BaseMessage):
                role = "user"
                if isinstance(m, HumanMessage):
                    role = "user"
                elif isinstance(m, AIMessage):
                    role = "assistant"
                elif isinstance(m, SystemMessage):
                    role = "system"
                else:
                    role = getattr(m, "type", "user")
                    if role == "human":
                        role = "user"
                content = getattr(m, "content", "") or ""
                out.append({"role": role, "content": content})
            else:
                out.append({"role": "user", "content": str(m)})
        return out

    def _prompt_to_rendered(self, prompt: Union[str, List[Any]], stop: Optional[List[str]] = None) -> str:
        """Turn either a string prompt or a list of messages (e.g. from memory) into a single rendered string."""
        if isinstance(prompt, list) and len(prompt) > 0:
            messages = self._messages_to_dicts(prompt)
            # Ensure system prompt is first when using conversation memory
            if messages and messages[0].get("role") != "system":
                messages.insert(0, {"role": "system", "content": self.system_prompt})
            return self._format_messages(messages)
        if isinstance(prompt, str) and "<|im_start|>" not in prompt:
            return self._format_messages([
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ])
        return prompt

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
            do_sample=self.do_sample,
            max_length=self.max_length,
            top_p=self.top_p,
            top_k=self.top_k,
            
            temperature=self.temperature,
            repetition_penalty=self.repetition_penalty# Slight penalty helps prevent loops
        )
        return params

    def _call(self, prompt: Union[str, List[Any]], stop: Optional[List[str]] = None, **kwargs: Any) -> str:
        """
        Generate full response.
        Accepts a string or a list of messages (e.g. from ChatPromptTemplate + memory).
        If 'stop' is provided, it interrupts generation to allow Agent tool execution.
        """
        rendered = self._prompt_to_rendered(prompt, stop)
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

    def stream(self, prompt: Union[str, List[Any]], stop: Optional[List[str]] = None, **kwargs: Any) -> Iterator[str]:
        """Token-by-token streaming. Accepts a string or a list of messages (e.g. from memory + prompt)."""
        rendered = self._prompt_to_rendered(prompt, stop)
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