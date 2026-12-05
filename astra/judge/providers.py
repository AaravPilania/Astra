"""LLM provider adapters for the judge."""

from abc import ABC, abstractmethod
from typing import Optional

from astra.models import InferenceProvider


class LLMProvider(ABC):
    """Abstract LLM provider interface."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        """Generate a response from the LLM."""
        pass


class OllamaProvider(LLMProvider):
    """Ollama provider for local models."""

    def __init__(self, model: str):
        self.model = model
        try:
            import ollama

            self.client = ollama
        except ImportError:
            raise ImportError(
                "ollama package not installed. Install with: pip install ollama"
            )

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        """Generate using Ollama."""
        response = self.client.generate(
            model=self.model,
            prompt=prompt,
            options={
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        )
        return response["response"]


class HuggingFaceProvider(LLMProvider):
    """HuggingFace transformers provider."""

    def __init__(self, model: str):
        self.model_name = model
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            self.tokenizer = AutoTokenizer.from_pretrained(model)
            self.model = AutoModelForCausalLM.from_pretrained(
                model,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            raise ImportError(
                "transformers not installed. Install with: pip install transformers torch"
            )

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        """Generate using HuggingFace."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=max(temperature, 0.01),
            do_sample=temperature > 0,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = response[len(prompt) :].strip()
        return response


class OpenAIProvider(LLMProvider):
    """OpenAI API provider (optional)."""

    def __init__(self, model: str, api_key: Optional[str] = None):
        self.model = model
        try:
            import openai

            self.client = openai.OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("openai package not installed. Install with: pip install openai")

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        """Generate using OpenAI."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content


def get_llm_provider(provider: InferenceProvider, model: str) -> LLMProvider:
    """Factory function to get the appropriate LLM provider."""
    if provider == InferenceProvider.OLLAMA:
        return OllamaProvider(model)
    elif provider == InferenceProvider.HUGGINGFACE:
        return HuggingFaceProvider(model)
    elif provider == InferenceProvider.OPENAI:
        return OpenAIProvider(model)
    else:
        raise ValueError(f"Unsupported provider: {provider}")
