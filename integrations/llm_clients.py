"""Unified LLM client factory for Claude, GPT-5, DeepSeek, and Qwen.

Provides consistent interface for all models with standardized error handling,
retry logic, and cost tracking.
"""

import os
import time
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import json
import logging

try:
    from anthropic import Anthropic
except ImportError:
    Anthropic = None

try:
    import openai
except ImportError:
    openai = None

try:
    import requests
except ImportError:
    requests = None


logger = logging.getLogger(__name__)


class ModelProvider(Enum):
    """Supported LLM providers."""
    CLAUDE = "claude"
    GPT = "gpt"
    DEEPSEEK = "deepseek"
    QWEN = "qwen"


@dataclass
class ModelConfig:
    """Configuration for an LLM model."""
    provider: ModelProvider
    model_name: str
    api_key: Optional[str] = None
    api_endpoint: Optional[str] = None
    max_retries: int = 3
    timeout: int = 60
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0


@dataclass
class LLMResponse:
    """Standardized LLM response."""
    content: str
    model: str
    usage: Dict[str, int]  # {"input_tokens": N, "output_tokens": M}
    cost: float
    latency: float  # seconds
    provider: ModelProvider


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.total_cost = 0.0
        self.total_tokens_input = 0
        self.total_tokens_output = 0

    @abstractmethod
    def invoke(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> LLMResponse:
        """Invoke the LLM with messages.

        Args:
            messages: List of {"role": "user"|"assistant"|"system", "content": str}
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum output tokens

        Returns:
            LLMResponse with standardized output
        """
        pass

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        pass

    def _calculate_cost(
        self, input_tokens: int, output_tokens: int
    ) -> float:
        """Calculate cost for a request."""
        input_cost = (input_tokens / 1000) * self.config.cost_per_1k_input
        output_cost = (output_tokens / 1000) * self.config.cost_per_1k_output
        return input_cost + output_cost

    def get_usage_stats(self) -> Dict[str, Any]:
        """Get cumulative usage statistics."""
        return {
            "total_cost": round(self.total_cost, 4),
            "total_input_tokens": self.total_tokens_input,
            "total_output_tokens": self.total_tokens_output,
            "total_tokens": self.total_tokens_input + self.total_tokens_output,
        }


class ClaudeClient(BaseLLMClient):
    """Anthropic Claude client."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        if Anthropic is None:
            raise ImportError("anthropic package required. Install: pip install anthropic")
        
        api_key = config.api_key or os.getenv("ANTHROPIC_API_KEY")
        self.client = Anthropic(api_key=api_key)
        self.model_id = config.model_name  # e.g., "claude-3-opus-20240229"

    def invoke(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> LLMResponse:
        """Invoke Claude API."""
        start_time = time.time()
        
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.messages.create(
                    model=self.model_id,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    messages=messages,
                )
                
                content = response.content[0].text
                usage = {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                }
                
                cost = self._calculate_cost(
                    usage["input_tokens"], usage["output_tokens"]
                )
                latency = time.time() - start_time
                
                # Update cumulative stats
                self.total_cost += cost
                self.total_tokens_input += usage["input_tokens"]
                self.total_tokens_output += usage["output_tokens"]
                
                return LLMResponse(
                    content=content,
                    model=self.model_id,
                    usage=usage,
                    cost=cost,
                    latency=latency,
                    provider=ModelProvider.CLAUDE,
                )
            except Exception as e:
                if attempt == self.config.max_retries - 1:
                    raise
                logger.warning(f"Claude API attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(2 ** attempt)  # Exponential backoff

    def count_tokens(self, text: str) -> int:
        """Count tokens using Claude's tokenizer."""
        # Approximate: ~4 chars per token for English
        return len(text) // 4


class GPTClient(BaseLLMClient):
    """OpenAI GPT-5 client."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        if openai is None:
            raise ImportError("openai package required. Install: pip install openai")
        
        api_key = config.api_key or os.getenv("OPENAI_API_KEY")
        self.client = openai.OpenAI(api_key=api_key)
        self.model_id = config.model_name  # e.g., "gpt-5"

    def invoke(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> LLMResponse:
        """Invoke OpenAI API."""
        start_time = time.time()
        
        for attempt in range(self.config.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                
                content = response.choices[0].message.content
                usage = {
                    "input_tokens": response.usage.prompt_tokens,
                    "output_tokens": response.usage.completion_tokens,
                }
                
                cost = self._calculate_cost(
                    usage["input_tokens"], usage["output_tokens"]
                )
                latency = time.time() - start_time
                
                self.total_cost += cost
                self.total_tokens_input += usage["input_tokens"]
                self.total_tokens_output += usage["output_tokens"]
                
                return LLMResponse(
                    content=content,
                    model=self.model_id,
                    usage=usage,
                    cost=cost,
                    latency=latency,
                    provider=ModelProvider.GPT,
                )
            except Exception as e:
                if attempt == self.config.max_retries - 1:
                    raise
                logger.warning(f"OpenAI API attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(2 ** attempt)

    def count_tokens(self, text: str) -> int:
        """Approximate token count for GPT."""
        # Approximate: ~1.3 tokens per word
        return len(text.split()) * 1.3


class DeepSeekClient(BaseLLMClient):
    """DeepSeek API client."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        if requests is None:
            raise ImportError("requests package required. Install: pip install requests")
        
        self.api_key = config.api_key or os.getenv("DEEPSEEK_API_KEY")
        self.api_endpoint = config.api_endpoint or "https://api.deepseek.com/v1"
        self.model_id = config.model_name  # e.g., "deepseek-chat"

    def invoke(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> LLMResponse:
        """Invoke DeepSeek API."""
        start_time = time.time()
        
        for attempt in range(self.config.max_retries):
            try:
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
                
                payload = {
                    "model": self.model_id,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                
                response = requests.post(
                    f"{self.api_endpoint}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.config.timeout,
                )
                response.raise_for_status()
                
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                
                usage = {
                    "input_tokens": data.get("usage", {}).get("prompt_tokens", 0),
                    "output_tokens": data.get("usage", {}).get("completion_tokens", 0),
                }
                
                cost = self._calculate_cost(
                    usage["input_tokens"], usage["output_tokens"]
                )
                latency = time.time() - start_time
                
                self.total_cost += cost
                self.total_tokens_input += usage["input_tokens"]
                self.total_tokens_output += usage["output_tokens"]
                
                return LLMResponse(
                    content=content,
                    model=self.model_id,
                    usage=usage,
                    cost=cost,
                    latency=latency,
                    provider=ModelProvider.DEEPSEEK,
                )
            except Exception as e:
                if attempt == self.config.max_retries - 1:
                    raise
                logger.warning(f"DeepSeek API attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(2 ** attempt)

    def count_tokens(self, text: str) -> int:
        """Approximate token count."""
        return len(text) // 4


class QwenClient(BaseLLMClient):
    """Alibaba Qwen API client."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        if requests is None:
            raise ImportError("requests package required. Install: pip install requests")
        
        self.api_key = config.api_key or os.getenv("QWEN_API_KEY")
        self.api_endpoint = config.api_endpoint or "https://dashscope.aliyuncs.com/api/v1"
        self.model_id = config.model_name  # e.g., "qwen-max"

    def invoke(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2000,
    ) -> LLMResponse:
        """Invoke Qwen API."""
        start_time = time.time()
        
        for attempt in range(self.config.max_retries):
            try:
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
                
                payload = {
                    "model": self.model_id,
                    "messages": messages,
                    "parameters": {
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                }
                
                response = requests.post(
                    f"{self.api_endpoint}/services/aigc/text-generation/generation",
                    json=payload,
                    headers=headers,
                    timeout=self.config.timeout,
                )
                response.raise_for_status()
                
                data = response.json()
                output = data.get("output", {})
                content = output.get("text", "")
                
                usage = {
                    "input_tokens": output.get("usage", {}).get("input_tokens", 0),
                    "output_tokens": output.get("usage", {}).get("output_tokens", 0),
                }
                
                cost = self._calculate_cost(
                    usage["input_tokens"], usage["output_tokens"]
                )
                latency = time.time() - start_time
                
                self.total_cost += cost
                self.total_tokens_input += usage["input_tokens"]
                self.total_tokens_output += usage["output_tokens"]
                
                return LLMResponse(
                    content=content,
                    model=self.model_id,
                    usage=usage,
                    cost=cost,
                    latency=latency,
                    provider=ModelProvider.QWEN,
                )
            except Exception as e:
                if attempt == self.config.max_retries - 1:
                    raise
                logger.warning(f"Qwen API attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(2 ** attempt)

    def count_tokens(self, text: str) -> int:
        """Approximate token count for Chinese text."""
        # For Chinese, ~1 token per character
        return len(text)


class LLMClientFactory:
    """Factory for creating and managing LLM clients."""

    # Default cost per 1K tokens (updated: check latest pricing)
    DEFAULT_COSTS = {
        ModelProvider.CLAUDE: {"input": 0.003, "output": 0.015},      # Opus pricing
        ModelProvider.GPT: {"input": 0.03, "output": 0.06},           # GPT-4 pricing
        ModelProvider.DEEPSEEK: {"input": 0.0001, "output": 0.0003},  # DeepSeek budget pricing
        ModelProvider.QWEN: {"input": 0.0008, "output": 0.002},       # Qwen pricing
    }

    @staticmethod
    def create_client(config: ModelConfig) -> BaseLLMClient:
        """Factory method to create appropriate client.

        Args:
            config: ModelConfig with provider and model name

        Returns:
            Appropriate LLMClient instance

        Raises:
            ValueError: If provider not supported
        """
        if config.provider == ModelProvider.CLAUDE:
            return ClaudeClient(config)
        elif config.provider == ModelProvider.GPT:
            return GPTClient(config)
        elif config.provider == ModelProvider.DEEPSEEK:
            return DeepSeekClient(config)
        elif config.provider == ModelProvider.QWEN:
            return QwenClient(config)
        else:
            raise ValueError(f"Unsupported provider: {config.provider}")

    @staticmethod
    def create_default_clients() -> Dict[str, BaseLLMClient]:
        """Create clients for all providers with default config.

        Returns:
            Dict mapping model names to clients
        """
        clients = {}
        
        # Claude Opus
        claude_config = ModelConfig(
            provider=ModelProvider.CLAUDE,
            model_name="claude-3-opus-20240229",
            cost_per_1k_input=0.015,
            cost_per_1k_output=0.075,
        )
        clients["claude-opus"] = LLMClientFactory.create_client(claude_config)
        
        # GPT-5 (placeholder, update when available)
        gpt_config = ModelConfig(
            provider=ModelProvider.GPT,
            model_name="gpt-4-turbo",  # Use latest available
            cost_per_1k_input=0.03,
            cost_per_1k_output=0.06,
        )
        clients["gpt-5"] = LLMClientFactory.create_client(gpt_config)
        
        # DeepSeek
        deepseek_config = ModelConfig(
            provider=ModelProvider.DEEPSEEK,
            model_name="deepseek-chat",
            cost_per_1k_input=0.0001,
            cost_per_1k_output=0.0003,
        )
        clients["deepseek"] = LLMClientFactory.create_client(deepseek_config)
        
        # Qwen
        qwen_config = ModelConfig(
            provider=ModelProvider.QWEN,
            model_name="qwen-max",
            cost_per_1k_input=0.0008,
            cost_per_1k_output=0.002,
        )
        clients["qwen"] = LLMClientFactory.create_client(qwen_config)
        
        return clients
