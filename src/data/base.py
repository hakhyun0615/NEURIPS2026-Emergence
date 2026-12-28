"""Task 공통 interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer


@dataclass
class TaskPrompt:
    """A single task prompt with all necessary metadata."""

    clean_tokens: torch.Tensor  # tokenized clean input
    corrupt_tokens: torch.Tensor  # tokenized corrupted input (for mean computation)
    answer_pos: int  # position to evaluate (default: -1 = last)
    correct_token: int  # correct answer token id
    wrong_token: int  # wrong answer token id (for logit diff)


class Task(ABC):
    """Base class for all tasks."""

    def __init__(
        self,
        model: HookedTransformer,
        tokenizer,
        n_prompts: int = 100,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.n_prompts = n_prompts
        self.seed = seed

    @abstractmethod
    def generate_prompts(self) -> List[TaskPrompt]:
        """Generate M task prompts."""

    @abstractmethod
    def metric(self, logits: torch.Tensor, prompt: TaskPrompt) -> float:
        """Compute task metric for a single prompt."""

    def set_prompt_idx(self, idx: int) -> None:
        """Called before metric() to set per-prompt state. Override in subclasses."""

    def measure_performance(self, prompts: List[TaskPrompt]) -> float:
        """Average task metric across prompts."""
        total = 0.0
        for i, prompt in enumerate(prompts):
            self.set_prompt_idx(i)
            with torch.no_grad():
                logits = self.model(prompt.clean_tokens.unsqueeze(0))
            total += self.metric(logits, prompt)
        return total / len(prompts)
