"""Docstring Task: predict repeated argument name in Python-style docstring.

Based on Heimersheim & Janiak (2023). The model sees a function definition
with arguments, followed by a docstring that repeats argument names:

    def f(arg1, arg2, arg3):
        '''arg1: ...\narg2: ...\narg3

The metric is the logit of the correct next argument name token at
the final prediction position.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import numpy as np
import torch

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer

from .base import Task, TaskPrompt

ARG_NAMES = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "theta",
    "data",
    "value",
    "count",
    "size",
    "name",
    "text",
    "index",
    "total",
    "score",
    "weight",
    "ratio",
    "depth",
    "width",
    "height",
    "length",
    "speed",
    "angle",
    "scale",
    "start",
    "limit",
    "steps",
    "rate",
    "level",
    "batch",
]

DESCRIPTIONS = [
    "the input",
    "a parameter",
    "the value",
    "an integer",
    "a float",
    "the result",
    "the output",
    "a number",
    "the count",
    "a string",
]


class DocstringTask(Task):
    """Predict repeated argument name in docstring context."""

    def __init__(
        self,
        model: HookedTransformer,
        tokenizer,
        n_prompts: int = 100,
        seed: int = 0,
        n_args: int = 4,
    ) -> None:
        super().__init__(model, tokenizer, n_prompts, seed)
        self.n_args = n_args

    def _make_prompt_text(self, args: List[str], descs: List[str]) -> str:
        header = "def func(" + ", ".join(args) + "):\n    '''"
        doc_lines = []
        for i in range(len(args) - 1):
            doc_lines.append(f"{args[i]}: {descs[i]}")
        text = header + "\n    ".join(doc_lines) + "\n    "
        return text

    def generate_prompts(self) -> List[TaskPrompt]:
        rng = np.random.default_rng(self.seed)
        prompts: List[TaskPrompt] = []

        for _ in range(self.n_prompts):
            chosen_args = rng.choice(ARG_NAMES, size=self.n_args, replace=False).tolist()
            chosen_descs = rng.choice(DESCRIPTIONS, size=self.n_args, replace=False).tolist()

            text = self._make_prompt_text(chosen_args, chosen_descs)
            target_arg = chosen_args[-1]

            clean_tokens = self.tokenizer.encode(text, return_tensors="pt").squeeze(0)
            target_token_id = self.tokenizer.encode(" " + target_arg, add_special_tokens=False)[0]

            corrupt_args = chosen_args.copy()
            wrong_arg = rng.choice([a for a in ARG_NAMES if a not in chosen_args])
            corrupt_args[-1] = wrong_arg
            corrupt_text = self._make_prompt_text(corrupt_args, chosen_descs)
            corrupt_tokens = self.tokenizer.encode(corrupt_text, return_tensors="pt").squeeze(0)
            wrong_token_id = self.tokenizer.encode(" " + wrong_arg, add_special_tokens=False)[0]

            prompts.append(
                TaskPrompt(
                    clean_tokens=clean_tokens,
                    corrupt_tokens=corrupt_tokens,
                    answer_pos=-1,
                    correct_token=int(target_token_id),
                    wrong_token=int(wrong_token_id),
                )
            )

        return prompts

    def metric(self, logits: torch.Tensor, prompt: TaskPrompt) -> float:
        return (
            logits[0, prompt.answer_pos, prompt.correct_token].item()
            - logits[0, prompt.answer_pos, prompt.wrong_token].item()
        )
