"""Factual Recall Task."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

from .base import Task, TaskPrompt

FACTS: List[Tuple[str, str]] = [
    ("The Eiffel Tower is in the city of", " Paris"),
    ("The capital of Japan is", " Tokyo"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("The Great Wall is located in", " China"),
    ("The author of Hamlet is William", " Shakespeare"),
    ("The tallest mountain in the world is Mount", " Everest"),
    ("The largest ocean on Earth is the", " Pacific"),
    ("The capital of France is", " Paris"),
    ("The smallest prime number is", " 2"),
    ("The Amazon River flows through", " Brazil"),
    ("The Statue of Liberty is in New", " York"),
    ("The longest river in Africa is the", " Nile"),
    ("The capital of Germany is", " Berlin"),
    ("The Great Barrier Reef is in", " Australia"),
    ("Barack Obama was the 44th", " president"),
    ("The chemical symbol for gold is", " Au"),
    ("Neil Armstrong was the first person on the", " Moon"),
    ("The currency of Japan is the", " yen"),
    ("The boiling point of water is 100 degrees", " Celsius"),
    ("Water freezes at zero degrees", " Celsius"),
]


class FactualRecallTask(Task):
    def generate_prompts(self) -> List[TaskPrompt]:
        rng = np.random.default_rng(self.seed)

        valid: List[Tuple[str, int]] = []
        for text, answer in FACTS:
            tok = self.tokenizer.encode(answer, add_special_tokens=False)
            if len(tok) == 1:
                valid.append((text, tok[0]))

        if len(valid) < 3:
            raise ValueError("Not enough single-token factual answers")

        prompts: List[TaskPrompt] = []
        for _ in range(self.n_prompts):
            text, token_id = valid[rng.integers(len(valid))]
            tokens = self.tokenizer.encode(text, return_tensors="pt")[0]

            prompts.append(
                TaskPrompt(
                    clean_tokens=tokens,
                    corrupt_tokens=tokens.clone(),
                    answer_pos=-1,
                    correct_token=token_id,
                    wrong_token=-1,
                )
            )

        return prompts

    def metric(self, logits: torch.Tensor, prompt: TaskPrompt) -> float:
        return logits[0, prompt.answer_pos, prompt.correct_token].item()
