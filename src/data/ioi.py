"""IOI Task: Indirect Object Identification."""

from __future__ import annotations

from typing import List

import numpy as np
import torch

from .base import Task, TaskPrompt

NAMES = [
    "Mary",
    "John",
    "Alice",
    "Bob",
    "Tom",
    "Jane",
    "Emma",
    "James",
    "Lisa",
    "Mark",
    "Sarah",
    "David",
    "Anna",
    "Paul",
    "Kate",
    "Mike",
    "Lucy",
    "Jack",
    "Amy",
    "Chris",
]

TEMPLATES = [
    "When {A} and {B} went to the {place}, {B} gave a {object} to",
    "When {A} and {B} were at the {place}, {B} handed a {object} to",
    "After {A} and {B} arrived at the {place}, {B} passed a {object} to",
    "While {A} and {B} were in the {place}, {B} offered a {object} to",
    "{A} and {B} went to the {place}. {B} gave a {object} to",
]

PLACES = ["store", "park", "school", "library", "market"]
OBJECTS = ["drink", "book", "toy", "ball", "gift"]


class IOITask(Task):
    def _is_single_token(self, text: str) -> bool:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return len(tokens) == 1

    def generate_prompts(self) -> List[TaskPrompt]:
        rng = np.random.default_rng(self.seed)

        valid_names = [n for n in NAMES if self._is_single_token(" " + n)]
        if len(valid_names) < 4:
            raise ValueError("Not enough single-token names for this model")

        prompts: List[TaskPrompt] = []
        attempts = 0
        while len(prompts) < self.n_prompts and attempts < self.n_prompts * 10:
            attempts += 1
            a, b = rng.choice(valid_names, size=2, replace=False)
            template = rng.choice(TEMPLATES)
            place = rng.choice(PLACES)
            obj = rng.choice(OBJECTS)

            clean_text = template.format(A=a, B=b, place=place, object=obj)
            corrupt_text = template.format(A=b, B=a, place=place, object=obj)

            clean_tokens = self.tokenizer.encode(clean_text, return_tensors="pt")[0]
            corrupt_tokens = self.tokenizer.encode(corrupt_text, return_tensors="pt")[0]

            if clean_tokens.shape[0] != corrupt_tokens.shape[0]:
                continue

            a_token = self.tokenizer.encode(" " + a, add_special_tokens=False)[0]
            b_token = self.tokenizer.encode(" " + b, add_special_tokens=False)[0]

            prompts.append(
                TaskPrompt(
                    clean_tokens=clean_tokens,
                    corrupt_tokens=corrupt_tokens,
                    answer_pos=-1,
                    correct_token=a_token,
                    wrong_token=b_token,
                )
            )

        return prompts

    def metric(self, logits: torch.Tensor, prompt: TaskPrompt) -> float:
        return (
            logits[0, prompt.answer_pos, prompt.correct_token]
            - logits[0, prompt.answer_pos, prompt.wrong_token]
        ).item()
