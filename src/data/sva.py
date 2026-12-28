"""Subject-Verb Agreement Task with intervening attractors.

Prompt: "The key(s) to the cabinet(s) behind the door(s) ..."
Predict: " is" vs " are" based on subject number (ignoring attractors).

Attractors have OPPOSITE number from subject to create interference.
n_attractors=2: moderate difficulty, n_attractors=4: high difficulty.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import numpy as np
import torch

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer

from .base import Task, TaskPrompt

SUBJECTS = [
    ("key", "keys"),
    ("boy", "boys"),
    ("girl", "girls"),
    ("book", "books"),
    ("cat", "cats"),
    ("dog", "dogs"),
    ("child", "children"),
    ("man", "men"),
    ("woman", "women"),
    ("teacher", "teachers"),
    ("student", "students"),
    ("doctor", "doctors"),
    ("artist", "artists"),
    ("farmer", "farmers"),
    ("writer", "writers"),
]

ATTRACTORS_POOL = [
    ("cabinet", "cabinets"),
    ("door", "doors"),
    ("table", "tables"),
    ("chair", "chairs"),
    ("room", "rooms"),
    ("house", "houses"),
    ("garden", "gardens"),
    ("wall", "walls"),
    ("window", "windows"),
    ("shelf", "shelves"),
    ("box", "boxes"),
    ("car", "cars"),
    ("building", "buildings"),
    ("bridge", "bridges"),
    ("hill", "hills"),
]

PREPOSITIONS = [
    "to the",
    "near the",
    "behind the",
    "beside the",
    "above the",
    "below the",
    "inside the",
    "outside the",
    "around the",
    "across the",
]


class SVATask(Task):
    def __init__(
        self,
        model: HookedTransformer,
        tokenizer,
        n_prompts: int = 100,
        seed: int = 0,
        n_attractors: int = 4,
    ) -> None:
        super().__init__(model, tokenizer, n_prompts, seed)
        self.n_attractors = n_attractors
        self._tok_is = tokenizer.encode(" is", add_special_tokens=False)[0]
        self._tok_are = tokenizer.encode(" are", add_special_tokens=False)[0]

    def _build_sentence(
        self,
        subj_sg: str,
        subj_pl: str,
        is_plural: bool,
        attr_indices: list,
        prep_indices: list,
    ) -> str:
        subject = subj_pl if is_plural else subj_sg
        pp_parts = []
        for ai, pi in zip(attr_indices, prep_indices):
            attr_sg, attr_pl = ATTRACTORS_POOL[ai]
            attr = attr_sg if is_plural else attr_pl
            pp_parts.append(f"{PREPOSITIONS[pi]} {attr}")
        return f"The {subject} {' '.join(pp_parts)}"

    def generate_prompts(self) -> List[TaskPrompt]:
        rng = np.random.default_rng(self.seed)
        prompts: List[TaskPrompt] = []

        for _ in range(self.n_prompts):
            subj_idx = int(rng.integers(0, len(SUBJECTS)))
            subj_sg, subj_pl = SUBJECTS[subj_idx]
            is_plural = bool(rng.choice([True, False]))

            attr_indices = rng.choice(
                len(ATTRACTORS_POOL),
                size=self.n_attractors,
                replace=False,
            ).tolist()
            prep_indices = rng.choice(
                len(PREPOSITIONS),
                size=self.n_attractors,
                replace=False,
            ).tolist()

            clean_text = self._build_sentence(
                subj_sg,
                subj_pl,
                is_plural,
                attr_indices,
                prep_indices,
            )
            corrupt_text = self._build_sentence(
                subj_sg,
                subj_pl,
                not is_plural,
                attr_indices,
                prep_indices,
            )

            clean_tokens = self.tokenizer.encode(clean_text, return_tensors="pt")[0]
            corrupt_tokens = self.tokenizer.encode(corrupt_text, return_tensors="pt")[0]

            if is_plural:
                correct_token = self._tok_are
                wrong_token = self._tok_is
            else:
                correct_token = self._tok_is
                wrong_token = self._tok_are

            prompts.append(
                TaskPrompt(
                    clean_tokens=clean_tokens,
                    corrupt_tokens=corrupt_tokens,
                    answer_pos=-1,
                    correct_token=correct_token,
                    wrong_token=wrong_token,
                )
            )

        return prompts

    def metric(self, logits: torch.Tensor, prompt: TaskPrompt) -> float:
        last = logits[0, prompt.answer_pos]
        return (last[prompt.correct_token] - last[prompt.wrong_token]).item()


class SVA4Task(SVATask):
    def __init__(self, model, tokenizer, n_prompts=100, seed=0):
        super().__init__(model, tokenizer, n_prompts, seed, n_attractors=4)
