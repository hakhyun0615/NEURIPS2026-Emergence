"""Induction Task: In-Context Learning via repeated bigram."""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import numpy as np
import torch

if TYPE_CHECKING:
    from transformer_lens import HookedTransformer

from .base import Task, TaskPrompt


class InductionTask(Task):
    """[A][B]...[A] → predict [B]."""

    def __init__(
        self,
        model: HookedTransformer,
        tokenizer,
        n_prompts: int = 100,
        seed: int = 0,
        seq_length: int = 50,
    ) -> None:
        super().__init__(model, tokenizer, n_prompts, seed)
        self.seq_length = seq_length

    def generate_prompts(self) -> List[TaskPrompt]:
        rng = np.random.default_rng(self.seed)
        vocab_size = self.model.cfg.d_vocab

        prompts: List[TaskPrompt] = []
        for _ in range(self.n_prompts):
            seq = rng.integers(100, vocab_size - 100, size=self.seq_length).tolist()
            a_tok = int(rng.integers(100, vocab_size - 100))
            b_tok = int(rng.integers(100, vocab_size - 100))
            while b_tok == a_tok:
                b_tok = int(rng.integers(100, vocab_size - 100))

            pos1 = int(rng.integers(2, self.seq_length // 3))
            seq[pos1] = a_tok
            seq[pos1 + 1] = b_tok
            seq[-1] = a_tok

            clean_tokens = torch.tensor(seq, dtype=torch.long)
            # Corrupt: replace second [A] with random token
            corrupt_seq = seq.copy()
            corrupt_seq[-1] = int(rng.integers(100, vocab_size - 100))
            corrupt_tokens = torch.tensor(corrupt_seq, dtype=torch.long)

            prompts.append(
                TaskPrompt(
                    clean_tokens=clean_tokens,
                    corrupt_tokens=corrupt_tokens,
                    answer_pos=-1,
                    correct_token=b_tok,
                    wrong_token=corrupt_seq[-1],
                )
            )

        return prompts

    def metric(self, logits: torch.Tensor, prompt: TaskPrompt) -> float:
        target_logit = logits[0, prompt.answer_pos, prompt.correct_token]
        vocab_mean = logits[0, prompt.answer_pos].mean()
        return (target_logit - vocab_mean).item()
