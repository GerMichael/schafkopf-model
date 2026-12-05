"""Action networks (architecture only; training lives in ``learner.py``).

Both nets share a trunk and an action head (``policy_head``)::

    PolicyValueNet (card play)

    x ─ Linear ─ ReLU ─ Linear ─ ReLU ─┬─ Linear → action logits
                                       └─ Linear → state value V(s)
    
    QNet (bidding)

    x ─ Linear ─ ReLU ─ Linear ─ ReLU ─ Linear → Q(s, a)

``PolicyValueNet`` uses the action head as policy logits (masked softmax) and adds a value head;
``QNet`` uses it as expected-reward estimates Q(s, a) and has no value head.
The public inference interface (``logits`` / ``probs`` / ``predict``) is numpy-in / numpy-out.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any, Self

import numpy as np
import torch
import torch.nn as nn

NEG_INF = -1e9


def masked_logits(logits: torch.Tensor, mask: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Temperature-scaled logits with illegal actions pushed to ``NEG_INF`` (softmax → probability 0).

    Temperatures < 1 sharpen the distribution, > 1 flatten it.
    """
    return (logits / max(temperature, 1e-6)).masked_fill(~mask, NEG_INF)


class ActionNet(nn.Module, ABC):
    """MLP trunk plus an action head (``policy_head``); subclasses add their own heads and ``forward``."""

    def __init__(self, input_dim: int, num_actions: int, hidden: Sequence[int] = (128, 64),
                 seed: int | None = None) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_actions = num_actions
        self.hidden = tuple(int(h) for h in hidden)

        # fork the RNG so a seed makes the init reproducible without touching global torch state
        with (torch.random.fork_rng() if seed is not None else nullcontext()):
            if seed is not None:
                torch.manual_seed(seed)
            sizes = (input_dim, *self.hidden)
            layers: list[nn.Module] = []
            for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
                layers += [nn.Linear(fan_in, fan_out), nn.ReLU()]
            self.trunk = nn.Sequential(*layers)
            self.policy_head = nn.Linear(sizes[-1], num_actions)
            self._build_extra_heads(sizes[-1])
            self._init_weights()

    @abstractmethod
    def forward(self, x: torch.Tensor) -> Any:
        """Batched forward pass; the output depends on the subclass's heads."""

    def _build_extra_heads(self, width: int) -> None:
        """Hook for subclasses; called inside the seeded RNG context, after the action head is created."""

    def _heads(self) -> list[nn.Linear]:
        return [self.policy_head]

    def _init_weights(self) -> None:
        """He init for the trunk, small init for the heads, zero biases."""
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        for head in self._heads():
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    @property
    def config(self) -> dict:
        """Constructor arguments needed to rebuild this architecture."""
        return {"input_dim": self.input_dim, "num_actions": self.num_actions, "hidden": list(self.hidden)}

    @classmethod
    def from_config(cls, config: dict) -> Self:
        # a legacy ``value_head`` key is ignored; the class decides whether there is a value head
        return cls(config["input_dim"], config["num_actions"], config["hidden"])

    def set_action_bias(self, index: slice | int | list[int], value: float) -> None:
        """Set entries of the action-head bias (e.g. to start with pessimistic Q-values)."""
        with torch.no_grad():
            self.policy_head.bias[index] = value

    # -- numpy inference --------------------------------------------------
    def _infer(self, x: np.ndarray) -> torch.Tensor:
        """Action-head output (1, A) for a single state vector."""
        with torch.no_grad():
            xt = torch.as_tensor(x, dtype=self.policy_head.weight.dtype)[None, :]
            return self.policy_head(self.trunk(xt))

    def logits(self, x: np.ndarray) -> np.ndarray:
        """Raw (unmasked) action-head output for a single state vector (e.g. bidding Q-values)."""
        return self._infer(x)[0].numpy()

    def probs(self, x: np.ndarray, mask: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Masked softmax over the action-head output for a single state vector."""
        logits = self._infer(x)
        return torch.softmax(masked_logits(logits, torch.as_tensor(mask)[None, :], temperature), dim=-1)[0].numpy()


class PolicyValueNet(ActionNet):
    """Actor-critic net: action head = policy logits, plus a state-value head."""

    def _build_extra_heads(self, width: int) -> None:
        self.value_head = nn.Linear(width, 1)

    def _heads(self) -> list[nn.Linear]:
        return [self.policy_head, self.value_head]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch ``x`` of shape (n, input_dim) → (action logits (n, A), value (n,))."""
        h = self.trunk(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    def predict(self, x: np.ndarray, mask: np.ndarray, temperature: float = 1.0) -> tuple[np.ndarray, float]:
        """Probabilities over legal actions and the value for a single state vector."""
        with torch.no_grad():
            xt = torch.as_tensor(x, dtype=self.policy_head.weight.dtype)[None, :]
            logits, value = self(xt)
        probs = torch.softmax(masked_logits(logits, torch.as_tensor(mask)[None, :], temperature), dim=-1)
        return probs[0].numpy(), float(value[0])


class QNet(ActionNet):
    """Q-network: the action head predicts the expected reward Q(s, a) of every action; no value head."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Batch ``x`` of shape (n, input_dim) → Q-values (n, A)."""
        return self.policy_head(self.trunk(x))
