"""Losses and optimisation for ``PolicyValueNet`` (actor-critic) and ``QNet`` (Q-regression).

Card play (actor-critic) – loss for one sample with return R, chosen action a
and advantage A = clip(R - V(s))::

    L = -A · log π(a|s)  +  c_v · (V(s) - R)²  -  c_e · H(π(·|s))

Bidding (contextual bandit) – the action head predicts Q(s, a)::

    L = (Q(s, a) - R)²
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from dataclasses_json import DataClassJsonMixin
from torch.distributions import Categorical

from .network import ActionNet, PolicyValueNet, QNet, masked_logits


@dataclass(frozen=True)
class LossConfig(DataClassJsonMixin):
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    adv_clip: float = 3.0


def actor_critic_loss(logits: torch.Tensor, value: torch.Tensor, mask: torch.Tensor, actions: torch.Tensor,
                      returns: torch.Tensor, cfg: LossConfig, supervised: bool = False
                      ) -> tuple[torch.Tensor, dict[str, float]]:
    """With ``supervised=True`` the advantage is fixed to 1, i.e. plain cross-entropy (imitation)."""
    dist = Categorical(logits=masked_logits(logits, mask))
    if supervised:
        adv = torch.ones_like(value)
    else:
        adv = (returns - value).detach().clamp(-cfg.adv_clip, cfg.adv_clip)
    policy_loss = -(adv * dist.log_prob(actions)).mean()
    value_loss = ((value - returns) ** 2).mean()
    entropy = dist.entropy().mean()
    loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
    return loss, {"policy_loss": policy_loss.item(), "value_loss": value_loss.item(), "entropy": entropy.item()}


def q_loss(q: torch.Tensor, actions: torch.Tensor, returns: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """Squared error on the output of the action that was actually taken."""
    taken = q.gather(1, actions[:, None]).squeeze(1)
    loss = ((taken - returns) ** 2).mean()
    return loss, {"q_loss": loss.item()}


_SCHEDULERS = {
    "ConstantLR": lambda optimizer: torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1),
    "StepLR": lambda optimizer: torch.optim.lr_scheduler.StepLR(optimizer, step_size=1),
}


class Learner:
    """Owns optimizer, lr scheduler and loss configuration for one net (global gradient-norm clipping included)."""

    def __init__(self, net: ActionNet, optimizer: torch.optim.Optimizer,
                 scheduler: torch.optim.lr_scheduler.LRScheduler, loss_cfg: LossConfig) -> None:
        self.net = net
        self.loss_cfg = loss_cfg
        self.optimizer = optimizer
        self.lr_scheduler = scheduler

    @classmethod
    def fresh(cls, net: ActionNet, learning_rate: float = 1e-3,
              optimizer: torch.optim.Optimizer | None = None,
              lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
              loss_cfg: LossConfig | None = None) -> Learner:
        """Creates a fresh learner for an action net.

        Arguments:
            learning_rate (:class:`float`): the learning rate of the default optimizer
                (ignored if ``optimizer`` is given). Defaults to `1e-3`
            optimizer (:class:`torch.optim.Optimizer`): the optimizer performing back propagation.
                Defaults to :class:`torch.optim.Adam`
            lr_scheduler (:class:`torch.optim.lr_scheduler.LRScheduler`): the learning rate scheduler
                (must belong to ``optimizer``). Defaults to no adjustment
                (:class:`torch.optim.lr_scheduler.ConstantLR` with `factor=1`).
                Only ConstantLR and StepLR can be checkpointed.
            loss_cfg (:class:`LossConfig`): the config how to compute the loss. Defaults to ``LossConfig()``
        """
        if optimizer is None:
            optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
        if lr_scheduler is None:
            lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1)
        return cls(net, optimizer, lr_scheduler, LossConfig() if loss_cfg is None else loss_cfg)

    def state_dict(self) -> dict:
        """Returns the :class:`Learner` state as dict (optimizer, scheduler incl. its class name, loss config)."""
        scheduler_name = type(self.lr_scheduler).__name__
        if scheduler_name not in _SCHEDULERS:
            raise ValueError(f"cannot checkpoint lr scheduler {scheduler_name!r}; supported: {sorted(_SCHEDULERS)}")
        return {
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "lr_scheduler_class": scheduler_name,
            "loss_cfg": self.loss_cfg.to_dict(),
        }

    @classmethod
    def from_dict(cls, net: ActionNet, data: dict) -> Learner:
        """Loads the Learner from a :class:`dict` produced by :func:`state_dict`; all its fields must be present.

        Raises :class:`KeyError` if fields are missing and :class:`ValueError` if the checkpoint names an
        unsupported lr scheduler; an optimizer state that does not fit ``net`` propagates torch's own error.
        """
        for key in ("optimizer", "lr_scheduler", "lr_scheduler_class", "loss_cfg"):
            if key not in data:
                raise KeyError(f"{key} is missing in learner checkpoint data")
        scheduler_name = data["lr_scheduler_class"]
        if scheduler_name not in _SCHEDULERS:
            raise ValueError(f"unknown lr scheduler {scheduler_name!r} in learner checkpoint; supported: {sorted(_SCHEDULERS)}")

        optimizer = torch.optim.Adam(net.parameters())
        optimizer.load_state_dict(data["optimizer"])
        saved_lrs = [group["lr"] for group in optimizer.param_groups]

        # placeholder arguments; the real ones come from the scheduler state
        lr_scheduler = _SCHEDULERS[scheduler_name](optimizer)
        lr_scheduler.load_state_dict(data["lr_scheduler"])
        # constructing the scheduler may touch the lr; the saved value is authoritative
        for group, lr in zip(optimizer.param_groups, saved_lrs):
            group["lr"] = lr

        return cls(net, optimizer, lr_scheduler, LossConfig.from_dict(data["loss_cfg"]))

    def set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _tensors(self, x, actions, returns):
        dtype = self.net.policy_head.weight.dtype
        return (torch.as_tensor(x, dtype=dtype), torch.as_tensor(actions, dtype=torch.long),
                torch.as_tensor(returns, dtype=dtype))

    def _step(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.loss_cfg.max_grad_norm)
        self.optimizer.step()

    def train_step(self, x: np.ndarray, mask: np.ndarray, actions: np.ndarray, returns: np.ndarray,
                   supervised: bool = False) -> dict[str, float]:
        """One actor-critic step on a minibatch; returns loss statistics."""
        if not isinstance(self.net, PolicyValueNet):
            raise TypeError(f"train_step needs a PolicyValueNet, got {type(self.net).__name__}; use q_step for QNet")
        xt, at, rt = self._tensors(x, actions, returns)
        logits, value = self.net(xt)
        loss, stats = actor_critic_loss(logits, value, torch.as_tensor(mask, dtype=torch.bool), at, rt,
                                        self.loss_cfg, supervised)
        self._step(loss)
        return stats

    def q_step(self, x: np.ndarray, actions: np.ndarray, returns: np.ndarray) -> dict[str, float]:
        """One Q-regression step (bidding) on a ``QNet``."""
        if not isinstance(self.net, QNet):
            raise TypeError(f"q_step needs a QNet, got {type(self.net).__name__}; use train_step for PolicyValueNet")
        xt, at, rt = self._tensors(x, actions, returns)
        loss, stats = q_loss(self.net(xt), at, rt)
        self._step(loss)
        return stats
