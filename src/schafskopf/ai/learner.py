"""Losses and optimisation for ``PolicyValueNet``.

Card play (actor-critic) – loss for one sample with return R, chosen action a
and advantage A = clip(R - V(s))::

    L = -A · log π(a|s)  +  c_v · (V(s) - R)²  -  c_e · H(π(·|s))

Bidding (contextual bandit) – the action head predicts Q(s, a)::

    L = (Q(s, a) - R)²
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses_json import dataclass_json

import numpy as np
import torch
from torch.distributions import Categorical

from .network import PolicyValueNet, masked_logits


@dataclass_json
@dataclass(frozen=True)
class LossConfig:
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
    return loss, {"policy_loss": 0.0, "value_loss": loss.item(), "entropy": 0.0}


class Learner:
    """Owns the optimizer for one net: Adam, global gradient-norm clipping, loss configuration."""

    def __init__(self, net: PolicyValueNet, optimizer: torch.optim.Optimizer, 
                 scheduler: torch.optim.lr_scheduler.LRScheduler, loss_cfg: LossConfig) -> None:
        self.net = net
        self.loss_cfg = loss_cfg
        self.optimizer = optimizer
        self.lr_scheduler = scheduler

    @classmethod
    def fresh(cls, net: PolicyValueNet, learning_rate: float = 1e-3, 
              optimizer: torch.optim.Optimizer | None = None,
              lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None, 
              loss_cfg = LossConfig()):
        """Creates a fresh learner for a policy net.
         
        Arguments:
            optimizer (:class:`torch.optim.Optimizer`): the optimizer performing back propagation. Defaults to :class:`torch.optim.Adam`
            learning_rate (:class:`float`): the learning rate. Defaults to `1e-3`
            lr_scheduler (:class:`torch.optim.lr_scheduler.LRScheduler`): the learning rate scheduler adjusting the learning rate over time. Defaults to no adjustment (:class:`torch.optim.ConstantLR` with `factor=1`).
            loss_cfg (:class:`LossConfig`): the config how to compute the loss
        """
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate)
        lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1)
        return cls(net, optimizer, lr_scheduler, loss_cfg)
    
    def state_dict(self):
        """Returns the :class:`Learner` state as dict."""
        return {
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "loss_cfg": self.loss_cfg.to_dict()
        }

    @classmethod
    def from_dict(cls, net: PolicyValueNet, data: dict):
        """Loads the Learner from data :class:`dict` where all saved fields resulting from :func:`state_dict` must be present."""
        if not "optimizer" in data:
            raise ValueError("lr_scheduler is missing in learner checkpoint data")
        
        optimizer = torch.optim.Adam(net.parameters())
        optimizer.load_state_dict(data["optimizer"])

        if not "lr_scheduler" in data:
            raise ValueError("lr_scheduler is missing in learner checkpoint data")
        
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)
        lr_scheduler.load_state_dict(data["lr_scheduler"])

        if not "loss_cfg" in data:
            raise ValueError("loss_cfg is missing in learner checkpoint data")

        loss_cfg = LossConfig(**data["loss_cfg"])

        return cls(net, loss_cfg, optimizer, lr_scheduler)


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
        xt, at, rt = self._tensors(x, actions, returns)
        logits, value = self.net(xt)
        loss, stats = actor_critic_loss(logits, value, torch.as_tensor(mask, dtype=torch.bool), at, rt,
                                        self.loss_cfg, supervised)
        self._step(loss)
        return stats

    def q_step(self, x: np.ndarray, actions: np.ndarray, returns: np.ndarray) -> dict[str, float]:
        """One Q-regression step (bidding); the value head is not trained."""
        xt, at, rt = self._tensors(x, actions, returns)
        loss, stats = q_loss(self.net(xt)[0], at, rt)
        self._step(loss)
        return stats
        