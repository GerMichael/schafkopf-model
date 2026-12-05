"""The reinforcement-learning player and its model file."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..cards import Card
from ..game import Observation
from ..players.base import Player
from ..rules import NUM_BIDS, GameType
from ..scoring import RoundResult
from . import config
from .config import TierConfig, find_model
from .encoding import BID_DIM, PLAY_DIM, bid_mask, card_mask, encode_bid, encode_play
from .errors import ModelLoadError
from .learner import Learner, LossConfig
from .network import PolicyValueNet, QNet

MODEL_VERSION = 2


@dataclass
class ModelBundle:
    """Bidding and card-play networks (with their learners) of one tier, stored in models/<tier>.pt."""

    bid_net: QNet
    play_net: PolicyValueNet
    bid_learner: Learner
    play_learner: Learner
    meta: dict = field(default_factory=dict)

    @classmethod
    def fresh(cls, tier_cfg: TierConfig, seed: int | None = None) -> ModelBundle:
        meta = {"version": MODEL_VERSION, "tier": tier_cfg.name, "episodes": 0, "batches": 0,
                "created": time.strftime("%Y-%m-%d %H:%M:%S"), "hidden": list(tier_cfg.hidden)}
        bid_net = QNet(BID_DIM, NUM_BIDS, tier_cfg.hidden, seed)
        # Pessimistic start: announcing a game is assumed to cost money until
        # experience shows otherwise (the bid head predicts expected rewards).
        bid_net.set_action_bias(slice(1, None), -1.0)
        play_net = PolicyValueNet(PLAY_DIM, 32, tier_cfg.hidden, None if seed is None else seed + 1)
        bid_learner, play_learner = cls.fresh_learners(bid_net, play_net, tier_cfg)
        return cls(bid_net, play_net, bid_learner, play_learner, meta)

    @staticmethod
    def fresh_learners(bid_net: QNet, play_net: PolicyValueNet, tier_cfg: TierConfig) -> tuple[Learner, Learner]:
        """Fresh learners with the tier's learning rate and loss settings."""
        loss_cfg = LossConfig(tier_cfg.value_coef, tier_cfg.entropy_coef)
        return (Learner.fresh(bid_net, learning_rate=tier_cfg.learning_rate, loss_cfg=loss_cfg),
                Learner.fresh(play_net, learning_rate=tier_cfg.learning_rate, loss_cfg=loss_cfg))

    @staticmethod
    def _version_message(path: Path, found_version: int | None) -> str:
        if found_version is not None and found_version > MODEL_VERSION:
            return (f"{path} was saved by a newer version of the model format (version {found_version}, expected "
                    f"{MODEL_VERSION}); update the code")
        legacy = path.with_suffix(".npz")
        delete = f"delete it (then {legacy} is used)" if legacy.exists() else "delete it"
        version_label = "unknown" if found_version is None else str(found_version)
        return (f"{path} was saved by an older version of the model format (version {version_label}, expected "
                f"{MODEL_VERSION}); {delete} or retrain with --reset")

    @classmethod
    def load(cls, path: Path) -> ModelBundle:
        ckpt = torch.load(path, weights_only=True)
        found_version = ckpt.get("meta", {}).get("version")
        if found_version != MODEL_VERSION:
            raise ModelLoadError(cls._version_message(path, found_version))
        bid_ckpt, play_ckpt = ckpt["bid"], ckpt["play"]

        bid_net = QNet.from_config(bid_ckpt["arch"])
        play_net = PolicyValueNet.from_config(play_ckpt["arch"])
        if bid_net.input_dim != BID_DIM or play_net.input_dim != PLAY_DIM:
            raise ModelLoadError(f"{path} was trained with a different state encoding; retrain with --reset")
        bid_net.load_state_dict(bid_ckpt["model"])
        play_net.load_state_dict(play_ckpt["model"])
        bid_learner = Learner.from_dict(bid_net, bid_ckpt["learner"])
        play_learner = Learner.from_dict(play_net, play_ckpt["learner"])
        return cls(bid_net, play_net, bid_learner, play_learner, ckpt["meta"])

    @classmethod
    def load_tier(cls, tier: str, tier_cfg: TierConfig | None = None) -> ModelBundle:
        """Load the tier's model: ``models/<tier>.pt``, or the legacy ``.npz`` if there is no ``.pt``."""
        path = find_model(tier)
        if path is None:
            raise FileNotFoundError(f"no model for tier '{tier}' in {config.project_root() / 'models'}")
        if path.suffix == ".npz":
            from .legacy import load_legacy_npz

            return load_legacy_npz(path, tier_cfg or config.load_tier(tier))
        return cls.load(path)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.meta["version"] = MODEL_VERSION  # legacy imports carry no version
        self.meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        ckpt = {"meta": self.meta}
        for key, net, learner in (("bid", self.bid_net, self.bid_learner), ("play", self.play_net, self.play_learner)):
            ckpt[key] = {"arch": net.config, "model": net.state_dict(), "learner": learner.state_dict()}
        tmp = path.with_suffix(".tmp")
        try:
            torch.save(ckpt, tmp)
            # Re-reads the (small) file: a checkpoint load() would reject is a programming bug, caught here.
            unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(tmp)
            if unsafe:
                raise TypeError(f"model checkpoint contains objects that cannot be loaded with weights_only: {unsafe}")
            tmp.replace(path)
        except BaseException:
            tmp.unlink(missing_ok=True)  # cleanup only; the error propagates unchanged
            raise


def choose(probs: np.ndarray, mask: np.ndarray, temperature: float, epsilon: float,
           rng: random.Random, logits: np.ndarray | None = None) -> int:
    legal = np.flatnonzero(mask)
    if epsilon and rng.random() < epsilon:
        return int(rng.choice(legal))
    if temperature <= 0:
        return int(legal[np.argmax(logits[legal] if logits is not None else probs[legal])])
    return int(rng.choices(range(len(probs)), weights=probs.tolist())[0])


@dataclass
class Trajectory:
    """Decisions of one seat in one round, waiting for the final reward."""

    bid_states: list[np.ndarray] = field(default_factory=list)
    bid_masks: list[np.ndarray] = field(default_factory=list)
    bid_actions: list[int] = field(default_factory=list)
    play_states: list[np.ndarray] = field(default_factory=list)
    play_masks: list[np.ndarray] = field(default_factory=list)
    play_actions: list[int] = field(default_factory=list)


def round_reward(obs: Observation, result: RoundResult | None, reward_scale: float, shaping: float) -> float:
    """Reward of one seat: payout plus a small card-point shaping term."""
    if result is None:
        return 0.0
    reward = result.payouts[obs.seat] / reward_scale
    if result.contract.game_type is GameType.RAMSCH:
        reward += shaping * (30 - result.points[obs.seat]) / 60
    else:
        team = result.declarer_team if obs.seat in result.declarer_team else \
            tuple(s for s in range(4) if s not in result.declarer_team)
        reward += shaping * (sum(result.points[s] for s in team) - 60) / 60
    return reward


class RLPlayer(Player):
    """Plays with a trained :class:`ModelBundle`.

    Bidding: the bid network estimates the expected reward Q(s, a) of every
    legal announcement; the best one is chosen (or sampled from
    ``softmax(Q / temperature)``; during training ``bid_epsilon`` random bids
    are mixed in for exploration). Card play: the play network outputs a
    policy π(card | s), played greedily or sampled with ``temperature``.

    With a ``recorder`` attached (during training) every decision is stored as
    a (state vector, legal mask, action) triple and labelled with the round's
    reward when the round is over.
    """

    def __init__(self, name: str, model: ModelBundle, temperature: float = 0.0, epsilon: float = 0.0,
                 rng: random.Random | None = None, recorder: list | None = None,
                 reward_scale: float = 50.0, shaping: float = 0.3, tier: str = "",
                 bid_epsilon: float | None = None, bid_temperature: float | None = None) -> None:
        super().__init__(name)
        self.model = model
        self.temperature = temperature
        self.epsilon = epsilon
        self.rng = rng or random.Random()
        self.recorder = recorder
        self.reward_scale = reward_scale
        self.shaping = shaping
        self.tier = tier
        self.bid_epsilon = epsilon if bid_epsilon is None else bid_epsilon
        self.bid_temperature = temperature if bid_temperature is None else bid_temperature
        self._traj = Trajectory()

    @property
    def kind(self) -> str:
        return f"AI ({self.tier})" if self.tier else "AI"

    def bid(self, obs: Observation, legal: list[int]) -> int:
        x, mask = encode_bid(obs), bid_mask(legal)
        net = self.model.bid_net
        q = net.logits(x)
        probs = net.probs(x, mask, max(self.bid_temperature, 1e-3))
        action = choose(probs, mask, self.bid_temperature, self.bid_epsilon, self.rng, q)
        if self.recorder is not None:
            self._traj.bid_states.append(x)
            self._traj.bid_masks.append(mask)
            self._traj.bid_actions.append(action)
        return action

    def play(self, obs: Observation, legal: list[Card]) -> Card:
        if len(legal) == 1 and self.recorder is None:
            return legal[0]
        x, mask = encode_play(obs), card_mask(legal)
        net = self.model.play_net
        probs, _ = net.predict(x, mask, max(self.temperature, 1e-3))
        action = choose(probs, mask, self.temperature, self.epsilon, self.rng, net.logits(x))
        if self.recorder is not None and len(legal) > 1:
            self._traj.play_states.append(x)
            self._traj.play_masks.append(mask)
            self._traj.play_actions.append(action)
        return Card.from_index(action)

    def round_finished(self, obs: Observation, result: RoundResult | None) -> None:
        if self.recorder is not None:
            reward = round_reward(obs, result, self.reward_scale, self.shaping)
            payout = result.payouts[obs.seat] if result else 0
            declarer = bool(result and result.contract.declarer == obs.seat)
            self.recorder.append((self._traj, reward, payout, declarer))
        self._traj = Trajectory()
