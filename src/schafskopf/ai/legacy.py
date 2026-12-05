"""Import of the old pure-numpy checkpoints (``models/<tier>.npz``) into the torch format.

Only weights are converted; fresh learners with the tier's learning rate and loss settings are
created (Adam moments are dropped). The old bidding net's value head was never trained and is dropped;
the play net keeps its own.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from .config import TierConfig
from .encoding import BID_DIM, PLAY_DIM
from .errors import ModelLoadError
from .network import ActionNet, PolicyValueNet, QNet

if TYPE_CHECKING:
    from .agent import ModelBundle


def _load_net[N: ActionNet](data, prefix: str, cls: type[N]) -> N:
    shape = [int(s) for s in data[f"{prefix}.shape"]]
    net = cls(shape[0], shape[1], shape[2:])
    # old weights were stored as (in, out); torch wants (out, in)
    pairs = {"policy_head": "p", **{f"trunk.{2 * k}": str(k) for k in range(len(net.hidden))}}
    if issubclass(cls, PolicyValueNet):
        pairs["value_head"] = "v"
    params = dict(net.named_parameters())
    with torch.no_grad():
        for torch_name, old in pairs.items():
            params[f"{torch_name}.weight"].copy_(torch.from_numpy(data[f"{prefix}.W{old}"].T.copy()))
            params[f"{torch_name}.bias"].copy_(torch.from_numpy(data[f"{prefix}.b{old}"].copy()))
    return net


def load_legacy_npz(path: Path, tier_cfg: TierConfig) -> ModelBundle:
    """Read an old ``.npz`` checkpoint into a ``ModelBundle`` with fresh learners from ``tier_cfg``
    (the tier's learning rate and loss settings; Adam moments are dropped)."""
    from .agent import ModelBundle

    with np.load(path) as data:
        bid_net = _load_net(data, "bid", QNet)
        play_net = _load_net(data, "play", PolicyValueNet)
        meta = json.loads(str(data["meta"]))
    if bid_net.input_dim != BID_DIM or play_net.input_dim != PLAY_DIM:
        raise ModelLoadError(f"{path} was trained with a different state encoding; retrain with --reset")
    return ModelBundle(bid_net, play_net, *ModelBundle.fresh_learners(bid_net, play_net, tier_cfg), meta)
