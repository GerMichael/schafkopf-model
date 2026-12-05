import json
import random

import numpy as np
import pytest
import torch

from schafskopf.ai.agent import MODEL_VERSION, ModelBundle, RLPlayer
from schafskopf.ai.config import TierConfig, find_model, legacy_model_path, load_tier, model_path
from schafskopf.ai.encoding import BID_DIM, PLAY_DIM
from schafskopf.ai.errors import ModelLoadError
from schafskopf.ai.learner import Learner, LossConfig
from schafskopf.ai.legacy import load_legacy_npz
from schafskopf.ai.network import PolicyValueNet, QNet
from schafskopf.ai.training import Trainer, trajectories_to_arrays
from schafskopf.game import Round


def _legacy_arrays(dims):
    """Arrays in the old pure-numpy checkpoint layout (weights stored as (in, out))."""
    rng = np.random.default_rng(0)
    arrays = {"meta": np.array(json.dumps({"episodes": 3}))}
    for prefix, (d_in, n_out) in dims.items():
        arrays[f"{prefix}.shape"] = np.array([d_in, n_out, 8])
        arrays[f"{prefix}.W0"] = rng.standard_normal((d_in, 8)).astype(np.float32)
        arrays[f"{prefix}.b0"] = rng.standard_normal(8).astype(np.float32)
        arrays[f"{prefix}.Wp"] = rng.standard_normal((8, n_out)).astype(np.float32)
        arrays[f"{prefix}.bp"] = rng.standard_normal(n_out).astype(np.float32)
        arrays[f"{prefix}.Wv"] = rng.standard_normal((8, 1)).astype(np.float32)
        arrays[f"{prefix}.bv"] = rng.standard_normal(1).astype(np.float32)
    return arrays


def _write_legacy(path, bid_dim=BID_DIM, play_dim=PLAY_DIM):
    arrays = _legacy_arrays({"bid": (bid_dim, 9), "play": (play_dim, 32)})
    np.savez(path, **arrays)
    return arrays


def _saved_ckpt(path):
    ModelBundle.fresh(TierConfig("t", hidden=(8,)), seed=0).save(path)
    return torch.load(path, weights_only=True)


def _broken_home(tmp_path, monkeypatch, tier="easy"):
    """Project folder whose model for ``tier`` has an outdated format version."""
    monkeypatch.setenv("SCHAFSKOPF_HOME", str(tmp_path))
    path = model_path(tier)
    ckpt = _saved_ckpt(path)
    ckpt["meta"]["version"] = MODEL_VERSION - 1
    torch.save(ckpt, path)


# -- encoding & learning ------------------------------------------------------

def test_encodings_in_real_round():
    rng = random.Random(3)
    model = ModelBundle.fresh(TierConfig("test", hidden=(16,)), seed=0)
    records = []
    players = [RLPlayer(f"p{s}", model, 1.0, rng=rng, recorder=records) for s in range(4)]
    Round(players, 0, rng=rng).run()
    arrays = trajectories_to_arrays(records)
    assert arrays["bid_states"].shape == (4, BID_DIM)
    assert arrays["play_states"].shape[1] == PLAY_DIM
    # every recorded action is legal
    assert arrays["play_masks"][np.arange(len(arrays["play_actions"])), arrays["play_actions"]].all()


@pytest.mark.parametrize("observed_return, direction", [(1.0, +1), (-1.0, -1)])
def test_actor_critic_step_follows_sign_of_return(observed_return, direction):
    # catches sign errors in the advantage: a rewarded action gets likelier, a punished one less likely
    net = PolicyValueNet(4, 3, (8,), seed=0)
    learner = Learner.fresh(net, learning_rate=0.01, loss_cfg=LossConfig(value_coef=0.0, entropy_coef=0.0))
    states, masks = np.ones((1, 4), dtype=np.float32), np.ones((1, 3), dtype=bool)
    prob_before = net.probs(states[0], masks[0])[0]
    learner.train_step(states, masks, np.array([0]), np.array([observed_return]))
    assert np.sign(net.probs(states[0], masks[0])[0] - prob_before) == direction


def test_q_step_moves_q_toward_return():
    net = QNet(4, 3, (8,), seed=0)
    learner = Learner.fresh(net, learning_rate=0.01)
    states = np.ones((1, 4), dtype=np.float32)
    q_values_before = net.logits(states[0])
    learner.q_step(states, np.array([1]), np.array([2.0]))
    q_values_after = net.logits(states[0])
    assert abs(q_values_after[1] - 2.0) < abs(q_values_before[1] - 2.0)


# -- checkpoints --------------------------------------------------------------

def test_checkpoint_roundtrip(tmp_path):
    model = ModelBundle.fresh(TierConfig("t", hidden=(8,)), seed=0)
    optimizer = torch.optim.Adam(model.play_net.parameters(), lr=3e-3)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    loss_cfg = LossConfig(value_coef=0.7, entropy_coef=0.02, max_grad_norm=2.5, adv_clip=1.5)
    model.play_learner = Learner.fresh(model.play_net, optimizer=optimizer, lr_scheduler=lr_scheduler, loss_cfg=loss_cfg)
    rng = np.random.default_rng(0)
    model.play_learner.train_step(rng.standard_normal((4, PLAY_DIM)).astype(np.float32),
                                  np.ones((4, 32), dtype=bool), np.arange(4), rng.standard_normal(4))
    lr_scheduler.step()
    path = tmp_path / "m.pt"
    model.save(path)

    loaded = ModelBundle.load(path)
    assert isinstance(loaded.bid_net, QNet) and isinstance(loaded.play_net, PolicyValueNet)
    for original_net, loaded_net in ((model.bid_net, loaded.bid_net), (model.play_net, loaded.play_net)):
        for param_name, original_tensor in original_net.state_dict().items():
            assert torch.equal(original_tensor, loaded_net.state_dict()[param_name])
    learner = loaded.play_learner
    assert learner.loss_cfg == loss_cfg
    old_state, new_state = optimizer.state_dict()["state"], learner.optimizer.state_dict()["state"]
    assert old_state and old_state.keys() == new_state.keys()
    for param_id in old_state:
        assert torch.equal(old_state[param_id]["exp_avg"], new_state[param_id]["exp_avg"])
    # the schedule continues where it stopped
    assert learner.optimizer.param_groups[0]["lr"] == pytest.approx(3e-3 * 0.5)
    learner.lr_scheduler.step()
    assert learner.optimizer.param_groups[0]["lr"] == pytest.approx(3e-3 * 0.25)


def test_save_rejects_meta_that_cannot_be_loaded(tmp_path):
    # a numpy scalar in meta would save fine but make every later weights_only load fail
    model = ModelBundle.fresh(TierConfig("t", hidden=(8,)), seed=0)
    model.meta["episodes"] = np.int64(3)
    with pytest.raises(TypeError, match="weights_only"):
        model.save(tmp_path / "m.pt")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("version, message", [
    (MODEL_VERSION - 1, "older version"),
    (None, "older version"),
    (MODEL_VERSION + 1, "newer version"),
])
def test_checkpoint_version_mismatch_raises_model_load_error(tmp_path, version, message):
    path = tmp_path / "m.pt"
    ckpt = _saved_ckpt(path)
    if version is None:
        del ckpt["meta"]
    else:
        ckpt["meta"]["version"] = version
    torch.save(ckpt, path)
    with pytest.raises(ModelLoadError, match=message):
        ModelBundle.load(path)


def test_encoding_mismatch_raises_model_load_error(tmp_path):
    path = tmp_path / "m.pt"
    ckpt = _saved_ckpt(path)
    ckpt["bid"]["arch"] = QNet(BID_DIM + 1, 9, (8,)).config
    torch.save(ckpt, path)
    with pytest.raises(ModelLoadError, match="--reset"):
        ModelBundle.load(path)


# -- legacy .npz migration ----------------------------------------------------

def test_legacy_npz_import(tmp_path):
    arrays = _write_legacy(tmp_path / "old.npz")
    bundle = load_legacy_npz(tmp_path / "old.npz", TierConfig("t", hidden=(8,)))
    x = np.random.default_rng(1).standard_normal(PLAY_DIM).astype(np.float32)
    h = np.maximum(x @ arrays["play.W0"] + arrays["play.b0"], 0)
    expected = h @ arrays["play.Wp"] + arrays["play.bp"]
    assert np.allclose(bundle.play_net.logits(x), expected, atol=1e-4)
    assert bundle.meta["episodes"] == 3


def test_legacy_encoding_mismatch_raises_model_load_error(tmp_path):
    _write_legacy(tmp_path / "old.npz", play_dim=PLAY_DIM - 1)
    with pytest.raises(ModelLoadError, match="--reset"):
        load_legacy_npz(tmp_path / "old.npz", TierConfig("t"))


def test_trainer_resumes_from_npz(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHAFSKOPF_HOME", str(tmp_path))
    (tmp_path / "models").mkdir()
    _write_legacy(legacy_model_path("tiny"))
    cfg = TierConfig("tiny", hidden=(8,), batch_episodes=5, imitation_episodes=5, imitation_epochs=1)
    trainer = Trainer(cfg, seed=0)
    assert trainer.model.meta["episodes"] == 3
    trainer.train(5)
    # the new .pt takes precedence; the .npz is left untouched
    assert find_model("tiny") == model_path("tiny")
    assert legacy_model_path("tiny").exists()
    saved = ModelBundle.load(model_path("tiny"))
    assert saved.meta["episodes"] == 3 + 5
    for learner in (saved.bid_learner, saved.play_learner):
        assert learner.optimizer.param_groups[0]["lr"] == pytest.approx(cfg.learning_rate)


# -- training -----------------------------------------------------------------

def test_short_training_run(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHAFSKOPF_HOME", str(tmp_path))
    cfg = TierConfig("tiny", hidden=(16,), batch_episodes=10, imitation_episodes=10, imitation_epochs=1)
    Trainer(cfg, seed=0).train(20)
    assert model_path("tiny").exists()
    assert len(list((tmp_path / "training_data" / "tiny").glob("batch_*.npz"))) == 2
    assert (tmp_path / "training_data" / "tiny" / "log.csv").exists()
    files, _ = Trainer(cfg, seed=0).replay(epochs=1)
    assert files == 2


def test_trainer_hidden_mismatch_raises_model_load_error(tmp_path, monkeypatch):
    monkeypatch.setenv("SCHAFSKOPF_HOME", str(tmp_path))
    ModelBundle.fresh(TierConfig("tiny", hidden=(8,)), seed=0).save(model_path("tiny"))
    with pytest.raises(ModelLoadError, match="--reset"):
        Trainer(TierConfig("tiny", hidden=(16,)), seed=0)


def test_tier_config_loads():
    # the shipped config/tiers.toml is hand-edited; unknown keys or bad values raise
    for tier in ("easy", "medium", "hard"):
        assert load_tier(tier).hidden


# -- CLI with an unusable model -----------------------------------------------

def test_make_ai_falls_back_on_broken_model(tmp_path, monkeypatch, capsys):
    from schafskopf import cli
    from schafskopf.players import HeuristicPlayer

    _broken_home(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "_model_cache", {})
    assert isinstance(cli.make_ai("easy", "bot", random.Random(0)), HeuristicPlayer)
    assert "older version" in capsys.readouterr().out


@pytest.mark.parametrize("command", [
    lambda cli: cli.train_tier("easy"),
    lambda cli: cli.replay_tier("easy", epochs=1),
    lambda cli: cli.evaluate_tier("easy", 1, "heuristic"),
    lambda cli: cli.show_data(),
], ids=["train", "replay", "evaluate", "show_data"])
def test_cli_reports_broken_model_instead_of_crashing(tmp_path, monkeypatch, capsys, command):
    from schafskopf import cli

    _broken_home(tmp_path, monkeypatch)
    command(cli)
    assert "older version" in capsys.readouterr().out
