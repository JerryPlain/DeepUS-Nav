"""M3: the anatomy coordinate as an auxiliary loss inside the predictor.

Four things can go wrong here and none of them fails loudly on its own. The head can be
built and never reached by a gradient; the control arm can differ from M3 in more than the
one thing it is supposed to; the target standardisation can be dropped when the checkpoint
is written, which leaves a head that is wrong by a fixed affine map and right-looking; and
a coordinate can be paired with the wrong frame's latent, which produces a plausible number
measuring nothing. One test each.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from deepusnav.atlas import integrations
from deepusnav.models.world_model import CoordinateHead, LatentWorldModel
from deepusnav.models.world_model_data import FrameCoordinates


def build(**kw) -> LatentWorldModel:
    torch.manual_seed(0)
    return LatentWorldModel(feature_dim=16, n_patches=4, n_frames=3, action_dim=3,
                            depth=1, heads=2, mlp_dim=32, dropout=0.0, **kw)


def window():
    torch.manual_seed(1)
    return torch.randn(2, 3, 4, 16), torch.randn(2, 3, 3), torch.rand(2, 3, 3)


def test_the_auxiliary_gradient_reaches_the_predictor():
    """The whole content of M3. Without this it is a probe with extra steps."""
    model = build(coord_dim=3, coord_weight=1.0)
    visual, action, coord = window()
    model(visual, action, coord=coord).coord_loss.backward()
    grads = [p.grad for p in model.predictor.parameters() if p.grad is not None]
    assert grads, "the coordinate loss did not reach the predictor at all"
    assert sum(float(g.abs().sum()) for g in grads) > 0


def test_the_control_arm_differs_in_exactly_one_thing():
    """`--aux-coord-detach` must cut the gradient into the predictor and nothing else.

    A control that also changed the head's own gradient would confound "the representation
    did not change" with "the read-out was fitted differently", which is the comparison
    this arm exists to make.
    """
    visual, action, coord = window()
    grads = {}
    for detach in (False, True):
        model = build(coord_dim=3, coord_weight=1.0, coord_detach=detach)
        model(visual, action, coord=coord).coord_loss.backward()
        grads[detach] = {
            "predictor": sum(float(p.grad.abs().sum())
                             for p in model.predictor.parameters() if p.grad is not None),
            "head": torch.cat([p.grad.reshape(-1) for p in model.coord_head.parameters()
                               if p.grad is not None]),
        }
    assert grads[True]["predictor"] == 0.0
    assert grads[False]["predictor"] > 0.0
    # Same head, same data, same seed -> bit-identical head gradients.
    assert torch.allclose(grads[True]["head"], grads[False]["head"])


def test_the_target_standardisation_survives_a_round_trip():
    """Buffers, not attributes. A head restored without them is wrong by an affine map."""
    head = CoordinateHead(16, hidden=8, out_dim=3)
    mean, std = torch.tensor([0.5, 0.2, 0.6]), torch.tensor([0.1, 0.04, 0.33])
    head.set_normalisation(mean, std)
    restored = CoordinateHead(16, hidden=8, out_dim=3)
    restored.load_state_dict(head.state_dict())
    z = torch.randn(2, 3, 4, 16)
    assert torch.allclose(head.predict(z), restored.predict(z))
    assert torch.allclose(restored.coord_std, std)


def test_predict_is_the_forward_pass_in_canonical_units():
    head = CoordinateHead(16, hidden=8, out_dim=3)
    head.set_normalisation(torch.tensor([0.5, 0.2, 0.6]), torch.tensor([0.1, 0.04, 0.33]))
    z = torch.randn(2, 3, 4, 16)
    assert torch.allclose(head.predict(z), head(z) * head.coord_std + head.coord_mean)


def test_a_zero_standard_deviation_axis_cannot_divide_by_zero():
    """A canonical axis that never varies in a small training set is a real case."""
    head = CoordinateHead(4, hidden=4, out_dim=3)
    head.set_normalisation(torch.zeros(3), torch.zeros(3))
    assert torch.isfinite(head.predict(torch.randn(1, 1, 2, 4))).all()


def test_coordinates_without_a_head_are_refused_rather_than_dropped():
    """Silently ignoring them is how a baseline run gets labelled M3."""
    visual, action, coord = window()
    with pytest.raises(ValueError, match="no coordinate head"):
        build()(visual, action, coord=coord)


def test_a_head_without_coordinates_is_inference_and_is_allowed():
    """`rank_actions.py` and the planner load an M3 checkpoint with no ground truth."""
    visual, action, _ = window()
    out = build(coord_dim=3, coord_weight=1.0)(visual, action)
    assert out.coord_loss is None and out.coord is None
    assert torch.isfinite(out.loss)


def test_lambda_scales_the_total_and_nothing_else():
    visual, action, coord = window()
    losses = {}
    for weight in (0.0, 2.0):
        model = build(coord_dim=3, coord_weight=weight)
        out = model(visual, action, coord=coord)
        losses[weight] = (float(out.loss.detach()), float(out.coord_loss.detach()))
    assert losses[0.0][1] == pytest.approx(losses[2.0][1])
    assert losses[2.0][0] == pytest.approx(losses[0.0][0] + 2.0 * losses[0.0][1], rel=1e-5)


def test_the_supervised_frames_are_the_predicted_ones():
    """Frame `t` predicts `t+1`, so the targets are `coord[:, 1:]` and never `coord[:, 0]`.

    Off by one here would train the predictor to report where the probe *was*, which on a
    fan is very nearly the anchor for every candidate -- an auxiliary loss that collapses
    to a constant and looks like it converged.
    """
    model = build(coord_dim=3, coord_weight=1.0)
    visual, action, coord = window()
    moved = coord.clone()
    moved[:, 0] += 100.0                      # only the frame that is *not* a target
    assert torch.allclose(model(visual, action, coord=coord).coord_loss,
                          model(visual, action, coord=moved).coord_loss)
    moved = coord.clone()
    moved[:, -1] += 100.0                     # a frame that is
    assert not torch.allclose(model(visual, action, coord=coord).coord_loss,
                              model(visual, action, coord=moved).coord_loss)


def test_the_coordinate_cache_answers_by_frame_number(tmp_path):
    """`gather` must index by shard frame, the way `CachedLatents.gather` does."""
    root = tmp_path / "spine_cpr" / "train"
    root.mkdir(parents=True)
    (tmp_path / "spine_cpr" / "coords.json").write_text('{"frame": "spine_cpr"}')
    u = np.arange(30, dtype=np.float32).reshape(10, 3)
    np.save(root / "s0001.npy", u)
    np.save(root / "s0001.world.npy", u * 2)
    coords = FrameCoordinates(root)
    assert coords.frame == "spine_cpr"
    assert coords.patients == ["s0001"]
    assert torch.allclose(coords.gather("s0001", np.array([7, 2])),
                          torch.tensor(u[[7, 2]]))
    with pytest.raises(KeyError):
        coords.gather("s0002", np.array([0]))


def test_the_cache_statistics_are_what_standardises_the_target(tmp_path):
    root = tmp_path / "spine_cpr" / "train"
    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    u = rng.normal(size=(50, 3)).astype(np.float32)
    np.save(root / "s0001.npy", u)
    coords = FrameCoordinates(root)
    mean, std = coords.statistics()
    assert np.allclose(mean.numpy(), u.mean(0), atol=1e-5)
    assert np.allclose(std.numpy(), u.std(0), atol=1e-5)


def test_a_constant_coordinate_gives_a_usable_standard_deviation(tmp_path):
    root = tmp_path / "spine_cpr" / "train"
    root.mkdir(parents=True)
    np.save(root / "s0001.npy", np.zeros((8, 3), dtype=np.float32))
    _, std = FrameCoordinates(root).statistics()
    assert (std > 0).all()


# ------------------------------------------------------------------ the scoring side ----

def _checkpoint(tmp_path, name, *, coord_dim=3, detach=False, frame="spine_cpr",
                fitted_on=("s0001",)):
    from deepusnav.models.world_model_data import ActionStats

    config = {"feature_dim": 16, "n_patches": 4, "n_frames": 3, "action_dim": 3,
              "depth": 1, "heads": 2, "mlp_dim": 32, "dropout": 0.0,
              "coord_dim": coord_dim, "coord_weight": 1.0, "coord_detach": detach}
    model = LatentWorldModel(**config)
    stats = ActionStats(mean=np.zeros(3), std=np.ones(3), patients=list(fitted_on))
    path = tmp_path / f"{name}.pt"
    blob = {"state_dict": model.state_dict(), "config": config,
            "action_stats": stats.to_dict(), "encoder": "test", "recipe": "dino_wm",
            "coord_frame": frame if coord_dim else None,
            "fitted_on": list(fitted_on), "trained_on": ["branch"]}
    torch.save(blob, path)
    return path


def test_the_arm_is_read_from_the_checkpoint_not_the_filename(tmp_path):
    """A mislabelled file must not be able to turn the control into M3 in the table."""
    m3 = _checkpoint(tmp_path, "looks_like_a_control", detach=False)
    control = _checkpoint(tmp_path, "looks_like_m3", detach=True)
    assert integrations.load_m3(m3, "cpu", "spine_cpr")[0].startswith("aux_coord/")
    assert integrations.load_m3(control, "cpu", "spine_cpr")[0].startswith("control/")


def test_a_baseline_checkpoint_is_refused(tmp_path):
    path = _checkpoint(tmp_path, "baseline", coord_dim=0)
    with pytest.raises(SystemExit, match="no coordinate head"):
        integrations.load_m3(path, "cpu", "spine_cpr")


def test_a_head_in_the_wrong_canonical_frame_is_refused(tmp_path):
    """The same three floats name a different place under `body_box`."""
    path = _checkpoint(tmp_path, "wrong_frame", frame="body_box")
    with pytest.raises(SystemExit, match="not interchangeable"):
        integrations.load_m3(path, "cpu", "spine_cpr")


def test_a_checkpoint_with_no_subject_record_is_refused(tmp_path):
    """Without it, "scored on unseen patients" is an assertion nobody can check."""
    path = _checkpoint(tmp_path, "anonymous")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    blob.pop("fitted_on")
    torch.save(blob, path)
    with pytest.raises(SystemExit, match="which subjects"):
        integrations.load_m3(path, "cpu", "spine_cpr")


def test_m3_coordinates_are_per_candidate_and_depend_on_the_action(tmp_path):
    """If they did not, M3 would rank every candidate in a fan identically."""
    _, model, stats, _ = integrations.load_m3(_checkpoint(tmp_path, "m3"), "cpu", "spine_cpr")
    torch.manual_seed(0)
    z_anchor = torch.randn(4, 16)                      # (P, D), one frame
    actions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    u = integrations.m3_coordinates(model, stats, z_anchor, actions, "cpu")
    assert u.shape == (3, 3)
    assert np.isfinite(u).all()
    spread = np.abs(u - u.mean(0)).max()
    assert spread > 1e-6, "the coordinate did not move with the action"


def test_arms_trained_on_different_populations_are_refused(tmp_path):
    """Two arms that differ in their patients are not a controlled comparison.

    Not hypothetical: the full-frame latent cache was still being built while the arms
    were being submitted, so a job started ten minutes later would have seen a larger
    population -- silently, with nothing in either output to show it.
    """
    a = integrations.load_m3(_checkpoint(tmp_path, "arm_a", fitted_on=("s0001", "s0002")),
                        "cpu", "spine_cpr")[3]
    b = integrations.load_m3(_checkpoint(tmp_path, "arm_b",
                                    fitted_on=("s0001", "s0002", "s0003")),
                        "cpu", "spine_cpr")[3]
    seen = integrations.same_population(None, "arm_a.pt", a)
    assert integrations.same_population(seen, "arm_a_again.pt", a) == seen
    with pytest.raises(SystemExit, match="not a controlled comparison"):
        integrations.same_population(seen, "arm_b.pt", b)


def test_the_same_population_in_another_order_is_still_the_same(tmp_path):
    """Cache directory listings are sorted; a checkpoint's list need not be."""
    seen = integrations.same_population(None, "a.pt", ["s0002", "s0001"])
    assert integrations.same_population(seen, "b.pt", ["s0001", "s0002"]) == seen


# -------------------------------------------------------------- atlas as an input ----

def test_a_released_checkpoint_is_bit_identical_with_the_default_proprio():
    """`proprio_dim=1` fed zeros must be the model it always was."""
    model = build()
    model.eval()
    visual, action, _ = window()
    assert torch.allclose(model(visual, action).predicted,
                          model(visual, action, proprio=torch.zeros(2, 3, 1)).predicted)


def test_the_input_arm_refuses_to_run_with_its_atlas_missing():
    """Zero-filling would score the arm with its one difference silently removed."""
    model = build(proprio_dim=3)
    visual, action, _ = window()
    with pytest.raises(ValueError, match="atlas-as-input"):
        model(visual, action)


def test_the_input_is_standardised_by_buffers_that_survive_a_round_trip():
    model = build(proprio_dim=3)
    model.set_proprio_normalisation(torch.tensor([0.5, 0.2, 0.6]),
                                    torch.tensor([0.1, 0.04, 0.33]))
    restored = build(proprio_dim=3)
    restored.load_state_dict(model.state_dict())
    model.eval(), restored.eval()
    visual, action, coord = window()
    assert torch.allclose(model(visual, action, proprio=coord).predicted,
                          restored(visual, action, proprio=coord).predicted)


def test_rollout_holds_the_plan_time_coordinate_across_imagined_frames():
    """Imagined frames have no measured coordinate; the one planned from is held."""
    model = build(proprio_dim=3)
    model.eval()
    visual, action, coord = window()
    held = coord[:, :1]
    out = model.rollout(visual[:, :1], action, proprio=held)
    assert out.shape == (2, 3, 4, 16)
    # A different held coordinate must change the imagination -- otherwise the input
    # is not reaching the predictor at all.
    other = model.rollout(visual[:, :1], action, proprio=held + 1.0)
    assert not torch.allclose(out, other)


def test_the_arm_is_read_off_what_the_checkpoint_records(tmp_path):
    def ckpt(name, **cfg):
        from deepusnav.models.world_model_data import ActionStats
        config = {"feature_dim": 16, "n_patches": 4, "n_frames": 3, "action_dim": 3,
                  "depth": 1, "heads": 2, "mlp_dim": 32, "dropout": 0.0, **cfg}
        path = tmp_path / f"{name}.pt"
        torch.save({"state_dict": LatentWorldModel(**config).state_dict(),
                    "config": config,
                    "action_stats": ActionStats(np.zeros(3), np.ones(3), ["s1"]).to_dict(),
                    "coord_frame": "spine_cpr" if (cfg.get("coord_dim")
                                                   or cfg.get("proprio_dim") == 3) else None,
                    "fitted_on": ["s1"]}, path)
        return path

    arm = lambda p: integrations.load_checkpoint(p, "cpu", "spine_cpr")[0]
    assert arm(ckpt("a")) == "baseline"
    assert arm(ckpt("b", coord_dim=3)) == "aux_coord"
    assert arm(ckpt("c", coord_dim=3, coord_detach=True)) == "control"
    assert arm(ckpt("d", proprio_dim=3)) == "input"
    assert arm(ckpt("e", proprio_dim=3, coord_dim=3)) == "input+aux_coord"


def test_a_frozen_head_can_read_any_checkpoint_and_the_input_changes_the_answer(tmp_path):
    from deepusnav.models.atlas_probe import PositionHead
    from deepusnav.models.world_model_data import ActionStats

    config = {"feature_dim": 16, "n_patches": 4, "n_frames": 3, "action_dim": 3,
              "depth": 1, "heads": 2, "mlp_dim": 32, "dropout": 0.0, "proprio_dim": 3}
    path = tmp_path / "input.pt"
    torch.save({"state_dict": LatentWorldModel(**config).state_dict(), "config": config,
                "action_stats": ActionStats(np.zeros(3), np.ones(3), ["s1"]).to_dict(),
                "coord_frame": "spine_cpr", "fitted_on": ["s1"]}, path)
    _, _, model, stats, _ = integrations.load_checkpoint(path, "cpu", "spine_cpr")
    head = PositionHead(16, hidden=8)                       # `pooled` representation
    torch.manual_seed(0)
    z = torch.randn(4, 16)
    actions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    u1 = integrations.predicted_coordinates(model, stats, z, actions, "cpu",
                                            head=head, rep="pooled",
                                            proprio=np.array([0.5, 0.2, 0.6]))
    u2 = integrations.predicted_coordinates(model, stats, z, actions, "cpu",
                                            head=head, rep="pooled",
                                            proprio=np.array([0.1, 0.9, 0.1]))
    assert u1.shape == (2, 3) and np.isfinite(u1).all()
    assert not np.allclose(u1, u2), "the input coordinate did not reach the prediction"


def test_the_input_arm_trains_when_the_batch_carries_coordinates_it_cannot_target():
    """A training job failed this way: `--input-coord` without `--aux-coord` opened the
    coordinate cache, the batch carried `coord`, and the model -- correctly -- refused a
    target it had no head for. The loop must hand the model a target only when the model can take one."""
    import importlib.util
    from pathlib import Path as P
    spec = importlib.util.spec_from_file_location(
        "twm", P(__file__).resolve().parents[1] / "scripts/train/train_world_model.py")
    twm = importlib.util.module_from_spec(spec); spec.loader.exec_module(twm)
    model = build(proprio_dim=3)
    visual, action, coord = window()
    batch = {"visual": visual, "action": action, "coord": coord,
             "proprio": coord[:, :1].expand(-1, 3, -1).contiguous()}
    class Loader(list):
        pass
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    total, aux = twm.run_epoch(model, [Loader([batch])], opt, "cpu",
                               shuffle_actions=False, shuffle_coords=False,
                               generator=torch.Generator())
    assert np.isfinite(total) and aux is None


def test_shuffle_coords_permutes_the_target_and_the_input_together():
    """The wrong-atlas control must break the frame-to-anatomy correspondence and nothing
    else. Permuting the target while leaving the proprio input honest -- or the reverse --
    would leave half the atlas in place and make the control weaker than the method it is
    supposed to bound."""
    import importlib.util
    from pathlib import Path as P
    spec = importlib.util.spec_from_file_location(
        "twm", P(__file__).resolve().parents[1] / "scripts/train/train_world_model.py")
    twm = importlib.util.module_from_spec(spec); spec.loader.exec_module(twm)
    seen = {}

    class Spy(torch.nn.Module):
        proprio_dim, coord_head = 3, object()

        def __call__(self, visual, action, proprio=None, coord=None):
            seen["proprio"], seen["coord"] = proprio, coord
            return type("O", (), {"loss": (visual * 0).sum().requires_grad_(),
                                  "coord_loss": None})()

    visual, action, coord = window()
    proprio = coord[:, :1].expand(-1, 3, -1).contiguous()
    batch = {"visual": visual, "action": action, "coord": coord, "proprio": proprio}

    class Loader(list):
        pass

    model = Spy()
    model.train = lambda: None
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.0)
    twm.run_epoch(model, [Loader([batch])], opt, "cpu", shuffle_actions=False,
                  shuffle_coords=True, generator=torch.Generator().manual_seed(0))
    # The same permutation on both, and it is a permutation: every row still present.
    order = [int((coord == row).all(dim=(-1, -2)).nonzero()[0]) for row in seen["coord"]]
    assert sorted(order) == list(range(len(coord))), "not a permutation of the batch"
    assert torch.equal(seen["proprio"], proprio[order]), "the input was not permuted with it"
