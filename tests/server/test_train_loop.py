import json
from pathlib import Path

import torch
from dexter_train.cli import main
from dexter_train.dataset import EPISODES_FILE, FRAMES_DIR, Episode
from dexter_train.trainer import Trainer, shuffle_episodes, train

from dexter_model.episode import PixelSize, TaskStatus
from dexter_server.runner import Fire, ModelRunner
from tests.server.support import jpeg as jpeg_bytes


def synthetic_episode(root, number=0):
    name = f"frame-{number}.jpg"
    (root / FRAMES_DIR).mkdir(exist_ok=True)
    frame = root / FRAMES_DIR / name
    frame.write_bytes(jpeg_bytes(number, (180, 240)))
    return Episode(
        task=f"click the target {number}",
        status=int(TaskStatus.COMPLETE),
        source_wh=(240, 180),
        frames=(f"{FRAMES_DIR}/{name}",) * 2,
        states=(
            (0.5, 0.5, 0.0, 0.0, 0.0),
            (0.5, 0.5, 0.0, 0.0, 0.0),
            (0.5, 0.5, 0.0, 0.0, 0.0),
        ),
        actions=torch.tensor([[0.4, 0.4, 0.0, 0.0, 0.0], [0.6, 0.6, 0.0, 0.0, 0.0]]),
        times=(0.0, 1 / 30, 2 / 30),
    )


def write_jsonl(root, episodes):
    with (root / EPISODES_FILE).open("w") as handle:
        for episode in episodes:
            handle.write(
                json.dumps(
                    {
                        "task": episode.task,
                        "status": episode.status,
                        "source_wh": list(episode.source_wh),
                        "frames": list(episode.frames),
                        "states": [list(row) for row in episode.states],
                        "actions": episode.actions.tolist(),
                        "times": list(episode.times),
                        "held": episode.held,
                    }
                )
                + "\n"
            )


def test_trainer_reduces_pointer_loss_on_a_fixed_batch(tiny_model, tmp_path):
    root = tmp_path / "episodes"
    root.mkdir()
    episodes = [synthetic_episode(root, number) for number in range(2)]
    write_jsonl(root, episodes)
    trainer = Trainer(tiny_model, device="cpu", lr=1e-4, episodes_root=root)
    first = trainer.step(episodes[0])
    for _ in range(10):
        parts = trainer.step(episodes[0])
    assert parts["pointer"] < first["pointer"]
    assert all(value == value for value in parts.values())


def test_trained_checkpoint_serves_actions(tiny_model, tmp_path):
    root = tmp_path / "episodes"
    root.mkdir()
    episodes = [synthetic_episode(root)]
    write_jsonl(root, episodes)
    out = tmp_path / "tuned"
    train(tiny_model, root, out, steps=2, lr=1e-4, device="cpu", log_every=1)
    runner = ModelRunner.load(out, "cpu", (PixelSize(240, 180),))
    fire = Fire(
        jpegs=[(root / name).read_bytes() for name in episodes[0].frames],
        states=[[0.5, 0.5, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0, 0.0]],
        times=[0.0, 1 / 30, 2 / 30],
        instruction_start=0,
        task=episodes[0].task,
    )
    result = runner.run(fire)
    assert len(result.actions) > 0
    assert 0.0 <= result.pointer_xy[0] <= 1.0


def test_cli_entry_exists():
    assert callable(main)


def test_trainer_freeze_vision_tower_only(tiny_model, tmp_path):
    root = tmp_path / "episodes-freeze"
    root.mkdir()
    write_jsonl(root, [synthetic_episode(root)])
    trainer = Trainer(tiny_model, device="cpu", lr=1e-4, episodes_root=root, freeze_vision=True)
    visual = trainer.policy.model.vlm_with_expert.vlm.model.visual
    assert all(not parameter.requires_grad for parameter in visual.parameters())
    assert any(parameter.requires_grad for parameter in trainer.policy.parameters())
    optimizer_parameters = {p for group in trainer.optimizer.param_groups for p in group["params"]}
    assert optimizer_parameters.isdisjoint(set(visual.parameters()))
    assert all(p.requires_grad for p in optimizer_parameters)


def test_shuffle_episodes_is_deterministic_and_mixes_order():
    episodes = [
        Episode(
            task=f"task {n}", status=1, source_wh=(240, 180), frames=(), states=(), actions=torch.zeros(4, 5), times=()
        )
        for n in range(20)
    ]
    first = shuffle_episodes(episodes, seed=0)
    second = shuffle_episodes(episodes, seed=0)
    assert first == second
    assert first != episodes
    assert sorted(e.task for e in first) == sorted(e.task for e in episodes)


def test_train_saves_intermediate_checkpoint_every_n_steps(tiny_model, tmp_path, monkeypatch):
    root = tmp_path / "episodes-save-every"
    root.mkdir()
    write_jsonl(root, [synthetic_episode(root)])
    out = tmp_path / "tuned-mid"
    save_calls = []
    monkeypatch.setattr(Trainer, "save", lambda self, target: save_calls.append(Path(target)))
    train(tiny_model, root, out, steps=4, lr=1e-4, device="cpu", save_every=2)
    assert save_calls == [out, out, out]


def test_trainer_full_training_with_freeze_disabled(tiny_model, tmp_path):
    root = tmp_path / "episodes-full"
    root.mkdir()
    write_jsonl(root, [synthetic_episode(root)])
    trainer = Trainer(tiny_model, device="cpu", lr=1e-4, episodes_root=root, freeze_vision=False)
    visual = trainer.policy.model.vlm_with_expert.vlm.model.visual
    assert any(parameter.requires_grad for parameter in visual.parameters())
