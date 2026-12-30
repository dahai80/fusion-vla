import json

import pytest
from dexter_train.dataset import EPISODES_FILE, FRAMES_DIR, load_episodes
from dexter_train.osatlas import convert_osatlas
from PIL import Image


def write_image(root, name, size=(320, 200)):
    Image.new("RGB", size, color=(30, 60, 90)).save(root / name, "PNG")


def write_manifest(root, entries):
    (root / "manifest.json").write_text(json.dumps(entries))


def sample_entry(image, elements):
    return {"img_filename": image, "elements": elements}


def element(instruction, bbox, data_type="AXButton"):
    return {"instruction": instruction, "bbox": bbox, "data_type": data_type}


def test_convert_osatlas_builds_center_pointer_episodes(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images, "shot.png")
    write_manifest(
        tmp_path,
        [sample_entry("shot.png", [element("click Save", [0.2, 0.3, 0.4, 0.5])])],
    )
    out = tmp_path / "episodes-out"
    count = convert_osatlas([tmp_path / "manifest.json"], images, out)
    assert count == 1
    episodes = load_episodes(out)
    assert episodes[0].task == "click Save"
    center = episodes[0].actions[-1, :2].tolist()
    assert center == pytest.approx([0.3, 0.4])


def test_convert_osatlas_skips_out_of_range_bboxes(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images, "shot.png")
    write_manifest(
        tmp_path,
        [
            sample_entry(
                "shot.png",
                [
                    element("bad", [0.2, 0.3, 1.4, 0.5]),
                    element("negative", [-0.1, 0.3, 0.4, 0.5]),
                    element("good", [0.2, 0.3, 0.4, 0.5]),
                ],
            )
        ],
    )
    out = tmp_path / "episodes-out"
    count = convert_osatlas([tmp_path / "manifest.json"], images, out)
    assert count == 1
    assert load_episodes(out)[0].task == "good"


def test_convert_osatlas_limits_episodes(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images, "shot.png")
    write_manifest(
        tmp_path,
        [
            sample_entry(
                "shot.png",
                [element(f"target {n}", [0.2, 0.3, 0.4, 0.5]) for n in range(5)],
            )
        ],
    )
    out = tmp_path / "episodes-out"
    count = convert_osatlas([tmp_path / "manifest.json"], images, out, limit=3)
    assert count == 3
    assert len(load_episodes(out)) == 3


def test_convert_osatlas_skips_truncated_image(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images, "good.png")
    (images / "bad.png").write_bytes((images / "good.png").read_bytes()[:50])
    write_manifest(
        tmp_path,
        [
            sample_entry("bad.png", [element("on bad", [0.2, 0.3, 0.4, 0.5])]),
            sample_entry("good.png", [element("on good", [0.2, 0.3, 0.4, 0.5])]),
        ],
    )
    out = tmp_path / "episodes-out"
    count = convert_osatlas([tmp_path / "manifest.json"], images, out)
    assert count == 1
    assert load_episodes(out)[0].task == "on good"


def test_convert_osatlas_states_simulate_two_pass_pointing(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images, "shot.png")
    write_manifest(
        tmp_path,
        [
            sample_entry(
                "shot.png",
                [
                    element("target one", [0.2, 0.3, 0.4, 0.5]),
                    element("target two", [0.6, 0.6, 0.7, 0.7]),
                ],
            )
        ],
    )
    out = tmp_path / "episodes-out"
    convert_osatlas([tmp_path / "manifest.json"], images, out)
    episodes = load_episodes(out)
    parked = [e for e in episodes if all(list(s[:2]) == list(e.states[0][:2]) for s in e.states)]
    assert len(parked) == len(episodes)
    centers = [e.states[0][:2] for e in parked]
    at_center = [c for c in centers if list(c) == [0.5, 0.5]]
    near_target = [c for c in centers if list(c) != [0.5, 0.5]]
    assert at_center, "expected some pass-1 episodes parked at screen center"
    assert near_target, "expected some pass-2 episodes parked near the target"
    for episode, center in zip(parked, centers, strict=True):
        if list(center) == [0.5, 0.5]:
            continue
        target = episode.actions[-1][:2]
        gap = ((center[0] - target[0]) ** 2 + (center[1] - target[1]) ** 2) ** 0.5
        assert gap <= 0.2


def test_convert_osatlas_missing_image_is_skipped(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_manifest(
        tmp_path,
        [sample_entry("missing.png", [element("click Save", [0.2, 0.3, 0.4, 0.5])])],
    )
    out = tmp_path / "episodes-out"
    count = convert_osatlas([tmp_path / "manifest.json"], images, out)
    assert count == 0
    assert not (out / EPISODES_FILE).exists()


def test_convert_osatlas_writes_frames_under_frames_dir(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    write_image(images, "shot.png")
    write_manifest(tmp_path, [sample_entry("shot.png", [element("go", [0.2, 0.3, 0.4, 0.5])])])
    out = tmp_path / "episodes-out"
    convert_osatlas([tmp_path / "manifest.json"], images, out)
    episodes = load_episodes(out)
    assert (out / episodes[0].frames[0]).exists()
    assert episodes[0].frames[0].startswith(FRAMES_DIR)
