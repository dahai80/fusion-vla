import argparse
import json
import logging
import random
import sys
from pathlib import Path

from PIL import Image

from dexter_train.dataset import EPISODES_FILE, FRAMES_DIR

log = logging.getLogger("dexter_train.osatlas")

STATUS_COMPLETE = 1
N_STATES = 60
BBOX_LEFT = 0
BBOX_TOP = 1
BBOX_RIGHT = 2
BBOX_BOTTOM = 3
JPEG_QUALITY = 90


def bbox_center(bbox: list[float]) -> tuple[float, float] | None:
    left, top, right, bottom = bbox[BBOX_LEFT : BBOX_BOTTOM + 1]
    if not all(0.0 <= value <= 1.0 for value in (left, top, right, bottom)):
        return None
    if right <= left or bottom <= top:
        return None
    return ((left + right) / 2.0, (top + bottom) / 2.0)


PASS_PARK_RADIUS = 0.1
SCREEN_CENTER = (0.5, 0.5)


def episode_states(center: tuple[float, float], index: int) -> list[list[float]]:
    if index % 2 == 0:
        parked = SCREEN_CENTER
    else:
        parked = (
            min(1.0, max(0.0, center[0] + random.gauss(0.0, PASS_PARK_RADIUS))),
            min(1.0, max(0.0, center[1] + random.gauss(0.0, PASS_PARK_RADIUS))),
        )
    return [[parked[0], parked[1], 0.0, 0.0, 0.0] for _ in range(N_STATES)]


def episode_payload(
    instruction: str,
    center: tuple[float, float],
    size: tuple[int, int],
    frame_ref: str,
    index: int,
) -> dict:
    point_x, point_y = center
    return {
        "task": instruction,
        "status": STATUS_COMPLETE,
        "source_wh": [size[0], size[1]],
        "frames": [frame_ref, frame_ref],
        "states": episode_states(center, index),
        "actions": [
            [point_x, point_y, 1.0, 0.0, 0.0],
            [point_x, point_y, 0.0, 0.0, 0.0],
            [point_x, point_y, 0.0, 0.0, 0.0],
            [point_x, point_y, 0.0, 0.0, 0.0],
        ],
        "times": [index / 30 for index in range(N_STATES)],
        "held": False,
    }


def convert_entry(entry: dict, images_root: Path, frames: Path, name: str, count: int, limit: int | None) -> list[str]:
    image_path = Path(images_root) / entry["img_filename"]
    if not image_path.is_file():
        log.warning("missing image %s, skipping %d elements", image_path, len(entry["elements"]))
        return []
    try:
        image = Image.open(image_path)
        image.load()
        image = image.convert("RGB")
    except OSError as error:
        log.warning("unreadable image %s (%s), skipping %d elements", image_path, error, len(entry["elements"]))
        return []
    width, height = image.size
    frame_ref = f"{FRAMES_DIR}/{name}"
    lines = []
    saved = False
    for index, element in enumerate(entry["elements"]):
        if limit is not None and count + len(lines) >= limit:
            break
        center = bbox_center(element["bbox"])
        if center is None:
            log.debug("skipping out-of-range bbox for %s", element["instruction"][:40])
            continue
        if not saved:
            image.save(frames / name, "JPEG", quality=JPEG_QUALITY)
            saved = True
        payload = episode_payload(element["instruction"], center, (width, height), frame_ref, index)
        lines.append(json.dumps(payload))
    return lines


def convert_osatlas(
    manifest_paths: list[Path],
    images_root: Path,
    out_root: Path,
    *,
    limit: int | None = None,
) -> int:
    frames = out_root / FRAMES_DIR
    frames.mkdir(parents=True, exist_ok=True)
    lines = []
    count = 0
    for manifest_path in manifest_paths:
        entries = json.loads(Path(manifest_path).read_text())
        for entry in entries:
            if limit is not None and count >= limit:
                break
            image_path = Path(images_root) / entry["img_filename"]
            name = f"osatlas-{image_path.stem}-{count:06d}.jpg"
            new_lines = convert_entry(entry, images_root, frames, name, count, limit)
            lines.extend(new_lines)
            count += len(new_lines)
            if count % 5000 < len(new_lines):
                log.info("converted %d episodes", count)
        if limit is not None and count >= limit:
            break
    if lines:
        (out_root / EPISODES_FILE).write_text("\n".join(lines) + "\n")
    log.info("wrote %d episodes to %s", count, out_root)
    return count


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        force=True,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    parser = argparse.ArgumentParser(
        prog="dexter-train-osatlas",
        description="convert OS-Atlas grounding manifests into pointing episodes",
    )
    parser.add_argument("--manifests", required=True, nargs="+", help="OS-Atlas *_splited.json files")
    parser.add_argument("--images", required=True, help="directory holding the referenced images")
    parser.add_argument("--out", required=True, help="output episode directory")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    count = convert_osatlas(
        [Path(p) for p in args.manifests],
        Path(args.images),
        Path(args.out),
        limit=args.limit,
    )
    log.info("done: %d episodes", count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
