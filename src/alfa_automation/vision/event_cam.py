"""EventCam — extract unload item_count / items from eventcam table/front views via VLM."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import cv2

from alfa_automation.utils.config import camera_vlm_config, load_config, repo_root
from alfa_automation.utils.frames import frame_index_from_path, list_frame_groups
from alfa_automation.utils.progress import StageProgress, count_sampled_frames
from alfa_automation.utils.results import prepare_result_run, resolve_result_id
from alfa_automation.utils.timing import elapsed_s, start_timer
from alfa_automation.utils.vlm_client import VlmClient
from alfa_automation.vision.field_values import (
    coerce_container_condition,
    coerce_dry_ice,
    coerce_qr_code,
    coerce_seal_integrity,
    decode_qr_code,
    fill_absent,
    is_absent,
)

IMAGE_GLOBS = (
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.webp",
    "*.bmp",
    "*.JPG",
    "*.JPEG",
    "*.PNG",
    "*.WEBP",
    "*.BMP",
)

VIDEO_GLOBS = (
    "*.mp4",
    "*.mov",
    "*.avi",
    "*.mkv",
    "*.webm",
    "*.MP4",
    "*.MOV",
    "*.AVI",
    "*.MKV",
    "*.WEBM",
)

SYSTEM_PROMPT = (
    "You are a careful unload inspection extractor for EventCam views of items "
    "laid on a table / front area. Inspect the whole package, including corners, "
    "edges, flaps, and cardboard, not only the printed label. Always return one "
    "JSON object with every required key present. No markdown fences, no "
    "commentary, no extra keys."
)

USER_PROMPT = """Look at this EventCam frame/image of inbound unload items on a
table or front area.

Before deciding seal_integrity and container_condition, inspect the whole
visible package: corners, edges, flaps, tape, cardboard, and any other face
or side of the box. Damage can appear anywhere on the box, not only on the
label or near the seal. A clean printed label does not mean the box is intact.
The example values below are only a JSON shape; do not copy INTACT or OK
unless the package itself is undamaged.

Extract the unload inspection fields below. Every key must appear — never omit a key.

Return exactly:
{
  "item_count": "ABSENT",
  "data_logger_num": "ABSENT",
  "dry_ice_cold_dogs": "ABSENT",
  "items": [
    {
      "qr_code": "ABSENT",
      "seal_integrity": "ABSENT",
      "container_condition": "ABSENT",
      "batch_num": "ABSENT",
      "mfg_date": "ABSENT",
      "exp_retest_date": "ABSENT",
      "net_qty": "ABSENT",
      "label_details": "ABSENT"
    }
  ]
}

Rules:
- item_count: how many distinct packages / bags / containers are clearly visible.
  Prefer counting separate units on the table / floor / front area.
- data_logger_num: data logger number if a cold-chain logger is visible.
  MUST be "NA" when the goods are clearly not cold-chain. Else "ABSENT" if not visible.
- dry_ice_cold_dogs: MUST be exactly "PRESENT", "ABSENT", or "NA".
  Use "PRESENT" / "ABSENT" only for cold-chain unloads. Use "NA" when not
  cold-chain. "ABSENT" only if cold-chain status is unclear.
- items: one object per counted item when possible (length should match
  item_count when set). If too many to detail individually, still set
  item_count accurately and include as many item entries as you can describe.
  - qr_code: decoded 2D barcode / QR payload if a code is found and readable.
    If no QR / barcode is found or it cannot be read, MUST be "ABSENT".
  - seal_integrity: package / seal condition. MUST be exactly "INTACT" or
    "DAMAGED". Use "DAMAGED" if the seal or pack is torn, open, broken,
    crushed, split, missing, or tampered, including a torn, crushed, or
    split box corner, edge, flap, or any other damaged area of the box.
    Use "INTACT" only after checking the whole visible box and finding no
    such damage. A readable label is not enough for INTACT.
  - container_condition: MUST use only these tokens: "OK", "DAMAGE", "LEAK",
    "WET", "DIRTY". Use "DAMAGE" if the box / bag / drum is torn, crushed,
    dented, split, or has a damaged corner, edge, flap, or any other damaged
    area. Use "OK" only when none of the defects are visible. If several
    defects apply, join them with comma+space in this order:
    "DAMAGE, LEAK, WET, DIRTY".
  - batch_num: vendor mfg batch / lot no. if readable on the container.
  - mfg_date: manufacturing date as printed on the container.
  - exp_retest_date: expiry or retest date as printed on the container.
  - net_qty: net quantity printed on that container (number + unit if shown).
  - label_details: brief readable label / product / bag text if visible from
    this view; "ABSENT" if not readable.
- Do not invent values. Unreadable / absent → "ABSENT".
- If nothing useful is visible, use item_count: 0 and items: [].
"""

def _parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    candidates = [text]
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        candidates.append(match.group(0))
    depth = 0
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : i + 1])
                start = None

    errors: list[str] = []
    for cand in candidates:
        for attempt in (cand, re.sub(r",\s*}", "}", re.sub(r",\s*]", "]", cand))):
            try:
                data = json.loads(attempt)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError as exc:
                errors.append(str(exc))
    raise ValueError(
        f"No JSON object in VLM output: {text[:400]!r} ({'; '.join(errors[:2])})"
    )


def _coerce_value(raw: Any, *, keep_na: bool = False) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return _coerce_value(raw.get("value"), keep_na=keep_na)
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none"}:
        return None
    if text.lower() in {"n/a", "na"}:
        return "NA" if keep_na else None
    return text


EVENT_ITEM_FIELDS = (
    "qr_code",
    "seal_integrity",
    "container_condition",
    "batch_num",
    "mfg_date",
    "exp_retest_date",
    "net_qty",
    "label_details",
)


def _coerce_int(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float) and raw.is_integer():
        return int(raw)
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na"}:
        return None
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def normalize_eventcam_result(raw: dict[str, Any]) -> dict[str, Any]:
    """Always return unload checklist keys for EventCam."""
    items_raw = raw.get("items", [])
    items: list[dict[str, Any]] = []
    if isinstance(items_raw, dict):
        items_raw = [items_raw]
    if isinstance(items_raw, list):
        for entry in items_raw:
            if not isinstance(entry, dict):
                continue
            item = {key: _coerce_value(entry.get(key)) for key in EVENT_ITEM_FIELDS}
            item["qr_code"] = coerce_qr_code(entry.get("qr_code"))
            # Legacy aliases from older prompts / labels.
            if is_absent(item["batch_num"]):
                item["batch_num"] = _coerce_value(entry.get("batch_no"))
            if is_absent(item["exp_retest_date"]):
                item["exp_retest_date"] = _coerce_value(
                    entry.get("exp_date") or entry.get("retest_date")
                )
            item["seal_integrity"] = coerce_seal_integrity(entry.get("seal_integrity"))
            item["container_condition"] = coerce_container_condition(
                entry.get("container_condition")
            )
            items.append(fill_absent(item))

    item_count = _coerce_int(raw.get("item_count"))
    if item_count is None:
        item_count = len(items) if items else None
    elif item_count < 0:
        item_count = None

    return fill_absent(
        {
            "item_count": item_count,
            "data_logger_num": _coerce_value(raw.get("data_logger_num"), keep_na=True),
            "dry_ice_cold_dogs": coerce_dry_ice(raw.get("dry_ice_cold_dogs")),
            "items": items,
        }
    )


class EventCam:
    """Extract README unload schema from EventCam images or 1-FPS video frames."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
        vlm: VlmClient | None = None,
    ):
        self.config = config if config is not None else load_config(config_path)
        cam = self.config.get("cameras", {}).get("eventcam", {})
        self.folder_name = cam.get("folder", "eventcam")
        # Video: one frame every 2 seconds.
        self.sample_fps = float(cam.get("sample_fps", 0.5))
        self.raw_root = Path(self.config.get("paths", {}).get("raw_root", "data/raw"))
        out_root = self.config.get("paths", {}).get("outputs_root", "outputs/results")
        self.outputs_root = Path(out_root)

        if vlm is not None:
            self.vlm = vlm
        else:
            self.vlm = VlmClient(camera_vlm_config(self.config, "eventcam"))

    def _abs(self, path: Path) -> Path:
        return path if path.is_absolute() else repo_root() / path

    def exp_dir(self, exp_name: str) -> Path:
        return self._abs(self.raw_root) / exp_name / self.folder_name

    def list_images(self, exp_name: str) -> list[Path]:
        folder = self.exp_dir(exp_name)
        if not folder.is_dir():
            raise FileNotFoundError(f"EventCam folder not found: {folder}")
        images: list[Path] = []
        for pattern in IMAGE_GLOBS:
            images.extend(folder.glob(pattern))
        return sorted({p.resolve() for p in images if p.is_file()})

    def list_videos(self, exp_name: str) -> list[Path]:
        folder = self.exp_dir(exp_name)
        if not folder.is_dir():
            raise FileNotFoundError(f"EventCam folder not found: {folder}")
        videos: list[Path] = []
        for pattern in VIDEO_GLOBS:
            videos.extend(folder.glob(pattern))
        return sorted({p.resolve() for p in videos if p.is_file()})

    def _result_dir(self, exp_name: str) -> Path:
        dest = self._abs(self.outputs_root) / resolve_result_id() / "eventcam"
        dest.mkdir(parents=True, exist_ok=True)
        return dest

    def extract(
        self,
        image_path: str | Path,
        *,
        exp_name: str | None = None,
        save_json: bool = True,
        frame_index: int | None = None,
        timestamp_s: float | None = None,
    ) -> dict[str, Any]:
        path = Path(image_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"Failed to read image: {path}")
        height, width = image_bgr.shape[:2]

        t0 = start_timer()
        text = self.vlm.generate_text(
            prompt=USER_PROMPT,
            image_paths=[path],
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=int(
                getattr(self.vlm, "defaults", {}).get("max_new_tokens", 2048)
            ),
            temperature=0.0,
        )
        fields = normalize_eventcam_result(_parse_json_object(text))
        decoded_qr = decode_qr_code(path)
        for item in fields.get("items") or []:
            if decoded_qr:
                item["qr_code"] = decoded_qr
            else:
                item["qr_code"] = coerce_qr_code(item.get("qr_code"))
            item["seal_integrity"] = coerce_seal_integrity(item.get("seal_integrity"))
        fields = fill_absent(fields)

        result: dict[str, Any] = {
            "image": str(path),
            "frame_index": frame_index,
            "timestamp_s": timestamp_s,
            "image_size": {"width": width, "height": height},
            "fields": fields,
            "elapsed_s": elapsed_s(t0),
            "json": None,
        }

        if save_json and exp_name:
            dest = self._result_dir(exp_name) / f"{path.stem}.json"
            dest.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            result["json"] = str(dest.resolve())

        return result

    def process_video(
        self,
        video_path: str | Path,
        *,
        exp_name: str,
        sample_fps: float | None = None,
        progress: StageProgress | None = None,
    ) -> dict[str, Any]:
        path = Path(video_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")

        t0 = start_timer()
        fps_target = float(sample_fps if sample_fps is not None else self.sample_fps)
        if fps_target <= 0:
            raise ValueError("sample_fps must be > 0")

        out_dir = self._result_dir(exp_name) / path.stem
        frames_dir = out_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        interval_s = 1.0 / fps_target
        next_t = 0.0
        sample_i = 0
        frame_results: list[dict[str, Any]] = []
        own_progress = progress is None
        if progress is None:
            progress = StageProgress(
                count_sampled_frames(path, fps_target), desc="eventcam"
            )

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                t_s = t_ms / 1000.0
                if t_s <= 0 and src_fps > 0:
                    frame_no = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
                    t_s = max(0.0, (frame_no - 1) / src_fps)
                if t_s + 1e-6 < next_t:
                    continue

                sample_i += 1
                stem = f"frame_{sample_i:06d}"
                frame_path = frames_dir / f"{stem}.jpg"
                if not cv2.imwrite(str(frame_path), frame):
                    raise RuntimeError(f"Failed to write frame: {frame_path}")

                # Write JSON next to frame (override result dir temporarily).
                result = self.extract(
                    frame_path,
                    exp_name=None,
                    save_json=False,
                    frame_index=sample_i,
                    timestamp_s=round(t_s, 3),
                )
                json_path = frames_dir / f"{stem}.json"
                json_path.write_text(
                    json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                result["json"] = str(json_path.resolve())
                frame_results.append(result)
                progress.update(current=stem)
                next_t += interval_s
            if own_progress:
                progress.close()
        except Exception:
            if own_progress:
                progress.close(status="failed")
            raise
        finally:
            cap.release()

        summary = {
            "video": str(path),
            "exp_name": exp_name,
            "sample_fps": fps_target,
            "source_fps": src_fps or None,
            "frame_count": len(frame_results),
            "elapsed_s": elapsed_s(t0),
            "output_dir": str(out_dir.resolve()),
            "frames": frame_results,
        }
        summary_path = out_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary["summary_json"] = str(summary_path.resolve())
        return summary

    def process_frames(
        self,
        frame_paths: list[Path],
        *,
        exp_name: str,
        stem: str,
        sample_fps: float | None = None,
        progress: StageProgress | None = None,
    ) -> dict[str, Any]:
        """Run VLM on already dumped EventCam frames."""
        if not frame_paths:
            raise ValueError("frame_paths is empty")
        t0 = start_timer()
        fps_target = float(sample_fps if sample_fps is not None else self.sample_fps)
        out_dir = self._result_dir(exp_name) / stem
        frames_dir = out_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        own_progress = progress is None
        if progress is None:
            progress = StageProgress(len(frame_paths), desc="eventcam")
        frame_results: list[dict[str, Any]] = []
        try:
            for i, src in enumerate(frame_paths, 1):
                index = frame_index_from_path(src, i)
                dest = frames_dir / f"frame_{index:06d}.jpg"
                shutil.copy2(src, dest)
                timestamp_s = round((index - 1) / fps_target, 3) if fps_target > 0 else None
                result = self.extract(
                    dest,
                    exp_name=None,
                    save_json=False,
                    frame_index=index,
                    timestamp_s=timestamp_s,
                )
                json_path = frames_dir / f"frame_{index:06d}.json"
                json_path.write_text(
                    json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                result["json"] = str(json_path.resolve())
                frame_results.append(result)
                progress.update(current=dest.name)
            if own_progress:
                progress.close()
        except Exception:
            if own_progress:
                progress.close(status="failed")
            raise
        summary = {
            "video": str(frame_paths[0].parent.resolve()),
            "exp_name": exp_name,
            "sample_fps": fps_target,
            "source_fps": None,
            "frame_count": len(frame_results),
            "elapsed_s": elapsed_s(t0),
            "output_dir": str(out_dir.resolve()),
            "frames": frame_results,
            "source": "frames",
        }
        summary_path = out_dir / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary["summary_json"] = str(summary_path.resolve())
        return summary

    def run_exp(
        self,
        exp_name: str,
        *,
        save_json: bool = True,
        sample_fps: float | None = None,
    ) -> dict[str, Any]:
        """Process EventCam images and videos under data/raw/<exp>/eventcam/."""
        t0 = start_timer()
        images = self.list_images(exp_name)
        videos = self.list_videos(exp_name)
        frame_groups = [] if videos else list_frame_groups(self.exp_dir(exp_name))
        fps_target = float(sample_fps if sample_fps is not None else self.sample_fps)
        total = (
            len(images)
            + sum(count_sampled_frames(video, fps_target) for video in videos)
            + sum(len(frames) for _stem, frames in frame_groups)
        )
        progress = StageProgress(total, desc="eventcam")
        image_results = []
        video_results = []
        try:
            for image in images:
                image_results.append(
                    self.extract(image, exp_name=exp_name, save_json=save_json)
                )
                progress.update(current=image.name)
            for video in videos:
                video_results.append(
                    self.process_video(
                        video,
                        exp_name=exp_name,
                        sample_fps=sample_fps,
                        progress=progress,
                    )
                )
            for stem, frames in frame_groups:
                video_results.append(
                    self.process_frames(
                        frames,
                        exp_name=exp_name,
                        stem=stem,
                        sample_fps=sample_fps,
                        progress=progress,
                    )
                )
            progress.close()
        except Exception:
            progress.close(status="failed")
            raise
        payload = {
            "exp_name": exp_name,
            "images": image_results,
            "videos": video_results,
        }
        if save_json:
            images_timing = [
                {
                    "image": Path(r.get("image") or "").name,
                    "elapsed_s": r.get("elapsed_s"),
                }
                for r in image_results
            ]
            for video in video_results:
                for fr in video.get("frames") or []:
                    images_timing.append(
                        {
                            "image": Path(fr.get("image") or fr.get("frame") or "").name,
                            "elapsed_s": fr.get("elapsed_s"),
                        }
                    )
            timing = {
                "stage": "eventcam",
                "elapsed_s": elapsed_s(t0),
                "image_count": len(images_timing),
                "images": images_timing,
            }
            dest = self._result_dir(exp_name) / "timing.json"
            dest.write_text(
                json.dumps(timing, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return payload


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run EventCam VLM extraction; one JSON per image/frame."
    )
    parser.add_argument("--exp", required=True, help="Experiment name under data/raw/")
    parser.add_argument("--image", default=None, help="Optional single image path")
    parser.add_argument("--video", default=None, help="Optional single video path")
    parser.add_argument("--config", default=None, help="Optional config JSON path")
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Video sample FPS (default: 0.5, one frame every 2 seconds)",
    )
    parser.add_argument(
        "--result",
        default=None,
        help="Result folder name under outputs/results/ (default: <exp>_YYYYMMDD_HHMMSS)",
    )
    args = parser.parse_args()

    result_id = prepare_result_run(args.exp, args.result, config=load_config(args.config) if args.config else None)
    print(f"result_id: {result_id}")
    cam = EventCam(config_path=args.config)
    if args.image:
        payload: Any = cam.extract(args.image, exp_name=args.exp, save_json=True)
    elif args.video:
        payload = cam.process_video(
            args.video, exp_name=args.exp, sample_fps=args.fps
        )
    else:
        payload = cam.run_exp(args.exp, save_json=True, sample_fps=args.fps)

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
