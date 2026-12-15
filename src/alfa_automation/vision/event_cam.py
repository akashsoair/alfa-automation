"""EventCam — extract unload item_count / items from eventcam table/front views via VLM."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2

from alfa_automation.utils.config import load_config, repo_root
from alfa_automation.utils.vlm_client import VlmClient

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
    "laid on a table / front area. Always return one JSON object with every "
    "required key present. No markdown fences, no commentary, no extra keys."
)

USER_PROMPT = """Look at this EventCam frame/image of inbound unload items on a
table or front area.

Extract the unload inspection fields below. Every key must appear — never omit a key.

Return exactly:
{
  "item_count": null,
  "items": [
    {
      "seal_integrity": null,
      "label_details": null
    }
  ]
}

Rules:
- item_count: how many distinct packages / bags / items are clearly visible.
  Prefer counting separate units on the table / floor / front area.
- items: one object per counted item when possible (length should match
  item_count when set). If too many to detail individually, still set
  item_count accurately and include as many item entries as you can describe.
  - seal_integrity: short seal/tape status if visible from this wider view
    (e.g. "intact", "broken", "missing"); null if not visible.
  - label_details: brief readable label / product / bag text if visible from
    this view; null if not readable.
- Do not invent values. Unreadable / absent → null.
- If nothing useful is visible, use item_count: 0 and items: [].
"""

DEFAULT_LOCAL_VLM = {
    "base_url": "http://127.0.0.1:8000",
    "api_style": "openai_chat",
    "chat_path": "/v1/chat/completions",
    "docs_url": "http://127.0.0.1:8000/docs",
    "model": "Qwen3-VL-32B-Instruct",
    "timeout_s": 300,
    "max_new_tokens": 2048,
    "max_side": 1024,
    "temperature": 0.0,
    "top_p": 1.0,
}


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


def _coerce_value(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return _coerce_value(raw.get("value"))
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na"}:
        return None
    return text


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
    """Always return item_count + items[{seal_integrity, label_details}]."""
    items_raw = raw.get("items", [])
    items: list[dict[str, Any]] = []
    if isinstance(items_raw, dict):
        items_raw = [items_raw]
    if isinstance(items_raw, list):
        for entry in items_raw:
            if not isinstance(entry, dict):
                continue
            items.append(
                {
                    "seal_integrity": _coerce_value(entry.get("seal_integrity")),
                    "label_details": _coerce_value(entry.get("label_details")),
                }
            )

    item_count = _coerce_int(raw.get("item_count"))
    if item_count is None:
        item_count = len(items) if items else None
    elif item_count < 0:
        item_count = None

    return {
        "item_count": item_count,
        "items": items,
    }


def _merge_vlm_cfg(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    out.update(overlay)
    return out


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
        self.sample_fps = float(cam.get("sample_fps", 1.0))
        self.raw_root = Path(self.config.get("paths", {}).get("raw_root", "data/raw"))
        out_root = self.config.get("paths", {}).get("outputs_root", "outputs/results")
        self.outputs_root = Path(out_root)

        if vlm is not None:
            self.vlm = vlm
        else:
            global_vlm = dict(self.config.get("vlm", {}))
            camera_vlm = dict(cam.get("vlm", {}))
            if camera_vlm:
                vlm_cfg = _merge_vlm_cfg(global_vlm, camera_vlm)
            elif str(global_vlm.get("api_style", "")).lower() in {
                "openai_chat",
                "chat",
                "openai",
            }:
                vlm_cfg = global_vlm
            else:
                vlm_cfg = dict(DEFAULT_LOCAL_VLM)
            self.vlm = VlmClient(vlm_cfg)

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
        dest = self._abs(self.outputs_root) / exp_name / "eventcam"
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

        result: dict[str, Any] = {
            "image": str(path),
            "frame_index": frame_index,
            "timestamp_s": timestamp_s,
            "image_size": {"width": width, "height": height},
            "fields": fields,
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
    ) -> dict[str, Any]:
        path = Path(video_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")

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
                next_t += interval_s
        finally:
            cap.release()

        summary = {
            "video": str(path),
            "exp_name": exp_name,
            "sample_fps": fps_target,
            "source_fps": src_fps or None,
            "frame_count": len(frame_results),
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

    def run_exp(
        self,
        exp_name: str,
        *,
        save_json: bool = True,
        sample_fps: float | None = None,
    ) -> dict[str, Any]:
        """Process EventCam images and videos under data/raw/<exp>/eventcam/."""
        image_results = [
            self.extract(image, exp_name=exp_name, save_json=save_json)
            for image in self.list_images(exp_name)
        ]
        video_results = [
            self.process_video(video, exp_name=exp_name, sample_fps=sample_fps)
            for video in self.list_videos(exp_name)
        ]
        return {
            "exp_name": exp_name,
            "images": image_results,
            "videos": video_results,
        }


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
        help="Video sample FPS (default: 1.0)",
    )
    args = parser.parse_args()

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
