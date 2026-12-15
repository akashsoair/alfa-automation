"""BodyCam backside — extract vehicle_number from backside video via VLM at 1 FPS."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2

from alfa_automation.utils.config import load_config, repo_root
from alfa_automation.utils.vlm_client import VlmClient

# Schema keys from README.md — BodyCam backside
BACKSIDE_FIELDS = ("vehicle_number",)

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
    "You are a careful vehicle inspection extractor for inbound truck backside "
    "video frames. Always return one JSON object with every required key present. "
    "No markdown fences, no commentary, no extra keys."
)

USER_PROMPT = """Look at this BodyCam backside frame of a truck / vehicle.

Extract the fields below. Every key must appear — never omit a key.

Return exactly:
{
  "vehicle_number": null
}

Rules:
- vehicle_number: the vehicle registration / number plate text if readable
  (e.g. Indian plates like MH12AB1234). Prefer the plate on the vehicle backside.
  If unreadable or not visible, use null.
- Do not invent values. Unreadable / absent → null.
"""

# Local OpenAI-compatible VLM defaults for this camera (overridable via config).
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
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"No JSON object in VLM output: {text[:300]!r}")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("VLM JSON was not an object")
    return data


def _coerce_value(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return _coerce_value(raw.get("value"))
    text = str(raw).strip()
    if not text or text.lower() in {"null", "none", "n/a", "na"}:
        return None
    return text


def normalize_backside_result(raw: dict[str, Any]) -> dict[str, Any]:
    """Always return every BACKSIDE_FIELDS key; use null when not extracted."""
    out: dict[str, Any] = {}
    for key in BACKSIDE_FIELDS:
        out[key] = _coerce_value(raw.get(key))
    return out


def _merge_vlm_cfg(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    out.update(overlay)
    return out


class BodyCamBackside:
    """Sample backside video at 1 FPS, dump frames + per-frame JSON via VLM."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
        vlm: VlmClient | None = None,
    ):
        self.config = config if config is not None else load_config(config_path)
        cam = self.config.get("cameras", {}).get("bodycam_backside", {})
        self.folder_name = cam.get("folder", "bodycam_backside")
        self.sample_fps = float(cam.get("sample_fps", 1.0))
        self.raw_root = Path(self.config.get("paths", {}).get("raw_root", "data/raw"))
        out_root = self.config.get("paths", {}).get("outputs_root", "outputs/results")
        self.outputs_root = Path(out_root)

        if vlm is not None:
            self.vlm = vlm
        else:
            global_vlm = dict(self.config.get("vlm", {}))
            camera_vlm = dict(cam.get("vlm", {}))
            # Prefer camera override, else local openai_chat defaults for this stage.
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

    def list_videos(self, exp_name: str) -> list[Path]:
        folder = self.exp_dir(exp_name)
        if not folder.is_dir():
            raise FileNotFoundError(f"BodyCam backside folder not found: {folder}")
        videos: list[Path] = []
        for pattern in VIDEO_GLOBS:
            videos.extend(folder.glob(pattern))
        return sorted({p.resolve() for p in videos if p.is_file()})

    def _out_dir(self, exp_name: str, video_stem: str) -> Path:
        dest = self._abs(self.outputs_root) / exp_name / "bodycam_backside" / video_stem
        dest.mkdir(parents=True, exist_ok=True)
        return dest

    def extract_frame(
        self,
        image_path: str | Path,
        *,
        frame_index: int | None = None,
        timestamp_s: float | None = None,
    ) -> dict[str, Any]:
        """Hit the VLM on one dumped backside frame."""
        path = Path(image_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Frame not found: {path}")

        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"Failed to read frame: {path}")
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
        fields = normalize_backside_result(_parse_json_object(text))

        return {
            "frame": str(path),
            "frame_index": frame_index,
            "timestamp_s": timestamp_s,
            "image_size": {"width": width, "height": height},
            "fields": fields,
        }

    def process_video(
        self,
        video_path: str | Path,
        *,
        exp_name: str,
        sample_fps: float | None = None,
    ) -> dict[str, Any]:
        """
        Sample video at ``sample_fps`` (default 1), dump each frame + JSON, call VLM.

        Writes under:
          outputs/results/<exp>/bodycam_backside/<video_stem>/
            frames/frame_000001.jpg
            frames/frame_000001.json
            summary.json
        """
        path = Path(video_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")

        fps_target = float(sample_fps if sample_fps is not None else self.sample_fps)
        if fps_target <= 0:
            raise ValueError("sample_fps must be > 0")

        out_dir = self._out_dir(exp_name, path.stem)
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
                # Fallback when POS_MSEC is unreliable: use frame count / src_fps.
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

                result = self.extract_frame(
                    frame_path,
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
        sample_fps: float | None = None,
        video: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Process one video path or every video under data/raw/<exp>/bodycam_backside/."""
        if video is not None:
            return [
                self.process_video(
                    video, exp_name=exp_name, sample_fps=sample_fps
                )
            ]
        results: list[dict[str, Any]] = []
        for vid in self.list_videos(exp_name):
            results.append(
                self.process_video(vid, exp_name=exp_name, sample_fps=sample_fps)
            )
        return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run BodyCam backside VLM extraction at 1 FPS for an experiment."
    )
    parser.add_argument(
        "--exp",
        required=True,
        help="Experiment name under data/raw/ (e.g. exp_1)",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Optional single video path (skips folder scan)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional config JSON path (default: configs/default.json)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Sample rate in frames per second (default: 1.0)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write aggregate JSON",
    )
    args = parser.parse_args()

    cam = BodyCamBackside(config_path=args.config)
    payload = cam.run_exp(args.exp, sample_fps=args.fps, video=args.video)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
