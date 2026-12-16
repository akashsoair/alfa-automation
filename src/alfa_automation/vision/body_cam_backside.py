"""BodyCam backside — extract vehicle_number from backside video via VLM (1 frame / 2s)."""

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
from alfa_automation.vision.field_values import fill_absent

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
  "vehicle_number": "ABSENT"
}

Rules:
- vehicle_number: the vehicle registration / number plate text if readable
  (e.g. Indian plates like MH12AB1234). Prefer the plate on the vehicle backside.
  If unreadable or not visible, use "ABSENT".
- Do not invent values. Unreadable / absent → "ABSENT".
"""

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
    """Always return every BACKSIDE_FIELDS key; use ABSENT when not extracted."""
    out: dict[str, Any] = {}
    for key in BACKSIDE_FIELDS:
        out[key] = _coerce_value(raw.get(key))
    return fill_absent(out)


class BodyCamBackside:
    """Sample backside video every 2 seconds, dump frames + per-frame JSON via VLM."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
        vlm: VlmClient | None = None,
    ):
        self.config = config if config is not None else load_config(config_path)
        cam = self.config.get("cameras", {}).get("bodycam_backside", {})
        self.folder_name = cam.get("folder", "bodycam_backside")
        self.sample_fps = float(cam.get("sample_fps", 0.5))
        self.raw_root = Path(self.config.get("paths", {}).get("raw_root", "data/raw"))
        out_root = self.config.get("paths", {}).get("outputs_root", "outputs/results")
        self.outputs_root = Path(out_root)

        if vlm is not None:
            self.vlm = vlm
        else:
            self.vlm = VlmClient(camera_vlm_config(self.config, "bodycam_backside"))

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
        dest = (
            self._abs(self.outputs_root)
            / resolve_result_id()
            / "bodycam_backside"
            / video_stem
        )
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
        fields = normalize_backside_result(_parse_json_object(text))

        return {
            "frame": str(path),
            "frame_index": frame_index,
            "timestamp_s": timestamp_s,
            "image_size": {"width": width, "height": height},
            "fields": fields,
            "elapsed_s": elapsed_s(t0),
        }

    def process_video(
        self,
        video_path: str | Path,
        *,
        exp_name: str,
        sample_fps: float | None = None,
    ) -> dict[str, Any]:
        """
        Sample video at ``sample_fps`` (default 0.5), dump each frame + JSON, call VLM.

        Writes under:
          outputs/results/<exp>/bodycam_backside/<video_stem>/
            frames/frame_000001.jpg
            frames/frame_000001.json
            summary.json
        """
        path = Path(video_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Video not found: {path}")

        t0 = start_timer()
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
        total = count_sampled_frames(path, fps_target)
        progress = StageProgress(total, desc="bodycam_backside")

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
                progress.update(current=stem)
                next_t += interval_s
            progress.close()
        except Exception:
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
    ) -> dict[str, Any]:
        """Run VLM on already dumped frames when the source video is absent."""
        if not frame_paths:
            raise ValueError("frame_paths is empty")
        t0 = start_timer()
        fps_target = float(sample_fps if sample_fps is not None else self.sample_fps)
        out_dir = self._out_dir(exp_name, stem)
        frames_dir = out_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        progress = StageProgress(len(frame_paths), desc="bodycam_backside")
        frame_results: list[dict[str, Any]] = []
        try:
            for i, src in enumerate(frame_paths, 1):
                index = frame_index_from_path(src, i)
                dest = frames_dir / f"frame_{index:06d}.jpg"
                shutil.copy2(src, dest)
                timestamp_s = round((index - 1) / fps_target, 3) if fps_target > 0 else None
                result = self.extract_frame(
                    dest, frame_index=index, timestamp_s=timestamp_s
                )
                json_path = frames_dir / f"frame_{index:06d}.json"
                json_path.write_text(
                    json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                result["json"] = str(json_path.resolve())
                frame_results.append(result)
                progress.update(current=dest.name)
            progress.close()
        except Exception:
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
        sample_fps: float | None = None,
        video: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Process videos, or pre-dumped frames when no video is present."""
        if video is not None:
            return [
                self.process_video(
                    video, exp_name=exp_name, sample_fps=sample_fps
                )
            ]
        results: list[dict[str, Any]] = []
        videos = self.list_videos(exp_name)
        if videos:
            for vid in videos:
                results.append(
                    self.process_video(vid, exp_name=exp_name, sample_fps=sample_fps)
                )
            return results
        for stem, frames in list_frame_groups(self.exp_dir(exp_name)):
            results.append(
                self.process_frames(
                    frames, exp_name=exp_name, stem=stem, sample_fps=sample_fps
                )
            )
        return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run BodyCam backside VLM extraction at 1 frame every 2 seconds."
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
        help="Sample rate in frames per second (default: 0.5, one frame every 2 seconds)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write aggregate JSON",
    )
    parser.add_argument(
        "--result",
        default=None,
        help="Result folder name under outputs/results/ (default: <exp>_YYYYMMDD_HHMMSS)",
    )
    args = parser.parse_args()

    result_id = prepare_result_run(args.exp, args.result, config=load_config(args.config) if args.config else None)
    print(f"result_id: {result_id}")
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
