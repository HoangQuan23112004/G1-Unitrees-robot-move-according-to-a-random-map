"""System 1: NaVILA / Qwen2.5-VL Video-VLA Action Grammar, History Buffer & QLoRA Dataset Recorder."""

from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


SYSTEM_PROMPT = (
    "You are an embodied Vision-Language-Action (VLA) navigation controller for a Unitree G1 "
    "humanoid robot exploring an unknown indoor office. You receive historical egocentric RGB frames "
    "(oldest to newest), the current RGB view, a navigation instruction, and safety feedback. "
    "Output exactly ONE atomic spatial action command from: "
    "MOVE_FORWARD(<meters>m), TURN_LEFT(<degrees>deg), TURN_RIGHT(<degrees>deg), "
    "STRAFE_LEFT(<meters>m), STRAFE_RIGHT(<meters>m), or STOP()."
)

ACTION_PATTERNS = {
    "MOVE_FORWARD": re.compile(r"MOVE_FORWARD\s*\(\s*([0-9]*\.?[0-9]+)\s*m?\s*\)", re.IGNORECASE),
    "TURN_LEFT": re.compile(r"TURN_LEFT\s*\(\s*([0-9]*\.?[0-9]+)\s*(?:deg)?\s*\)", re.IGNORECASE),
    "TURN_RIGHT": re.compile(r"TURN_RIGHT\s*\(\s*([0-9]*\.?[0-9]+)\s*(?:deg)?\s*\)", re.IGNORECASE),
    "STRAFE_LEFT": re.compile(r"STRAFE_LEFT\s*\(\s*([0-9]*\.?[0-9]+)\s*m?\s*\)", re.IGNORECASE),
    "STRAFE_RIGHT": re.compile(r"STRAFE_RIGHT\s*\(\s*([0-9]*\.?[0-9]+)\s*m?\s*\)", re.IGNORECASE),
    "STOP": re.compile(r"STOP\s*\(\s*\)", re.IGNORECASE),
}


def parse_vla_action(text: str) -> Tuple[str, Tuple[float, float, float]]:
    """Parse NaVILA-style VLA text output into canonical action string & nominal velocity (vx, vy, wz)."""
    m = ACTION_PATTERNS["MOVE_FORWARD"].search(text)
    if m:
        dist = float(np.clip(float(m.group(1)), 0.1, 1.5))
        vx = float(np.clip(dist / 1.2, 0.20, 0.60))
        return f"MOVE_FORWARD({dist:.2f}m)", (vx, 0.0, 0.0)

    m = ACTION_PATTERNS["TURN_LEFT"].search(text)
    if m:
        deg = float(np.clip(float(m.group(1)), 5.0, 90.0))
        wz = float(np.clip(np.radians(deg) / 0.8, 0.25, 0.75))
        return f"TURN_LEFT({int(round(deg))}deg)", (0.0, 0.0, wz)

    m = ACTION_PATTERNS["TURN_RIGHT"].search(text)
    if m:
        deg = float(np.clip(float(m.group(1)), 5.0, 90.0))
        wz = -float(np.clip(np.radians(deg) / 0.8, 0.25, 0.75))
        return f"TURN_RIGHT({int(round(deg))}deg)", (0.0, 0.0, wz)

    m = ACTION_PATTERNS["STRAFE_LEFT"].search(text)
    if m:
        dist = float(np.clip(float(m.group(1)), 0.1, 0.6))
        return f"STRAFE_LEFT({dist:.2f}m)", (0.0, 0.25, 0.0)

    m = ACTION_PATTERNS["STRAFE_RIGHT"].search(text)
    if m:
        dist = float(np.clip(float(m.group(1)), 0.1, 0.6))
        return f"STRAFE_RIGHT({dist:.2f}m)", (0.0, -0.25, 0.0)

    if ACTION_PATTERNS["STOP"].search(text):
        return "STOP()", (0.0, 0.0, 0.0)

    # Safe fallback if VLM output is malformed
    return "STOP()", (0.0, 0.0, 0.0)


def velocity_to_action_label(u_safe: Tuple[float, float, float], dt: float = 0.2) -> str:
    """Convert an executed safe velocity (vx, vy, wz) into a clean NaVILA training label (for DAgger/SFT)."""
    vx, vy, wz = u_safe
    if abs(vx) < 0.05 and abs(vy) < 0.05 and abs(wz) < 0.12:
        return "STOP()"
    if abs(wz) >= 0.30 and abs(vx) < 0.15:
        deg = int(round(np.clip(np.degrees(abs(wz) * 0.8), 15, 60)))
        return f"TURN_LEFT({deg}deg)" if wz > 0 else f"TURN_RIGHT({deg}deg)"
    if abs(vy) > abs(vx) and abs(vy) >= 0.12:
        dist = float(np.clip(abs(vy) * 1.0, 0.20, 0.40))
        return f"STRAFE_LEFT({dist:.2f}m)" if vy > 0 else f"STRAFE_RIGHT({dist:.2f}m)"
    dist = float(np.clip(max(0.25, vx * 1.2), 0.25, 0.75))
    return f"MOVE_FORWARD({dist:.2f}m)"


class SlowFastFrameBuffer:
    """Maintains compressed historical keyframes + latest frame (inspired by NaVILA & StreamVLN)."""

    def __init__(self, max_history: int = 4, sample_every: int = 4) -> None:
        self.max_history = max_history
        self.sample_every = sample_every
        self._step = 0
        self._history: deque[str] = deque(maxlen=max_history)

    def push_path(self, frame_path: str) -> List[str]:
        frames = list(self._history) + [frame_path]
        if self._step % self.sample_every == 0:
            self._history.append(frame_path)
        self._step += 1
        return frames


class VLADatasetRecorder:
    """Records (history_frames, instruction, safety_feedback) -> safe_action in Qwen2.5-VL JSONL format."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.samples: List[Dict[str, Any]] = []

    def add_sample(
        self,
        frame_paths: List[str],
        instruction: str,
        sub_goal: str,
        safety_reason: str,
        target_action: str,
    ) -> None:
        user_content: List[Dict[str, Any]] = [{"type": "image", "image": p} for p in frame_paths]
        prompt_text = (
            f"Global goal: {instruction}\n"
            f"Planner sub-goal hint: {sub_goal}\n"
            f"Safety status: {safety_reason}\n"
            f"Predict the next safe atomic action:"
        )
        user_content.append({"type": "text", "text": prompt_text})

        self.samples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": target_action},
                ]
            }
        )

    def save_jsonl(self, filename: str = "office_vla_sft.jsonl") -> Path:
        out_path = self.out_dir / filename
        with out_path.open("w", encoding="utf-8") as f:
            for item in self.samples:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return out_path
