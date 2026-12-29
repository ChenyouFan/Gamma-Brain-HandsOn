"""Serve Gamma-Brain action chunks to the official HandsOn physical EEF52 HTTP client."""

import logging
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gamma_brain.dataloader.geometry import CAMERAS, decode_actions
from gamma_brain.deploy.denoise_schedule import schedule_sync
from gamma_brain.deploy.handson_adapter import prepare_observation
from gamma_brain.deploy.model_loader import WEIGHTS, load_from_checkpoint_dir

DENOISE_STEPS = 10
POLICY_SEED = 42
LOG = logging.getLogger(__name__)


def conditions_from_packet(packet, contract, video_stride):
    # Only read the public policy inputs. The native HTTP envelope also carries
    # task identity, simulator seed and request number.
    prompt = packet["prompt"]
    if prompt.shape != () or prompt.dtype.kind not in "US":
        raise ValueError("Expected a scalar instruction")
    prompt = prompt.item()
    if isinstance(prompt, bytes):
        prompt = prompt.decode("utf-8")
    if not prompt.strip():
        raise ValueError("Empty HandsOn instruction")
    views = []
    for name in CAMERAS:
        rgb = packet[name]
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"Expected {name} as one HxWx3 uint8 RGB frame")
        views.append(Image.fromarray(rgb))
    width, height = contract["front_resolution"]
    canvas = Image.new("RGB", (len(CAMERAS) * width, height))
    for i, view in enumerate(views):
        canvas.paste(view.resize((width, height), Image.Resampling.BILINEAR), (i * width, 0))
    return {
        "observation": prepare_observation(packet["state"]),
        "prompt": prompt,
        "seed": POLICY_SEED,
        "clean_condition_images": [canvas],
        "num_frames": contract["horizon"] + 1,
        "video_num_frames": contract["horizon"] // video_stride + 1,
        "height": canvas.height,
        "width": canvas.width,
    }


class HandsOnPolicy:
    def __init__(
        self, checkpoint, text_cache, device, ode_steps=DENOISE_STEPS, seed_offset=0, seed_stride=1
    ):
        if (
            type(seed_stride) is not int
            or type(seed_offset) is not int
            or not 0 <= seed_offset < seed_stride
        ):
            raise ValueError("Expected integer seeds with 0 <= seed_offset < seed_stride")
        self._seed_offset = seed_offset
        self._seed_stride = seed_stride
        if ode_steps != DENOISE_STEPS:
            raise ValueError("The evaluated policy uses 10 synchronous steps")
        checkpoint = Path(checkpoint).absolute()
        if checkpoint.name != WEIGHTS:
            raise ValueError(f"Expected evaluated checkpoint {WEIGHTS}")
        backend = ("torch", "sdpa")
        LOG.info("Gamma-Brain device=%s DiT=%s V-JEPA=%s", device, *backend)
        cfg, architecture = load_from_checkpoint_dir(
            checkpoint.parent, device=device, text_embedding_dir=text_cache
        )
        vb, data = cfg.model.video_backbone, cfg.dataloader
        self.model = architecture
        self.schedule = schedule_sync(vb.shift_video, cfg.model.action_backbone.shift_action)
        self.contract = architecture.repr_contract
        self.video_stride = int(data.video_stride)
        self.lock = threading.Lock()
        self._call_counter = 0
        self.metadata = {
            "dit_backend": backend[0],
            "vjepa_backend": backend[1],
            "model": "gamma-brain",
            "checkpoint": checkpoint.name,
            "text_encoder": vb.text_encoder_type,
            "text_encoder_fingerprint": vb.text_embedding_fingerprint,
            "action_profile": self.contract["action_profile"],
            "action_normalization": self.contract["action_normalize_mode"],
            "per_horizon_xyz": data.per_horizon_xyz,
            "state_normalization": self.contract["state_normalize_mode"],
            "front_resolution": self.contract["front_resolution"],
            "wrist_resolution": self.contract["wrist_resolution"],
            "prediction_horizon": self.contract["horizon"],
            "action_horizon": self.contract["action_horizon"],
            "history_frames": self.contract["history_frames"],
            "history_stride": self.contract["history_stride"],
            "render_stride": self.contract["render_stride"],
            "denoise_mode": "sync",
            "denoise_steps": ode_steps,
            "policy_seed": POLICY_SEED,
            "noise_seed_mode": "increment_per_call",
            "uses_task_identifier": False,
            "uses_simulator_seed": False,
            "uses_request_index": False,
        }

    @torch.inference_mode()
    def generate(self, conditions):
        chunk = self.model.generate(conditions, self.schedule)
        if chunk.shape != (self.contract["horizon"], 58):
            raise ValueError("Expected a complete compact58 chunk")
        actions = decode_actions(chunk, conditions["observation"]["raw_state"])
        if actions.shape != (self.contract["horizon"], 52) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite decoded world-palm EEF52 chunk")
        return actions[: self.contract["action_horizon"]]

    def predict(self, packet):
        conditions = conditions_from_packet(packet, self.contract, self.video_stride)
        with self.lock:
            conditions["seed"] = POLICY_SEED + self._seed_offset + self._seed_stride * self._call_counter
            self._call_counter += 1
            return self.generate(conditions)
