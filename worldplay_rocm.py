"""Single-GPU PyTorch adapter for the HY-World 1.5 (WorldPlay) WAN-5B pipeline.

The upstream WAN pipeline is driven by ``torchrun`` on CUDA and needs
SageAttention. This module runs the same model code in one process on one
GPU and exposes it chunk by chunk, so a caller can pick the camera motion
of every chunk (4 latents, 16 frames) right before it is generated.
"""
from __future__ import annotations

import csv
import functools
import importlib.machinery
import math
import os
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch import nn

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "HY-WorldPlay"
MODELS_DIR = Path(os.environ.get("HY_WORLD_MODELS", ROOT / "models")).expanduser().resolve()

# Per-latent camera motion, same values as upstream hyvideo/generate.py.
MOVE_STEP = 0.08
TURN_STEP = np.deg2rad(3)
# Normalised intrinsics, same as upstream (fx = fy = 969.697 on a 1920x1080 sensor).
INTRINSIC = np.array(
    [
        [969.6969696969696 / 1920.0, 0.0, 0.5],
        [0.0, 969.6969696969696 / 1080.0, 0.5],
        [0.0, 0.0, 1.0],
    ]
)
# Upstream action vocabulary: one-hot (forward, backward, right, left) and
# (turn right, turn left, up, down) -> class index; label = move * 9 + turn.
_ONE_HOT_CLASS = {
    (0, 0, 0, 0): 0,
    (1, 0, 0, 0): 1,
    (0, 1, 0, 0): 2,
    (0, 0, 1, 0): 3,
    (0, 0, 0, 1): 4,
    (1, 0, 1, 0): 5,
    (1, 0, 0, 1): 6,
    (0, 1, 1, 0): 7,
    (0, 1, 0, 1): 8,
}
_POSE_KEYS = {
    "w": ("forward", 1),
    "s": ("forward", -1),
    "d": ("right", 1),
    "a": ("right", -1),
    "right": ("yaw", 1),
    "left": ("yaw", -1),
    "up": ("pitch", 1),
    "down": ("pitch", -1),
}
LATENTS_PER_CHUNK = 4
FPS = 16


@dataclass(frozen=True)
class Move:
    """Camera motion for one latent; every field is -1, 0 or 1."""

    forward: int = 0
    right: int = 0
    yaw: int = 0
    pitch: int = 0


@dataclass
class ChunkResult:
    index: int
    frames: np.ndarray  # uint8 [N, H, W, 3]
    denoise_seconds: float
    decode_seconds: float
    peak_vram_gib: float
    camera_position: list = field(default_factory=list)


def parse_pose(pose: str) -> list[Move]:
    """Parse an upstream pose string such as ``"w-7, right-4, d-4"`` into per-latent moves."""
    moves = []
    for command in filter(None, (part.strip() for part in pose.split(","))):
        key, _, count = command.partition("-")
        if key.strip() not in _POSE_KEYS or not count.strip().isdigit():
            raise ValueError(f"Invalid pose command {command!r}; expected e.g. 'w-4' or 'left-2'")
        name, sign = _POSE_KEYS[key.strip()]
        moves.extend([Move(**{name: sign})] * int(count))
    return moves


def load_scenes() -> dict[str, dict]:
    """Example start images and captions shipped with the upstream repo."""
    scenes = {}
    with open(UPSTREAM / "assets" / "test_case.csv", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            image = (UPSTREAM / row["image_name"]).resolve()
            if image.exists():
                scenes[image.stem] = {"image": str(image), "prompt": row["caption"]}
    return scenes


def _rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def advance_camera(c2w: np.ndarray, move: Move) -> np.ndarray:
    """Apply one latent of motion, in the same order as upstream generate_camera_trajectory_local."""
    pose = c2w.copy()
    if move.yaw:
        pose[:3, :3] = pose[:3, :3] @ _rot_y(move.yaw * TURN_STEP)
    if move.pitch:
        pose[:3, :3] = pose[:3, :3] @ _rot_x(move.pitch * TURN_STEP)
    if move.forward:
        pose[:3, 3] += pose[:3, :3] @ np.array([0, 0, move.forward * MOVE_STEP])
    if move.right:
        pose[:3, 3] += pose[:3, :3] @ np.array([move.right * MOVE_STEP, 0, 0])
    return pose


def action_label(previous_c2w: np.ndarray, c2w: np.ndarray) -> int:
    """Discrete action class of the step previous -> current, as in upstream pose_to_input."""
    relative = np.linalg.inv(previous_c2w) @ c2w
    move_one_hot = [0, 0, 0, 0]
    turn_one_hot = [0, 0, 0, 0]

    direction = relative[:3, 3]
    distance = np.linalg.norm(direction)
    if distance > 1e-4:
        angles = np.degrees(np.arccos((direction / distance).clip(-1.0, 1.0)))
        if angles[2] < 60:
            move_one_hot[0] = 1
        elif angles[2] > 120:
            move_one_hot[1] = 1
        if angles[0] < 60:
            move_one_hot[2] = 1
        elif angles[0] > 120:
            move_one_hot[3] = 1

    euler = Rotation.from_matrix(relative[:3, :3]).as_euler("xyz", degrees=True)
    if euler[1] > 5e-2:
        turn_one_hot[0] = 1
    elif euler[1] < -5e-2:
        turn_one_hot[1] = 1
    if euler[0] > 5e-2:
        turn_one_hot[2] = 1
    elif euler[0] < -5e-2:
        turn_one_hot[3] = 1

    return _ONE_HOT_CLASS[tuple(move_one_hot)] * 9 + _ONE_HOT_CLASS[tuple(turn_one_hot)]


def _sdpa_as_sageattn(q, k, v, tensor_layout="HND", is_causal=False, **_):
    if tensor_layout != "HND":
        raise ValueError(f"Unsupported tensor_layout {tensor_layout!r}")
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)


def _strip_conv3d(module, budget_bytes, x, weight, bias):
    kt, kh, kw = module.kernel_size
    t_out, h_out, w_out = x.shape[2] - kt + 1, x.shape[3] - kh + 1, x.shape[4] - kw + 1
    row_bytes = module.in_channels * kt * kh * kw * t_out * w_out * 4
    strips = math.ceil(h_out * row_bytes / budget_bytes)
    if strips <= 1:
        return F.conv3d(x, weight, bias)
    rows = math.ceil(h_out / strips)
    return torch.cat(
        [F.conv3d(x[:, :, :, top : top + rows + kh - 1], weight, bias) for top in range(0, h_out, rows)],
        dim=3,
    )


def bound_conv3d_workspace(model: nn.Module, budget_bytes: int = 2 << 30):
    """Run the model's unpadded stride-1 3D convolutions in horizontal strips.

    MIOpen sizes its conv3d workspace like a float32 im2col buffer, which is
    23 GiB for one Wan VAE decoder layer at 704x1280. Strips with a kernel-sized
    overlap compute the same result and keep the workspace under ``budget_bytes``.
    """
    for module in model.modules():
        if (
            isinstance(module, nn.Conv3d)
            and module.kernel_size[1] > 1
            and module.stride == (1, 1, 1)
            and module.padding == (0, 0, 0)
            and module.dilation == (1, 1, 1)
            and module.groups == 1
        ):
            module._conv_forward = functools.partial(_strip_conv3d, module, budget_bytes)


_bootstrapped = False


def _bootstrap():
    """Make the upstream WAN modules importable in one PyTorch process."""
    global _bootstrapped
    if _bootstrapped:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA or ROCm GPU visible to PyTorch")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This reference path requires BF16 support")
    if not (UPSTREAM / "wan").is_dir():
        raise FileNotFoundError(f"Upstream repo not found at {UPSTREAM}")
    for path in (str(UPSTREAM / "wan"), str(UPSTREAM)):
        if path not in sys.path:
            sys.path.insert(0, path)

    # Upstream reads these to decide it runs under torchrun; world size 1 keeps
    # every sequence-parallel code path a no-op.
    os.environ.update(WORLD_SIZE="1", RANK="0", LOCAL_RANK="0")
    # Upstream wraps every transformer block and the VAE decoder in torch.compile.
    # The context grows chunk by chunk, so each new shape stalls for minutes in the
    # compiler. Eager mode costs about 15% of VAE decode speed; override to compare.
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

    # SageAttention is a CUDA-only kernel; PyTorch SDPA computes the same attention.
    # diffusers probes for the real package at import time, so load it first.
    import diffusers  # noqa: F401

    sage = types.ModuleType("sageattention")
    sage.__spec__ = importlib.machinery.ModuleSpec("sageattention", None)
    sage.sageattn = _sdpa_as_sageattn
    sys.modules["sageattention"] = sage

    # Upstream platform detection needs NVML or amdsmi, and its ROCm/CPU classes
    # import a package that is not in the repo, so install a minimal GPU platform.
    # `distributed` resolves the platform while it is being imported, and
    # `platforms` imports `distributed`; a bare stand-in package lets `platforms`
    # load first so the platform is already set when `distributed` asks for it.
    stand_in = types.ModuleType("distributed")
    stand_in.__path__ = [str(UPSTREAM / "wan" / "distributed")]
    sys.modules["distributed"] = stand_in
    import platforms
    from platforms.interface import Platform, PlatformEnum

    class TorchPlatform(Platform):
        _enum = PlatformEnum.ROCM if torch.version.hip else PlatformEnum.CUDA
        device_name = "rocm" if torch.version.hip else "cuda"
        device_type = "cuda"
        dispatch_key = "CUDA"
        device_control_env_var = "CUDA_VISIBLE_DEVICES"

    platforms._current_platform = TorchPlatform()
    for name in [name for name in sys.modules if name.split(".")[0] == "distributed"]:
        del sys.modules[name]

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            backend="gloo", store=torch.distributed.HashStore(), rank=0, world_size=1
        )
    from distributed import maybe_init_distributed_environment_and_model_parallel

    maybe_init_distributed_environment_and_model_parallel(1, sp_size=1)
    _bootstrapped = True


class WorldPlayEngine:
    """Loads WorldPlay WAN-5B once and generates a world chunk by chunk."""

    def __init__(self, models_dir=MODELS_DIR, height=704, width=1280, log=print):
        _bootstrap()
        from wan.inference.helper import MyVAE
        from wan.inference.pipeline_wan_w_mem_relative_rope import WanPipeline
        from wan.models.dits.arwan_w_action_w_mem_relative_rope import WanTransformer3DModel
        from wan.models.par_vae.context_parallel.wrapper_vae import DistWrapper
        from wan.models.par_vae.tools import DistController

        models_dir = Path(models_dir)
        base = models_dir / "Wan2.2-TI2V-5B-Diffusers"
        worldplay = models_dir / "HY-WorldPlay"
        self.device = torch.device("cuda:0")
        self.height, self.width = height, width
        self.log = log
        dtype = torch.bfloat16

        began = time.time()
        vae = MyVAE.from_pretrained(base, subfolder="vae", torch_dtype=dtype).eval().requires_grad_(False)
        if torch.version.hip:
            bound_conv3d_workspace(vae)
        pipe = WanPipeline.from_pretrained(base, vae=vae, transformer=None, torch_dtype=dtype)
        pipe.dist_vae = DistWrapper(vae, DistController(0, 0, 1, None), None, 4)
        # The 11 GB text encoder, the transformer and the VAE do not fit a 32 GB
        # card together, so the encoder only visits the GPU to encode a prompt.
        self._text_encoder = pipe.text_encoder
        self._prompt_cache = {}
        pipe.text_encoder = None
        log(f"loaded VAE and text encoder in {time.time() - began:.1f}s")

        began = time.time()
        config = WanTransformer3DModel.load_config(worldplay / "wan_transformer")
        transformer = WanTransformer3DModel.from_config(config)
        transformer.add_discrete_action_parameters()
        transformer.load_state_dict(self._generator_weights(worldplay), strict=True)
        pipe.transformer = transformer.to(dtype=dtype).eval().requires_grad_(False)
        pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        log(f"loaded WorldPlay transformer in {time.time() - began:.1f}s")

        self._session = None

    def _generator_weights(self, worldplay: Path):
        """Return the distilled generator weights, caching a slim bf16 copy on first use.

        Upstream ships a 42 GB training checkpoint and loads it straight onto the
        GPU, which does not fit a 32 GB card. Only its ``generator`` entry is used.
        """
        from safetensors.torch import load_file, save_file

        slim = worldplay / "wan_distilled_model" / "generator_bf16.safetensors"
        if slim.exists():
            return load_file(slim)
        self.log("converting wan_distilled_model/model.pt (one-off, about a minute)")
        checkpoint = torch.load(
            worldplay / "wan_distilled_model" / "model.pt", map_location="cpu", weights_only=True
        )
        weights = {}
        for key, value in checkpoint["generator"].items():
            for prefix in ("model.", "_fsdp_wrapped_module."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            weights[key] = value.to(torch.bfloat16).contiguous()
        del checkpoint
        save_file(weights, slim)
        return weights

    @torch.no_grad()
    def _encode_prompt(self, prompt: str) -> torch.Tensor:
        if prompt not in self._prompt_cache:
            self.pipe.text_encoder = self._text_encoder.to(self.device)
            try:
                embeds, _ = self.pipe.encode_prompt(
                    prompt, do_classifier_free_guidance=False, max_sequence_length=512, device=self.device
                )
            finally:
                self.pipe.text_encoder = None
                self._text_encoder.to("cpu")
                torch.cuda.empty_cache()
            self._prompt_cache[prompt] = embeds
        return self._prompt_cache[prompt]

    def start(self, prompt: str, image_path: str | None = None, seed: int = 0, max_chunks: int = 60):
        """Begin a new world. ``max_chunks`` bounds its length (16 frames per chunk)."""
        if max_chunks < 1:
            raise ValueError("max_chunks must be at least 1")
        self._session = {
            "prompt_embeds": self._encode_prompt(prompt),
            "image_path": image_path,
            "seed": seed,
            "max_chunks": max_chunks,
            "chunk": 0,
            "c2w": np.eye(4),
        }

    @property
    def chunks_left(self) -> int:
        return 0 if self._session is None else self._session["max_chunks"] - self._session["chunk"]

    @torch.no_grad()
    def step(self, moves) -> ChunkResult:
        """Generate the next chunk.

        ``moves`` is one :class:`Move` applied to every latent of the chunk, or a
        list with one entry per moving latent (3 for the first chunk, whose first
        latent is the start view, and 4 afterwards).
        """
        session = self._session
        if session is None or self.chunks_left <= 0:
            raise RuntimeError("No active world or its length limit was reached; call start()")
        chunk = session["chunk"]
        moving = LATENTS_PER_CHUNK - 1 if chunk == 0 else LATENTS_PER_CHUNK
        if isinstance(moves, Move):
            moves = [moves] * moving
        if len(moves) != moving:
            raise ValueError(f"chunk {chunk} needs {moving} moves, got {len(moves)}")

        viewmats, labels = [], []
        if chunk == 0:
            viewmats.append(np.linalg.inv(session["c2w"]))
            labels.append(0)
        for move in moves:
            previous = session["c2w"]
            session["c2w"] = advance_camera(previous, move)
            viewmats.append(np.linalg.inv(session["c2w"]))
            labels.append(action_label(previous, session["c2w"]))

        if chunk == 0:
            torch.manual_seed(session["seed"])
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        began = time.time()
        self.pipe(
            prompt_embeds=session["prompt_embeds"],
            height=self.height,
            width=self.width,
            num_frames=session["max_chunks"] * LATENTS_PER_CHUNK * 4 - 3,
            guidance_scale=1.0,
            few_step=True,
            first_chunk_size=LATENTS_PER_CHUNK,
            return_dict=False,
            image_path=session["image_path"],
            use_memory=True,
            context_window_length=16,
            chunk_i=chunk,
            viewmats=torch.as_tensor(np.array(viewmats)).unsqueeze(0),
            Ks=torch.as_tensor(np.array([INTRINSIC] * LATENTS_PER_CHUNK)).unsqueeze(0),
            action=torch.as_tensor(labels).unsqueeze(0),
            output_type="latent",
        )
        torch.cuda.synchronize(self.device)
        denoise_seconds = time.time() - began

        # The attention cache (about 10 GiB once the context is full) is rebuilt at
        # the start of every chunk, so release it before the VAE needs the room.
        self.pipe.init_kv_cache()
        self.pipe.ctx["kv_cache"] = self.pipe._kv_cache
        self.pipe.ctx["kv_cache_neg"] = self.pipe._kv_cache_neg
        torch.cuda.empty_cache()

        began = time.time()
        frames = [self.pipe.decode_next_latent(output_type="pt") for _ in range(LATENTS_PER_CHUNK)]
        frames = torch.cat(frames, dim=1)[0]  # [N, 3, H, W] in [0, 1]
        frames = (frames.float().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        decode_seconds = time.time() - began

        session["chunk"] += 1
        return ChunkResult(
            index=chunk,
            frames=frames,
            denoise_seconds=denoise_seconds,
            decode_seconds=decode_seconds,
            peak_vram_gib=torch.cuda.max_memory_allocated(self.device) / 2**30,
            camera_position=session["c2w"][:3, 3].round(3).tolist(),
        )
