from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Iterable, Sequence

import numpy as np


def _venv_cuda_lib_dirs(venv_dir: Path) -> list[str]:
    lib_dirs = list((venv_dir / "lib").glob("python*/site-packages/nvidia/*/lib"))
    return [str(p) for p in lib_dirs if p.is_dir()]


def ensure_venv_cuda_ld_library_path() -> None:
    """Ensure pip-installed CUDA/cuDNN libs are discoverable by the dynamic loader.

    Notes:
    - onnxruntime loads provider shared libs (CUDA/TRT) via dlopen.
    - On some systems the loader won't reliably pick up LD_LIBRARY_PATH changes
      made after process start, so we self-reexec once.
    """
    candidates: list[Path] = []
    venv = os.environ.get("VIRTUAL_ENV", "")
    if venv:
        candidates.append(Path(venv))
    # Works even when calling <venv>/bin/python without "activate"
    candidates.append(Path(sys.prefix))

    repo_root = Path(__file__).resolve().parents[1]
    candidates.append(repo_root / ".venv")

    venv_dir: Path | None = None
    for c in candidates:
        try:
            if c.exists() and (c / "pyvenv.cfg").is_file():
                venv_dir = c
                break
        except Exception:
            continue
    if venv_dir is None:
        return

    cuda_libs = _venv_cuda_lib_dirs(venv_dir)
    if not cuda_libs:
        return

    current = os.environ.get("LD_LIBRARY_PATH", "")
    current_parts = [p for p in current.split(":") if p]
    if all(p in current_parts for p in cuda_libs):
        return

    if os.environ.get("_RLDEPLOY2ORIN_LD_REEXEC", "") == "1":
        return

    os.environ["_RLDEPLOY2ORIN_LD_REEXEC"] = "1"
    os.environ["LD_LIBRARY_PATH"] = ":".join(cuda_libs + current_parts)
    os.execv(sys.executable, [sys.executable] + sys.argv)


def _resolve_provider_chain(provider: str, available: Sequence[str]) -> list[str]:
    pref = (provider or "auto").strip().lower()

    if pref in {"tensorrt", "trt"}:
        primary = "TensorrtExecutionProvider"
    elif pref in {"cuda", "gpu"}:
        primary = "CUDAExecutionProvider"
    elif pref in {"cpu"}:
        primary = "CPUExecutionProvider"
    elif pref in {"auto", ""}:
        if "TensorrtExecutionProvider" in available:
            primary = "TensorrtExecutionProvider"
        elif "CUDAExecutionProvider" in available:
            primary = "CUDAExecutionProvider"
        else:
            primary = "CPUExecutionProvider"
    else:
        raise ValueError(f"Unknown provider={provider!r}. Use auto|tensorrt|cuda|cpu.")

    chain = [primary]
    if primary != "CPUExecutionProvider":
        chain.append("CPUExecutionProvider")

    chain = [p for p in chain if p in set(available)]
    if not chain:
        chain = ["CPUExecutionProvider"]
    return chain


@dataclass(frozen=True)
class ObsNorm:
    mean: np.ndarray  # (obs_dim,)
    std: np.ndarray  # (obs_dim,)

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        return (obs - self.mean) / self.std


def load_obs_norm(stats_path: str | None, obs_dim: int) -> ObsNorm:
    mean = np.zeros(int(obs_dim), dtype=np.float32)
    std = np.ones(int(obs_dim), dtype=np.float32)

    if not stats_path:
        return ObsNorm(mean=mean, std=std)

    p = Path(stats_path)
    if not p.exists():
        return ObsNorm(mean=mean, std=std)

    try:
        stats = np.load(str(p))
        mean = np.asarray(stats["obs_mean"], dtype=np.float32).reshape(-1)
        var = np.asarray(stats["obs_var"], dtype=np.float32).reshape(-1)
        if mean.shape != (int(obs_dim),) or var.shape != (int(obs_dim),):
            raise ValueError(
                f"Stats shape mismatch: expected ({obs_dim},), got mean={mean.shape}, var={var.shape}"
            )
        std = np.sqrt(var + 1e-8, dtype=np.float32)
    except Exception:
        mean = np.zeros(int(obs_dim), dtype=np.float32)
        std = np.ones(int(obs_dim), dtype=np.float32)

    std = np.asarray(std, dtype=np.float32)
    std = np.where(std > 0.0, std, 1.0).astype(np.float32)
    return ObsNorm(mean=mean, std=std)


class OnnxPolicy:
    def __init__(
        self,
        *,
        model_path: str,
        stats_path: str | None = None,
        provider: str = "auto",
        strict_provider: bool = False,
        session_options=None,
    ) -> None:
        if (provider or "auto").strip().lower() not in {"cpu"}:
            ensure_venv_cuda_ld_library_path()
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "onnxruntime is required. Install onnxruntime-gpu (CUDA/TRT) or onnxruntime (CPU)."
            ) from exc

        self.model_path = str(model_path)
        self.stats_path = str(stats_path) if stats_path is not None else None
        self.provider = str(provider)
        self.strict_provider = bool(strict_provider)

        available = ort.get_available_providers()
        providers = _resolve_provider_chain(provider, available)

        so = session_options if session_options is not None else ort.SessionOptions()
        self.session = ort.InferenceSession(self.model_path, providers=providers, sess_options=so)

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if not inputs or not outputs:
            raise ValueError(f"Invalid ONNX model (missing inputs/outputs): {self.model_path}")

        self.input_name = str(inputs[0].name)
        self.output_name = str(outputs[0].name)
        self.obs_dim = int(inputs[0].shape[1])
        self.act_dim = int(outputs[0].shape[1])

        self.norm = load_obs_norm(self.stats_path, self.obs_dim)

        if self.strict_provider:
            requested = providers[0] if providers else "CPUExecutionProvider"
            active = set(self.session.get_providers())
            if requested not in active:
                raise RuntimeError(f"Requested provider {requested} but session providers are {sorted(active)}")

    @property
    def providers(self) -> list[str]:
        return list(self.session.get_providers())

    def predict(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim == 1:
            obs_b = obs.reshape(1, -1)
        elif obs.ndim == 2:
            obs_b = obs
        else:
            raise ValueError(f"Expected obs shape (obs_dim,) or (B,obs_dim), got {obs.shape}")

        if obs_b.shape[1] != self.obs_dim:
            raise ValueError(f"obs_dim mismatch: expected {self.obs_dim}, got {obs_b.shape[1]}")

        obs_n = self.norm.normalize(obs_b)
        out = self.session.run([self.output_name], {self.input_name: obs_n})[0]
        act = np.asarray(out, dtype=np.float32)
        if act.shape[-1] != self.act_dim:
            raise ValueError(f"act_dim mismatch: expected {self.act_dim}, got {act.shape}")
        return act[0] if obs.ndim == 1 else act


def first_available_provider(preferences: Iterable[str] = ("tensorrt", "cuda", "cpu")) -> str:
    try:
        import onnxruntime as ort
    except Exception:  # pragma: no cover
        return "cpu"

    available = set(ort.get_available_providers())
    for p in preferences:
        chain = _resolve_provider_chain(str(p), tuple(available))
        if chain and chain[0] in available:
            return str(p)
    return "cpu"
