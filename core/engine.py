import io
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import soundfile as sf
import soxr

from .runtime import (
    DeviceConfigurationError,
    build_engine_kwargs,
    parse_int_env,
    parse_precision_env,
    resolve_device,
)

logger = logging.getLogger("vienueTTS_server.engine")

SAMPLE_RATE = 48000

# 23 Builtin Preset Voice Catalog
BUILTIN_PRESET_METADATA = [
    {"name": "Minh Đức", "gender": "male", "description": "Nam · Bắc · Phong cách tin tức"},
    {"name": "Phạm Tuyên", "gender": "male", "description": "Nam · Bắc · Phong cách tự nhiên"},
    {"name": "Thái Sơn", "gender": "male", "description": "Nam · Nam · Phong cách kể chuyện"},
    {"name": "Xuân Vĩnh", "gender": "male", "description": "Nam · Bắc · Phong cách tự nhiên"},
    {"name": "Thanh Bình", "gender": "male", "description": "Nam · Bắc · Phong cách kể chuyện"},
    {"name": "Trúc Ly", "gender": "female", "description": "Nữ · Bắc · Phong cách tự nhiên"},
    {"name": "Ngọc Linh", "gender": "female", "description": "Nữ · Bắc · Phong cách kể chuyện"},
    {"name": "Đoan Trang", "gender": "female", "description": "Nữ · Bắc · Phong cách tự nhiên"},
    {"name": "Mai Anh", "gender": "female", "description": "Nữ · Bắc · Phong cách tin tức"},
    {"name": "Thục Đoan", "gender": "female", "description": "Nữ · Nam · Phong cách kể chuyện"},
    {"name": "Minh Triết", "gender": "male", "description": "Nam · Nam · Phong cách tin tức"},
    {"name": "Thùy Dung", "gender": "female", "description": "Nữ · Nam · Phong cách tin tức"},
    {"name": "Quang Sơn", "gender": "male", "description": "Nam · Trung · Phong cách tự nhiên"},
    {"name": "Ngọc Trân", "gender": "female", "description": "Nữ · Trung · Phong cách tự nhiên"},
    {"name": "Mỹ Duyên", "gender": "female", "description": "Nữ · Nam · Phong cách đọc truyện"},
    {"name": "Quỳnh Anh", "gender": "female", "description": "Nữ · Bắc · Phong cách đọc truyện"},
    {"name": "Đức Trí", "gender": "male", "description": "Nam · Nam · Phong cách đọc truyện"},
    {"name": "Kim Thanh", "gender": "female", "description": "Nữ · Nam · Phong cách đọc truyện"},
    {"name": "Ngọc Huyền", "gender": "female", "description": "Nữ · Bắc · Giọng đọc tự nhiên"},
    {"name": "Adam", "gender": "male", "description": "Nam · Nam · Giọng đọc tự nhiên"},
    {"name": "Mạnh Dũng", "gender": "male", "description": "Nam · Bắc · Phong cách tự nhiên"},
    {"name": "Minh Quân", "gender": "male", "description": "Nam · Bắc · Phong cách tự nhiên"},
    {"name": "Anh Khôi", "gender": "male", "description": "Nam · Bắc · Phong cách kể chuyện"},
]


def slugify_voice_name(text: str) -> str:
    """Convert Vietnamese voice name to URL/API friendly slug (e.g. 'Minh Đức' -> 'minh_duc')."""
    normalized = unicodedata.normalize("NFD", text)
    stripped = re.sub(r"[\u0300-\u036f]", "", normalized)
    replaced = stripped.replace("đ", "d").replace("Đ", "D")
    cleaned = re.sub(r"[^\w\s-]", "", replaced).strip().lower()
    return re.sub(r"[-\s]+", "_", cleaned)


def float32_to_pcm16(audio: np.ndarray, sample_rate: int = 48000) -> bytes:
    if audio is None or len(audio) == 0:
        return b""
    clipped = np.clip(audio, -1.0, 1.0)
    int16_arr = (clipped * 32767.0).astype(np.int16)
    return int16_arr.tobytes()


def mock_synthesis_enabled() -> bool:
    return os.getenv("ALLOW_MOCK_SYNTHESIS", "").strip().lower() in ("1", "true", "yes")


def _voice_from_npz(npz) -> Dict[str, Any]:
    if "speaker_emb" not in npz:
        raise ValueError("Tệp .npz giọng clone thiếu trường speaker_emb.")
    emb = npz["speaker_emb"].astype(np.float32)
    if emb.size == 0 or not np.isfinite(emb).all():
        raise ValueError("speaker_emb trong tệp .npz giọng clone không hợp lệ.")
    codes = npz["codes"].astype(np.int64) if "codes" in npz else None
    return {"speaker_emb": emb, "codes": codes}


def load_custom_voice(ref_npz_bytes: Optional[bytes], ref_npz_path: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse a cloned-voice reference, raising ValueError (a 400) when it is unusable.

    Returns None when no reference was supplied, i.e. a preset voice is meant.
    """
    if ref_npz_bytes:
        try:
            with io.BytesIO(ref_npz_bytes) as bio, np.load(bio, allow_pickle=False) as npz:
                return _voice_from_npz(npz)
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Dữ liệu .npz giọng clone không đọc được: {e}") from e
    if ref_npz_path:
        if not Path(ref_npz_path).is_file():
            raise ValueError("Tệp .npz giọng clone không tồn tại trên worker.")
        try:
            with np.load(ref_npz_path, allow_pickle=False) as npz:
                return _voice_from_npz(npz)
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Tệp .npz giọng clone không đọc được: {e}") from e
    return None


def wav_from_float32(audio: np.ndarray, sample_rate: int = 48000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class ModelEngineService:
    def __init__(self):
        self._engine = None
        # Serializes model loading: concurrent first requests would otherwise
        # each construct a full engine.
        self._load_lock = threading.Lock()
        # The worker always runs v3 Turbo. VIENEU_MODE is intentionally gone;
        # old deployments that still set it only get a warning (see below).
        self.engine_mode = "v3turbo"
        self.precision = parse_precision_env()
        self.threads = parse_int_env("VIENEU_THREADS", 8)
        self.max_concurrency = parse_int_env("VIENEU_MAX_CONCURRENCY", 0)
        self.device_requested = (os.getenv("VIENEU_DEVICE", "auto") or "auto").strip().lower()
        self.device = "cpu"
        self.runtime = "onnx"
        self.dtype = "auto"
        self.device_error: Optional[str] = None
        self._slug_to_name: Dict[str, str] = {}
        self._voices_cache: List[Dict[str, Any]] = []
        self._init_env_paths()
        self._resolve_runtime()
        if os.getenv("VIENEU_MODE"):
            logger.warning(
                "VIENEU_MODE is deprecated and ignored; v3turbo is always used."
            )
        self._init_voice_catalog()

    def _resolve_runtime(self):
        """Resolve VIENEU_DEVICE without crashing process import.

        An explicit cuda/cuda:N request that cannot be honoured is stored in
        ``device_error`` and surfaced by main.lifespan (fail-fast) and health.
        ``auto`` always falls back to CPU.
        """
        try:
            self.device = resolve_device(self.device_requested)
            self.runtime = "pytorch" if self.device.startswith("cuda") else "onnx"
            self.device_error = None
            visible = os.getenv("NVIDIA_VISIBLE_DEVICES", "").strip().lower()
            if self.device == "cpu" and self.device_requested == "auto" and visible not in ("", "void"):
                logger.warning(
                    "A GPU is visible, but CUDA is not usable in this image/runtime; "
                    "running on CPU. Use the -cuda image and check the NVIDIA driver/toolkit."
                )
        except DeviceConfigurationError as exc:
            self.device = "cpu"
            self.runtime = "onnx"
            self.device_error = str(exc)
            logger.error("Runtime configuration error: %s", exc)

    def _init_env_paths(self):
        # 1. Models directory & HF_HOME synchronization
        hf_home_env = os.getenv("HF_HOME")
        models_dir_env = os.getenv("VIENEU_MODELS_DIR")

        if hf_home_env:
            models_dir = Path(hf_home_env)
        elif models_dir_env:
            models_dir = Path(models_dir_env)
        elif Path("/app/data/models").exists():
            models_dir = Path("/app/data/models")
        elif Path("models").exists():
            models_dir = Path("models")
        elif Path("data/models").exists():
            models_dir = Path("data/models")
        else:
            models_dir = Path.home() / ".cache" / "huggingface" / "hub"

        try:
            models_dir.mkdir(parents=True, exist_ok=True)
            resolved_path = str(models_dir.resolve())
            os.environ.setdefault("HF_HOME", resolved_path)
            os.environ.setdefault("VIENEU_MODELS_DIR", resolved_path)
            # Disable symlinks in Hugging Face cache to ensure .onnx and .data stay in same folder on Linux
            os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
            os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        except Exception:
            pass

        # 2. HF_HUB_OFFLINE controls whether downloading from Hugging Face is allowed (0 = allow, 1 = offline only)
        if "HF_HUB_OFFLINE" in os.environ:
            val = os.environ["HF_HUB_OFFLINE"].strip().lower()
            if val in ("1", "true", "yes"):
                os.environ["HF_HUB_OFFLINE"] = "1"
            else:
                os.environ["HF_HUB_OFFLINE"] = "0"

        # 3. Optional local vieneu source path override for dev/debugging
        src_dir_env = os.getenv("VIENEU_SRC_DIR")
        src_path = None
        if src_dir_env and Path(src_dir_env).exists():
            src_path = Path(src_dir_env)
        elif Path("/app/vieneu_src").exists() and (Path("/app/vieneu_src/vieneu").exists() or Path("/app/vieneu_src/factory.py").exists()):
            src_path = Path("/app/vieneu_src")
        elif Path("vieneu_src").exists():
            src_path = Path("vieneu_src")

        if src_path and src_path.exists() and str(src_path.resolve()) not in sys.path:
            sys.path.insert(0, str(src_path.resolve()))

    def _init_voice_catalog(self):
        """Build voice lookup maps and cache list."""
        self._voices_cache = []
        self._slug_to_name = {}

        # Look for voices_v3_turbo.json in package or vieneu assets
        json_path = None
        candidate_paths = [
            Path("/app/vieneu_src/vieneu/assets/voices_v3_turbo.json"),
            Path("vieneu_src/vieneu/assets/voices_v3_turbo.json"),
            Path("assets/voices_v3_turbo.json"),
        ]
        try:
            import vieneu
            candidate_paths.append(Path(vieneu.__file__).parent / "assets" / "voices_v3_turbo.json")
        except Exception:
            pass

        for p in candidate_paths:
            if p.exists():
                json_path = p
                break

        presets_raw = {}
        if json_path and json_path.exists():
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                presets_raw = data.get("presets", {})
            except Exception as e:
                logger.warning(f"Error reading voices JSON: {e}")

        # Merge with built-in metadata list
        if presets_raw:
            for name, meta in presets_raw.items():
                slug = slugify_voice_name(name)
                self._slug_to_name[slug] = name
                self._slug_to_name[name.lower()] = name
                self._slug_to_name[name] = name
                self._voices_cache.append({
                    "id": slug,
                    "name": name,
                    "description": meta.get("description", ""),
                    "gender": meta.get("gender", "unknown"),
                    "style": meta.get("style", "tu_nhien"),
                    "sample_rate": SAMPLE_RATE,
                    "is_builtin": True,
                })
        else:
            for item in BUILTIN_PRESET_METADATA:
                name = item["name"]
                slug = slugify_voice_name(name)
                self._slug_to_name[slug] = name
                self._slug_to_name[name.lower()] = name
                self._slug_to_name[name] = name
                self._voices_cache.append({
                    "id": slug,
                    "name": name,
                    "description": item["description"],
                    "gender": item["gender"],
                    "style": "tu_nhien",
                    "sample_rate": SAMPLE_RATE,
                    "is_builtin": True,
                })

    def _dereference_model_symlinks(self, directory: Optional[Path] = None):
        """
        On Linux/Docker, huggingface_hub uses symlinks to blobs/, which causes ONNX Runtime
        to reject split models (vieneu_prefill.onnx & vieneu_backbone_shared.data) with:
        'External data path validation failed: Error: External data path escapes model directory'.
        This method automatically dereferences existing symlinks in the snapshot cache,
        replacing each symlink with a direct copy of its target file so all files reside in the same folder.
        """
        if directory is None:
            hf_home = os.getenv("HF_HOME")
            directory = Path(hf_home) if hf_home else Path("/app/data/models")
        if not directory.exists():
            return
        dereferenced_count = 0
        try:
            for root, _, files in os.walk(directory):
                for f in files:
                    file_path = Path(root) / f
                    if file_path.is_symlink():
                        suffix = file_path.suffix.lower()
                        if suffix in (".onnx", ".data", ".npz", ".json", ".bin") or f.endswith(".data"):
                            try:
                                target = file_path.resolve()
                                if target.exists() and target.is_file():
                                    file_path.unlink()
                                    shutil.copy2(target, file_path)
                                    dereferenced_count += 1
                                    logger.info(f"🔧 [SYMLINK RESOLVED] Dereferenced model symlink to real file: {file_path.name}")
                            except Exception as e:
                                logger.warning(f"Could not dereference symlink {file_path}: {e}")
            if dereferenced_count > 0:
                logger.info(f"✅ [SYMLINK RESOLUTION] Successfully converted {dereferenced_count} model symlinks to real files for ONNX Runtime compatibility.")
        except Exception as e:
            logger.warning(f"Error checking model symlinks in {directory}: {e}")

    def is_ready(self) -> bool:
        """Check if native Vieneu inference engine is loaded and ready."""
        return self._engine is not None

    def _load_engine(self):
        if self._engine is not None:
            return self._engine
        with self._load_lock:
            if self._engine is not None:
                return self._engine
            return self._load_engine_locked()

    def _load_engine_locked(self):
        if self.device_error:
            logger.error("Cannot load engine: %s", self.device_error)
            return None
        try:
            self._init_env_paths()
            hf_home = os.getenv("HF_HOME", "default")
            hf_offline = os.getenv("HF_HUB_OFFLINE", "0")
            models_dir = Path(hf_home) if hf_home != "default" else Path("/app/data/models")
            self._dereference_model_symlinks(models_dir)

            logger.info(
                f"⏳ [MODEL ENGINE] Initializing core Vieneu inference engine... "
                f"(device={self.device}, runtime={self.runtime}, "
                f"HF_HOME='{hf_home}', HF_HUB_OFFLINE={hf_offline})"
            )
            from vieneu import Vieneu

            engine_kwargs = build_engine_kwargs(self.device, self.precision, self.threads)
            t0 = time.perf_counter()
            try:
                self._engine = Vieneu(**engine_kwargs)
            except Exception as load_err:
                err_str = str(load_err)
                if "External data path" in err_str or "escapes model directory" in err_str:
                    logger.warning(f"⚠️ [ONNX SYMLINK DETECTED] {load_err}. Dereferencing cache symlinks and retrying...")
                    self._dereference_model_symlinks(models_dir)
                    self._engine = Vieneu(**engine_kwargs)
                else:
                    raise load_err

            elapsed = time.perf_counter() - t0
            actual_backend = getattr(self._engine, "backend", None)
            if actual_backend:
                self.runtime = actual_backend
                if actual_backend == "onnx" and self.device != "cpu":
                    logger.warning(
                        f"Engine fell back to ONNX CPU despite device={self.device}; "
                        "health will report the actual CPU runtime."
                    )
                    self.device = "cpu"
            voice_count = len(self._engine._preset_voices) if hasattr(self._engine, "_preset_voices") else len(self._voices_cache)
            logger.info(
                f"✅ [MODEL ENGINE] Vieneu inference engine loaded successfully with "
                f"{voice_count} voices in {elapsed:.2f}s (device={self.device}, runtime={self.runtime})."
            )
            # Update slug map with real loaded engine voices
            if hasattr(self._engine, "_preset_voices"):
                for name in self._engine._preset_voices.keys():
                    slug = slugify_voice_name(name)
                    self._slug_to_name[slug] = name
                    self._slug_to_name[name.lower()] = name
                    self._slug_to_name[name] = name
            return self._engine
        except Exception as e:
            logger.error(f"❌ [MODEL ENGINE] Could not load native Vieneu engine: {e}", exc_info=True)
            self._engine = None
            return None

    def list_voices(self) -> List[Dict[str, Any]]:
        """Return list of all available voices."""
        return list(self._voices_cache)

    def get_voice_count(self) -> int:
        return len(self._voices_cache)

    def resolve_voice_name(self, voice_identifier: Optional[str]) -> str:
        """Resolve slug or partial string to exact engine voice name."""
        if not voice_identifier:
            return "Minh Đức"
        clean = voice_identifier.strip()
        if clean in self._slug_to_name:
            return self._slug_to_name[clean]
        slug = slugify_voice_name(clean)
        if slug in self._slug_to_name:
            return self._slug_to_name[slug]
        # Return as-is if engine can match
        return clean

    def synthesize(
        self,
        text: str,
        voice_id: str = "minh_duc",
        speed: float = 1.0,
        pitch: int = 0,
        emotion_level: int = 0,
        denoise: bool = True,
        smart_pause: bool = True,
        ref_audio_path: Optional[str] = None,
        ref_npz_path: Optional[str] = None,
        ref_npz_bytes: Optional[bytes] = None,
    ) -> Tuple[np.ndarray, int]:
        t0 = time.perf_counter()
        # Parse the reference first: a broken clone must fail as an input error,
        # never silently fall back to a preset voice that would then be cached.
        custom_voice = load_custom_voice(ref_npz_bytes, ref_npz_path)
        engine = self._load_engine()
        if engine is not None:
            target_voice = custom_voice if custom_voice is not None else self.resolve_voice_name(voice_id)
            voice_display = "[Custom Cloned Voice .npz]" if custom_voice is not None else str(target_voice)
            # Never log the text itself: it is user content.
            logger.info(
                f"🎙️ [48kHz INFERENCE] Starting synthesis: {len(text)} chars | "
                f"Voice='{voice_display}' | Speed={speed}x | Pitch={pitch}st | Emotion={emotion_level}% | Mode={self.engine_mode}"
            )

            # Native Vieneu inference call
            audio = engine.infer(
                text=text,
                voice=target_voice,
                speed=speed,
                pitch=pitch,
                emotion=emotion_level,
                ref_audio=ref_audio_path,
            )
            engine_sr = SAMPLE_RATE
            if isinstance(audio, tuple):
                raw_audio = audio[0]
                if len(audio) > 1:
                    try:
                        engine_sr = int(audio[1])
                    except (TypeError, ValueError):
                        engine_sr = SAMPLE_RATE
            else:
                raw_audio = audio

            audio_arr = np.asarray(raw_audio, dtype=np.float32)
            if audio_arr.size and engine_sr > 0 and engine_sr != SAMPLE_RATE:
                logger.warning(
                    f"Engine returned {engine_sr}Hz; resampling to {SAMPLE_RATE}Hz to keep the 48kHz contract."
                )
                audio_arr = np.asarray(
                    soxr.resample(audio_arr, engine_sr, SAMPLE_RATE), dtype=np.float32
                )
            elif engine_sr <= 0:
                logger.warning(f"Engine returned invalid sample rate {engine_sr}; assuming {SAMPLE_RATE}Hz.")

            elapsed = time.perf_counter() - t0
            audio_dur = len(audio_arr) / SAMPLE_RATE if len(audio_arr) else 0.0
            rtf = elapsed / audio_dur if audio_dur > 0 else 0.0
            logger.info(
                f"✅ [48kHz INFERENCE] Synthesized {audio_dur:.2f}s audio @ {SAMPLE_RATE}Hz in {elapsed:.2f}s "
                f"(RTF={rtf:.2f}, {len(audio_arr):,} samples)"
            )
            return audio_arr, SAMPLE_RATE

        # Fallback sine wave tone is ONLY permitted if explicitly enabled via ALLOW_MOCK_SYNTHESIS=1
        if mock_synthesis_enabled():
            duration = min(3.0, max(0.5, len(text) * 0.05 / max(0.5, speed)))
            t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False, dtype=np.float32)
            base_freq = 220.0 * (2.0 ** (pitch / 12.0))
            audio = 0.25 * np.sin(2.0 * np.pi * base_freq * t)
            elapsed = time.perf_counter() - t0
            logger.warning(f"⚠️ [MOCK SYNTHESIS] ALLOW_MOCK_SYNTHESIS is enabled: Generated {duration:.2f}s fallback audio @ {SAMPLE_RATE}Hz in {elapsed:.2f}s")
            return audio, SAMPLE_RATE

        raise RuntimeError("AI inference engine is not ready or failed to load. Checkpoint files unavailable.")

    def precompute_voice_embeddings(self, audio_path: str, output_npz_path: Path) -> bool:
        t0 = time.perf_counter()
        logger.info(f"🧬 [VOICE ENROLLMENT] Extracting speaker embedding from reference audio: {audio_path}")
        engine = self._load_engine()
        if engine is not None and hasattr(engine, "encode_reference"):
            try:
                emb, codes = engine.encode_reference(audio_path)
            except Exception as e:
                # The engine is loaded, so a failure here is about this audio.
                raise ValueError(f"Không thể trích xuất đặc trưng giọng từ tệp âm thanh: {e}") from e
            if emb is None or len(emb) == 0:
                raise ValueError("Không thể trích xuất đặc trưng giọng từ tệp âm thanh (embedding rỗng).")
            np.savez(output_npz_path, speaker_emb=emb, codes=codes)
            elapsed = time.perf_counter() - t0
            logger.info(f"✅ [VOICE ENROLLMENT] Embedding extracted & saved to {output_npz_path.name} in {elapsed:.2f}s")
            return True
        if engine is not None and hasattr(engine, "extract_features"):
            try:
                res = engine.extract_features(audio_path, str(output_npz_path))
            except Exception as e:
                raise ValueError(f"Không thể trích xuất đặc trưng giọng từ tệp âm thanh: {e}") from e
            if not res or not Path(output_npz_path).exists():
                raise ValueError("Không thể trích xuất đặc trưng giọng từ tệp âm thanh.")
            elapsed = time.perf_counter() - t0
            logger.info(f"✅ [VOICE ENROLLMENT] Features extracted to {output_npz_path.name} in {elapsed:.2f}s")
            return True

        # Fallback speaker embedding array ONLY if ALLOW_MOCK_SYNTHESIS=1
        if mock_synthesis_enabled():
            speaker_emb = np.zeros(192, dtype=np.float32)
            codes = np.zeros((1, 256), dtype=np.int64)
            np.savez(output_npz_path, speaker_emb=speaker_emb, codes=codes)
            elapsed = time.perf_counter() - t0
            logger.warning(f"⚠️ [VOICE ENROLLMENT] ALLOW_MOCK_SYNTHESIS is enabled: Saved fallback speaker embedding to {output_npz_path.name} in {elapsed:.2f}s")
            return True

        raise RuntimeError("AI inference engine is not ready or failed to load. Cannot extract speaker embedding.")


engine_service = ModelEngineService()
