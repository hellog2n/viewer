from flask import Flask, render_template, jsonify, send_from_directory, abort, send_file
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import csv
import hashlib
import json
import re
import subprocess
import tempfile

app = Flask(__name__)

# 경로는 환경에 맞게 수정하세요.
MODEL_DIRS = {
    "aved": Path("/nas2/lait/1000_Members/hayeon/avedit_bench/aved"),
    "coherent": Path("/nas2/lait/1000_Members/hayeon/avedit_bench/Coherent/cavedit_output"),
    "rave-zeta": Path("/nas2/lait/1000_Members/hayeon/avedit_bench/RAVE_ZETA/merged"),
    "gt": Path("/nas1/1000_Members/sosick377/datasets/vggsound/subset/test"),
}

CSV_PATH = Path("/workspace/softjin/videos/labels.csv") # 없으니 그냥 놔두면 됨.
JSON_PATH = Path("/nas2/lait/1000_Members/hayeon/avedit_bench/avedbench_test_sampled.json")

MODEL_ORDER = ["aved", "coherent", "rave-zeta", "gt"]
MODEL_DISPLAY = {
    "aved": "AVED",
    "coherent": "Coherent",
    "rave-zeta": "RAVE + ZETA",
    "gt": "GT",
}

SUBTYPE_RE = re.compile(r"^[A-Za-z]\d+$")
DIGIT_RE = re.compile(r"\d+")
MEL_CACHE_DIR = Path("./flask_video_viewer_mel_cache")
MEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

def load_csv_map(csv_path: Path):
    csv_map = {}
    if not csv_path.exists():
        return csv_map

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                key = row[0].strip()
                value = row[2].strip()
                csv_map[key] = value
    return csv_map


def strip_video_prefix(filename: str) -> str:
    stem = Path(filename).stem
    return re.sub(r"^video_", "", stem, flags=re.IGNORECASE)


def normalize_timestamp(timestamp: str) -> str:
    ts = (timestamp or "").strip()
    if not ts:
        return ""

    match = DIGIT_RE.search(ts)
    if match:
        return match.group(0).zfill(6)

    return ts


def build_clip_key(youtube_id: str, timestamp: str) -> str:
    youtube_id = (youtube_id or "").strip()
    timestamp = normalize_timestamp(timestamp)
    return f"{youtube_id}_{timestamp}" if youtube_id and timestamp else youtube_id


def build_sample_key(clip_key: str, sub_type: str) -> str:
    clip_key = (clip_key or "").strip()
    sub_type = (sub_type or "").strip()
    return f"{clip_key}__{sub_type}" if clip_key and sub_type else clip_key


def parse_filename_info(filename: str):
    """
    지원 예시:
      video_aa09xLmz7sY_000023_A1.mp4
      aa09xLmz7sY_000023_A1.mp4
      aa09xLmz7sY_000023.mp4
    """
    stem = strip_video_prefix(filename)
    parts = stem.split("_")

    youtube_id = parts[0] if len(parts) >= 1 else ""
    timestamp = parts[1] if len(parts) >= 2 else ""
    sub_type = ""

    if len(parts) >= 3 and SUBTYPE_RE.match(parts[-1]):
        sub_type = parts[-1]

    clip_key = build_clip_key(youtube_id, timestamp)
    sample_key = build_sample_key(clip_key, sub_type)

    return {
        "youtube_id": youtube_id,
        "timestamp": normalize_timestamp(timestamp),
        "raw_timestamp": timestamp,
        "sub_type": sub_type,
        "clip_key": clip_key,
        "sample_key": sample_key,
        "stem": stem,
    }


def parse_json_item_info(item: dict):
    video_file = str(item.get("video_file", "")).strip()
    sub_type = str(item.get("sub_type", "")).strip()

    if video_file:
        parsed = parse_filename_info(video_file)
        youtube_id = parsed["youtube_id"]
        timestamp = parsed["timestamp"]
        clip_key = parsed["clip_key"]
        sample_key = build_sample_key(clip_key, sub_type or parsed["sub_type"])
        stem = parsed["stem"]
    else:
        youtube_id = str(item.get("youtube_id", "")).strip()
        timestamp = normalize_timestamp(str(item.get("timestamp", "")).strip())
        clip_key = build_clip_key(youtube_id, timestamp)
        sample_key = build_sample_key(clip_key, sub_type)
        stem = ""

    return {
        "youtube_id": youtube_id,
        "timestamp": timestamp,
        "sub_type": sub_type,
        "clip_key": clip_key,
        "sample_key": sample_key,
        "stem": stem,
    }


def load_json_prompt_maps(json_path: Path):
    by_sample_key = {}
    by_clip_key = defaultdict(list)
    by_video_stem = {}

    if not json_path.exists():
        return by_sample_key, dict(by_clip_key), by_video_stem

    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        return by_sample_key, dict(by_clip_key), by_video_stem

    for item in data:
        if not isinstance(item, dict):
            continue

        parsed = parse_json_item_info(item)
        clip_key = parsed["clip_key"]
        sample_key = parsed["sample_key"]
        stem = parsed["stem"]

        enriched = dict(item)
        enriched["clip_key"] = clip_key
        enriched["sample_key"] = sample_key
        enriched["timestamp"] = parsed["timestamp"]
        enriched["sub_type"] = parsed["sub_type"]
        enriched["youtube_id"] = parsed["youtube_id"]

        if sample_key:
            by_sample_key[sample_key] = enriched
        if clip_key:
            by_clip_key[clip_key].append(enriched)
        if stem:
            by_video_stem[stem] = enriched

    return by_sample_key, dict(by_clip_key), by_video_stem


CSV_MAP = load_csv_map(CSV_PATH)
JSON_BY_SAMPLE_KEY, JSON_BY_CLIP_KEY, JSON_BY_VIDEO_STEM = load_json_prompt_maps(JSON_PATH)


def build_model_file_indexes(model_dir: Path):
    variant_index = {}
    clip_index = defaultdict(list)

    if not model_dir.exists():
        return {"variant": variant_index, "clip": {}}

    for p in sorted(model_dir.glob("*.mp4")):
        info = parse_filename_info(p.name)
        if info["sample_key"] and info["sample_key"] not in variant_index:
            variant_index[info["sample_key"]] = p.name
        if info["clip_key"]:
            clip_index[info["clip_key"]].append(p.name)

    return {"variant": variant_index, "clip": dict(clip_index)}


MODEL_FILE_INDEX = {
    model: build_model_file_indexes(path)
    for model, path in MODEL_DIRS.items()
}


def resolve_files_for_group(file_info: dict):
    resolved_files = {}
    available = {}

    for model in MODEL_ORDER:
        model_index = MODEL_FILE_INDEX.get(model, {})
        variant_map = model_index.get("variant", {})
        clip_map = model_index.get("clip", {})

        matched_name = variant_map.get(file_info["sample_key"])
        if matched_name is None:
            clip_candidates = clip_map.get(file_info["clip_key"], [])
            matched_name = clip_candidates[0] if clip_candidates else None

        available[model] = matched_name is not None
        resolved_files[model] = matched_name

    return available, resolved_files


def get_prompt_info(filename: str):
    file_info = parse_filename_info(filename)
    sample_key = file_info["sample_key"]
    clip_key = file_info["clip_key"]
    stem = file_info["stem"]

    info = None

    if sample_key:
        info = JSON_BY_SAMPLE_KEY.get(sample_key)

    if info is None and stem:
        info = JSON_BY_VIDEO_STEM.get(stem)

    if info is None and clip_key and not file_info["sub_type"]:
        candidates = JSON_BY_CLIP_KEY.get(clip_key, [])
        if len(candidates) == 1:
            info = candidates[0]

    if info is None:
        return {
            "target_prompt": "Target prompt 없음",
            "source_description": "",
            "what_changes": "",
            "what_preserved": "",
            "sub_type": file_info["sub_type"],
            "category": "",
            "audio_label": "",
            "timestamp": file_info["timestamp"],
        }

    return {
        "target_prompt": info.get("target_prompt", "Target prompt 없음"),
        "source_description": info.get("source_description", ""),
        "what_changes": info.get("what_changes", ""),
        "what_preserved": info.get("what_preserved", ""),
        "sub_type": info.get("sub_type", file_info["sub_type"]),
        "category": info.get("category", ""),
        "audio_label": info.get("audio_label", ""),
        "timestamp": info.get("timestamp", file_info["timestamp"]),
    }


def get_items():
    base_model = MODEL_ORDER[0]
    base_dir = MODEL_DIRS[base_model]

    if not base_dir.exists():
        return []

    base_files = sorted([p.name for p in base_dir.glob("*.mp4")])

    items = []
    for name in base_files:
        file_info = parse_filename_info(name)
        youtube_id = file_info["youtube_id"]
        label = CSV_MAP.get(youtube_id, "Label 없음")
        prompt_info = get_prompt_info(name)
        available, resolved_files = resolve_files_for_group(file_info)

        items.append({
            "name": name,
            "youtube_id": youtube_id,
            "label": label,
            "target_prompt": prompt_info["target_prompt"],
            "source_description": prompt_info["source_description"],
            "what_changes": prompt_info["what_changes"],
            "what_preserved": prompt_info["what_preserved"],
            "sub_type": prompt_info["sub_type"],
            "category": prompt_info["category"],
            "audio_label": prompt_info["audio_label"],
            "timestamp": prompt_info["timestamp"],
            "available": available,
            "resolved_files": resolved_files,
            "match_key": file_info["sample_key"],
            "clip_key": file_info["clip_key"],
        })

    return items


def get_video_path(model: str, filename: str) -> Path:
    if model not in MODEL_DIRS:
        abort(404)

    file_path = MODEL_DIRS[model] / filename
    if not file_path.exists():
        abort(404)

    return file_path


@lru_cache(maxsize=8192)
def _probe_audio_duration_cached(path_str: str, mtime_ns: int, size: int) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        path_str,
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if result.returncode != 0:
        return 0.0

    value = (result.stdout or "").strip().splitlines()
    if not value:
        return 0.0

    try:
        return max(float(value[0]), 0.0)
    except Exception:
        return 0.0


def probe_audio_duration(video_path: Path) -> float:
    stat = video_path.stat()
    return _probe_audio_duration_cached(str(video_path), stat.st_mtime_ns, stat.st_size)


def get_group_min_duration(filename: str) -> float:
    file_info = parse_filename_info(filename)
    _, resolved_files = resolve_files_for_group(file_info)

    durations = []
    for model, resolved_name in resolved_files.items():
        if not resolved_name:
            continue
        video_path = MODEL_DIRS[model] / resolved_name
        if not video_path.exists():
            continue
        duration = probe_audio_duration(video_path)
        if duration > 0:
            durations.append(duration)

    return min(durations) if durations else 0.0


def build_mel_png(video_path: Path, out_png: Path, trim_duration_sec: float = 0.0):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import librosa
        import numpy as np
    except Exception as e:
        raise RuntimeError(
            "mel spectrogram 생성을 위해 matplotlib, librosa, numpy가 필요합니다. "
            f"import error: {e}"
        ) from e

    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp_wav:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            tmp_wav.name,
        ]
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "ffmpeg로 오디오 추출에 실패했습니다. "
                f"stderr: {result.stderr.strip()}"
            )

        y, sr = librosa.load(tmp_wav.name, sr=16000, mono=True)

    if y is None or len(y) == 0:
        raise RuntimeError("비디오에 오디오가 없거나 읽을 수 없습니다.")

    if trim_duration_sec and trim_duration_sec > 0:
        max_samples = int(sr * trim_duration_sec)
        if max_samples > 0:
            y = y[:max_samples]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=128,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)

    fig, ax = plt.subplots(figsize=(8, 3), dpi=150)
    image = ax.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_title(video_path.name, fontsize=9)
    ax.set_xlabel("Time")
    ax.set_ylabel("Mel bins")
    fig.colorbar(image, ax=ax, format="%+2.0f dB")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def get_mel_cache_path(model: str, filename: str, trim_duration_sec: float) -> Path:
    video_path = get_video_path(model, filename)
    stat = video_path.stat()
    cache_key = hashlib.md5(
        f"{model}|{video_path}|{stat.st_mtime_ns}|{stat.st_size}|{trim_duration_sec:.6f}".encode("utf-8")
    ).hexdigest()
    return MEL_CACHE_DIR / f"{cache_key}.png"


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_order=MODEL_ORDER,
        model_display=MODEL_DISPLAY,
    )


@app.route("/api/items")
def api_items():
    return jsonify(get_items())


@app.route("/video/<model>/<path:filename>")
def serve_video(model, filename):
    if model not in MODEL_DIRS:
        abort(404)

    directory = MODEL_DIRS[model]
    file_path = directory / filename

    if not file_path.exists():
        abort(404)

    return send_from_directory(directory, filename, conditional=True)


@app.route("/mel/<model>/<path:filename>")
def serve_mel(model, filename):
    video_path = get_video_path(model, filename)
    trim_duration_sec = get_group_min_duration(filename)
    cache_png = get_mel_cache_path(model, filename, trim_duration_sec)

    if not cache_png.exists():
        try:
            build_mel_png(video_path, cache_png, trim_duration_sec=trim_duration_sec)
        except Exception as e:
            abort(500, description=f"Failed to generate mel spectrogram: {e}")

    return send_file(cache_png, mimetype="image/png", conditional=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
