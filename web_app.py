"""Local web demo for the published FIGMA music-retrieval model."""

import asyncio
import json
import os
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
UPLOAD_DIR = ROOT / "data" / "uploads"
LOCATOR_INDEX_DIR = ROOT / "data" / "locator-indexes"
LOCATOR_ACTIVE_INDEX = LOCATOR_INDEX_DIR / "active.json"
CHECKPOINT = Path(os.environ.get("FIGMA_CHECKPOINT", ROOT / "models" / "figma.ckpt"))
SAMPLE_RATE = 24_000
CLIP_SECONDS = 10.0
WINDOW_STRIDE_SECONDS = 5.0
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_CORPUS_FILES = 20
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

app = FastAPI(title="FIGMA Research Demo")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@dataclass(frozen=True)
class AudioSegment:
    start_seconds: float
    end_seconds: float
    embedding: torch.Tensor


@dataclass(frozen=True)
class AudioRecord:
    id: str
    name: str
    path: Path
    segments: tuple[AudioSegment, ...]
    duration_seconds: float


@dataclass(frozen=True)
class Runtime:
    model: object
    tokenizer: object
    device: torch.device


_runtime: Runtime | None = None
_runtime_lock = threading.Lock()
_corpus: dict[str, AudioRecord] = {}
_locator_record: AudioRecord | None = None
_corpus_lock = threading.RLock()


def _persist_locator_record(record: AudioRecord) -> None:
    LOCATOR_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    index_path = LOCATOR_INDEX_DIR / f"{record.id}.pt"
    temporary_index = index_path.with_suffix(".pt.tmp")
    temporary_manifest = LOCATOR_ACTIVE_INDEX.with_suffix(".json.tmp")
    payload = {
        "id": record.id,
        "name": record.name,
        "path": str(record.path),
        "duration_seconds": record.duration_seconds,
        "segments": [
            {
                "start_seconds": segment.start_seconds,
                "end_seconds": segment.end_seconds,
                "embedding": segment.embedding.detach().cpu(),
            }
            for segment in record.segments
        ],
    }
    try:
        torch.save(payload, temporary_index)
        temporary_index.replace(index_path)
        temporary_manifest.write_text(
            json.dumps({"id": record.id}), encoding="utf-8"
        )
        temporary_manifest.replace(LOCATOR_ACTIVE_INDEX)
    finally:
        temporary_index.unlink(missing_ok=True)
        temporary_manifest.unlink(missing_ok=True)


def _restore_locator_record() -> None:
    global _locator_record

    if not LOCATOR_ACTIVE_INDEX.is_file():
        return
    try:
        record_id = json.loads(LOCATOR_ACTIVE_INDEX.read_text(encoding="utf-8"))["id"]
        if not isinstance(record_id, str) or Path(record_id).name != record_id:
            raise ValueError("Invalid locator index identifier.")
        index_path = LOCATOR_INDEX_DIR / f"{record_id}.pt"
        payload = torch.load(index_path, map_location="cpu", weights_only=True)
        audio_path = Path(payload["path"])
        if audio_path.resolve().parent != UPLOAD_DIR.resolve():
            raise ValueError("Saved locator audio path is outside the uploads directory.")
        if not audio_path.is_file():
            raise FileNotFoundError(f"Saved locator audio is missing: {audio_path}")
        segments = tuple(
            AudioSegment(
                start_seconds=float(segment["start_seconds"]),
                end_seconds=float(segment["end_seconds"]),
                embedding=segment["embedding"].float().cpu(),
            )
            for segment in payload["segments"]
        )
        _locator_record = AudioRecord(
            id=record_id,
            name=str(payload["name"]),
            path=audio_path,
            segments=segments,
            duration_seconds=float(payload["duration_seconds"]),
        )
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise RuntimeError(
            f"Could not restore the saved single-clip FIGMA index: {error}"
        ) from error


app.add_event_handler("startup", _restore_locator_record)


class TextSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    audio_id: str | None = None


class SegmentComparisonRequest(BaseModel):
    queries: list[str] = Field(min_length=2, max_length=5)
    audio_id: str = Field(min_length=1)


def _ensure_runtime() -> Runtime:
    global _runtime
    if _runtime is not None:
        return _runtime

    with _runtime_lock:
        if _runtime is not None:
            return _runtime
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(
                f"FIGMA checkpoint not found at {CHECKPOINT}. "
                "Run `python download_model.py` before loading the model."
            )

        from figma_model import Figma, get_tokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Figma.from_checkpoint(str(CHECKPOINT), device=device)
        tokenizer = get_tokenizer()
        _runtime = Runtime(model=model, tokenizer=tokenizer, device=device)
        return _runtime


def _read_waveform(path: Path, start_seconds: float = 0.0) -> torch.Tensor:
    waveform, _ = librosa.load(
        path,
        sr=SAMPLE_RATE,
        mono=True,
        duration=CLIP_SECONDS,
        offset=start_seconds,
    )
    if waveform.size == 0:
        raise ValueError(f"No audio samples found in {path.name}.")

    fixed_length = int(SAMPLE_RATE * CLIP_SECONDS)
    padded = np.zeros(fixed_length, dtype=np.float32)
    copied = min(waveform.size, fixed_length)
    padded[:copied] = waveform[:copied]
    return torch.from_numpy(padded).view(1, 1, -1)


def _encode_audio(path: Path, runtime: Runtime) -> torch.Tensor:
    waveform = _read_waveform(path).to(runtime.device)
    return runtime.model.encode_audio(waveform).squeeze(0).cpu()


def _segment_starts(sample_count: int) -> list[int]:
    window_samples = int(SAMPLE_RATE * CLIP_SECONDS)
    stride_samples = int(SAMPLE_RATE * WINDOW_STRIDE_SECONDS)
    starts = list(range(0, max(1, sample_count - window_samples + 1), stride_samples))
    while starts[-1] + window_samples < sample_count:
        starts.append(starts[-1] + stride_samples)
    return starts


def _encode_audio_segments(path: Path, runtime: Runtime) -> tuple[tuple[AudioSegment, ...], float]:
    waveform, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if waveform.size == 0:
        raise ValueError(f"No audio samples found in {path.name}.")

    window_samples = int(SAMPLE_RATE * CLIP_SECONDS)
    segments = []
    for start_sample in _segment_starts(waveform.size):
        samples = waveform[start_sample:start_sample + window_samples]
        padded = np.zeros(window_samples, dtype=np.float32)
        padded[:samples.size] = samples
        audio = torch.from_numpy(padded).view(1, 1, -1).to(runtime.device)
        embedding = runtime.model.encode_audio(audio).squeeze(0).cpu()
        segments.append(
            AudioSegment(
                start_seconds=start_sample / SAMPLE_RATE,
                end_seconds=(start_sample + samples.size) / SAMPLE_RATE,
                embedding=embedding,
            )
        )
    return tuple(segments), waveform.size / SAMPLE_RATE


def _encode_text(texts: list[str], runtime: Runtime) -> torch.Tensor:
    inputs = runtime.tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128,
    )
    inputs = {key: value.to(runtime.device) for key, value in inputs.items()}
    return runtime.model.encode_text(inputs).cpu()


async def _save_upload(upload: UploadFile) -> tuple[str, Path]:
    original_name = Path(upload.filename or "audio").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio type '{suffix or '(none)'}'. "
            f"Use one of: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    total = 0
    complete = False
    try:
        with path.open("wb") as target:
            while chunk := await upload.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"{original_name} exceeds the 50 MiB upload limit.",
                    )
                target.write(chunk)
        complete = True
    finally:
        await upload.close()
        if not complete:
            path.unlink(missing_ok=True)

    if total == 0:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"{original_name} is empty.")
    return original_name, path


def _rank_audio(query: str, top_k: int, runtime: Runtime) -> list[dict]:
    query_embedding = _encode_text([query], runtime)[0]
    with _corpus_lock:
        records = list(_corpus.values())
    if not records:
        raise HTTPException(
            status_code=409,
            detail="The local audio corpus is empty. Add audio clips before searching.",
        )

    ranked = []
    for record in records:
        segment_scores = torch.stack(
            [segment.embedding @ query_embedding for segment in record.segments]
        )
        best_index = int(segment_scores.argmax().item())
        best_segment = record.segments[best_index]
        ranked.append({
            "id": record.id,
            "name": record.name,
            "score": float(segment_scores[best_index]),
            "segment_start_seconds": best_segment.start_seconds,
            "segment_end_seconds": best_segment.end_seconds,
            "audio_url": f"/api/audio/{record.id}",
            "alignment_url": f"/api/alignment/corpus/{record.id}",
        })
    return sorted(ranked, key=lambda match: match["score"], reverse=True)[:top_k]


def _rank_record_segments(
    query: str, record: AudioRecord, top_k: int, runtime: Runtime
) -> list[dict]:
    query_embedding = _encode_text([query], runtime)[0]
    scores = torch.stack(
        [segment.embedding @ query_embedding for segment in record.segments]
    )
    ranked_indices = torch.argsort(scores, descending=True).tolist()
    selected_indices: list[int] = []
    for index in ranked_indices:
        candidate = record.segments[index]
        overlaps = any(
            max(candidate.start_seconds, selected.start_seconds)
            < min(candidate.end_seconds, selected.end_seconds)
            for selected in (
                record.segments[selected_index] for selected_index in selected_indices
            )
        )
        if not overlaps:
            selected_indices.append(index)
        if len(selected_indices) == top_k:
            break
    return [
        {
            "id": record.id,
            "name": record.name,
            "score": float(scores[index]),
            "segment_start_seconds": record.segments[index].start_seconds,
            "segment_end_seconds": record.segments[index].end_seconds,
            "audio_url": f"/api/locate/audio/{record.id}",
            "alignment_url": f"/api/alignment/locate/{record.id}",
        }
        for index in selected_indices
    ]


def _compare_record_segments(
    queries: list[str], record: AudioRecord, runtime: Runtime
) -> list[dict]:
    text_embeddings = _encode_text(queries, runtime)
    segment_embeddings = torch.stack(
        [segment.embedding for segment in record.segments]
    )
    score_matrix = text_embeddings @ segment_embeddings.T
    comparisons = []
    for query, scores in zip(queries, score_matrix):
        windows = [
            {
                "start_seconds": segment.start_seconds,
                "end_seconds": segment.end_seconds,
                "score": float(score),
            }
            for segment, score in zip(record.segments, scores.tolist())
        ]
        best_index = int(scores.argmax().item())
        best_segment = record.segments[best_index]
        comparisons.append({
            "query": query,
            "best_match": {
                "score": float(scores[best_index]),
                "segment_start_seconds": best_segment.start_seconds,
                "segment_end_seconds": best_segment.end_seconds,
                "audio_url": f"/api/locate/audio/{record.id}",
                "alignment_url": f"/api/alignment/locate/{record.id}",
            },
            "windows": windows,
        })
    return comparisons


def _rank_captions(path: Path, captions: list[str], top_k: int, runtime: Runtime) -> list[dict]:
    audio_embedding = _encode_audio(path, runtime)
    text_embeddings = _encode_text(captions, runtime)
    scores = text_embeddings @ audio_embedding
    count = min(top_k, len(captions))
    values, indices = torch.topk(scores, count)
    return [
        {"text": captions[index], "score": float(score)}
        for score, index in zip(values.tolist(), indices.tolist())
    ]


def _encode_alignment(
    path: Path,
    text: str,
    runtime: Runtime,
    start_seconds: float = 0.0,
) -> dict:
    waveform = _read_waveform(path, start_seconds).to(runtime.device)
    inputs = runtime.tokenizer(
        [text],
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128,
    )
    token_count = int(inputs["attention_mask"][0].sum().item())
    input_ids = inputs["input_ids"][0, :token_count].tolist()
    tokens = runtime.tokenizer.convert_ids_to_tokens(input_ids)
    inputs = {key: value.to(runtime.device) for key, value in inputs.items()}
    matrix = runtime.model.encode_alignment(waveform, inputs)[0, :, :token_count]
    return {
        "tokens": tokens,
        "similarities": matrix.float().cpu().tolist(),
        "duration_seconds": CLIP_SECONDS,
        "start_seconds": start_seconds,
    }


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict:
    return {
        "checkpoint_found": CHECKPOINT.is_file(),
        "checkpoint_path": str(CHECKPOINT),
        "model_loaded": _runtime is not None,
        "device": str(_runtime.device) if _runtime else (
            "cuda" if torch.cuda.is_available() else "cpu"
        ),
        "corpus_count": len(_corpus),
        "clip_seconds": CLIP_SECONDS,
        "sample_rate": SAMPLE_RATE,
    }


@app.post("/api/load")
async def load_model() -> dict:
    try:
        runtime = await asyncio.to_thread(_ensure_runtime)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"loaded": True, "device": str(runtime.device)}


@app.post("/api/corpus")
async def add_audio(files: list[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Choose at least one audio file.")
    if len(files) > MAX_CORPUS_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Add no more than {MAX_CORPUS_FILES} files at a time.",
        )

    saved: list[tuple[str, Path]] = []
    encoded_successfully = False
    try:
        for upload in files:
            saved.append(await _save_upload(upload))
        runtime = await asyncio.to_thread(_ensure_runtime)
        encoded = await run_in_threadpool(
            lambda: [_encode_audio_segments(path, runtime) for _, path in saved]
        )
        encoded_successfully = True
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=400, detail=f"Could not read audio: {error}") from error
    finally:
        if not encoded_successfully:
            for _, path in saved:
                path.unlink(missing_ok=True)

    with _corpus_lock:
        records = []
        for (name, path), (segments, duration_seconds) in zip(saved, encoded):
            record = AudioRecord(
                id=path.stem,
                name=name,
                path=path,
                segments=segments,
                duration_seconds=duration_seconds,
            )
            _corpus[record.id] = record
            records.append({
                "id": record.id,
                "name": record.name,
                "segments": len(record.segments),
                "duration_seconds": record.duration_seconds,
            })

    return {"added": records, "corpus_count": len(_corpus)}


@app.delete("/api/corpus")
def clear_corpus() -> dict:
    with _corpus_lock:
        records = list(_corpus.values())
        _corpus.clear()
    for record in records:
        record.path.unlink(missing_ok=True)
    return {"cleared": len(records)}


@app.post("/api/locate")
async def index_locator_audio(file: UploadFile = File(...)) -> dict:
    global _locator_record

    name, path = await _save_upload(file)
    indexed = False
    try:
        runtime = await asyncio.to_thread(_ensure_runtime)
        segments, duration_seconds = await run_in_threadpool(
            _encode_audio_segments, path, runtime
        )
        indexed = True
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (ValueError, OSError, RuntimeError) as error:
        raise HTTPException(
            status_code=400, detail=f"Could not index audio: {error}"
        ) from error
    finally:
        if not indexed:
            path.unlink(missing_ok=True)

    record = AudioRecord(
        id=path.stem,
        name=name,
        path=path,
        segments=segments,
        duration_seconds=duration_seconds,
    )
    try:
        _persist_locator_record(record)
    except (OSError, RuntimeError) as error:
        path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500, detail=f"Could not save the audio index: {error}"
        ) from error
    with _corpus_lock:
        _locator_record = record
    return {
        "id": record.id,
        "name": record.name,
        "duration_seconds": record.duration_seconds,
        "segments": len(record.segments),
    }


@app.get("/api/locate")
def locator_status() -> dict:
    with _corpus_lock:
        record = _locator_record
    if record is None or not record.path.is_file():
        return {"clip": None}
    return {
        "clip": {
            "id": record.id,
            "name": record.name,
            "duration_seconds": record.duration_seconds,
            "segments": len(record.segments),
        }
    }


@app.get("/api/locate/audio/{audio_id}")
def get_locator_audio(audio_id: str) -> FileResponse:
    with _corpus_lock:
        record = _locator_record
    if record is None or record.id != audio_id or not record.path.is_file():
        raise HTTPException(status_code=404, detail="Audio clip not found.")
    return FileResponse(record.path, filename=record.name)


@app.post("/api/retrieve/segments")
async def retrieve_segments(request: TextSearchRequest) -> dict:
    with _corpus_lock:
        record = _locator_record
    if record is None or record.id != request.audio_id:
        raise HTTPException(
            status_code=409,
            detail="Choose and index one audio file before searching for a segment.",
        )
    runtime = await asyncio.to_thread(_ensure_runtime)
    matches = await run_in_threadpool(
        _rank_record_segments, request.query, record, request.top_k, runtime
    )
    return {"query": request.query, "matches": matches, "source": "local"}


@app.post("/api/retrieve/compare-segments")
async def compare_segments(request: SegmentComparisonRequest) -> dict:
    queries = [query.strip() for query in request.queries]
    if any(not query or len(query) > 1000 for query in queries):
        raise HTTPException(
            status_code=422,
            detail="Each description must contain between 1 and 1000 characters.",
        )
    with _corpus_lock:
        record = _locator_record
    if record is None or record.id != request.audio_id:
        raise HTTPException(
            status_code=409,
            detail="Choose and index one audio file before comparing descriptions.",
        )
    runtime = await asyncio.to_thread(_ensure_runtime)
    comparisons = await run_in_threadpool(
        _compare_record_segments, queries, record, runtime
    )
    return {
        "audio_name": record.name,
        "duration_seconds": record.duration_seconds,
        "comparisons": comparisons,
        "source": "local",
    }


@app.get("/api/audio/{audio_id}")
def get_audio(audio_id: str) -> FileResponse:
    with _corpus_lock:
        record = _corpus.get(audio_id)
    if record is None or not record.path.is_file():
        raise HTTPException(status_code=404, detail="Audio clip not found.")
    return FileResponse(record.path, filename=record.name)


@app.post("/api/retrieve/audio")
async def retrieve_audio(request: TextSearchRequest) -> dict:
    runtime = await asyncio.to_thread(_ensure_runtime)
    matches = await run_in_threadpool(_rank_audio, request.query, request.top_k, runtime)
    return {"query": request.query, "matches": matches, "source": "local"}


@app.post("/api/retrieve/text")
async def retrieve_text(
    file: UploadFile = File(...),
    captions: str = Form(...),
    top_k: int = Form(default=5, ge=1, le=20),
) -> dict:
    caption_list = [line.strip() for line in captions.splitlines() if line.strip()]
    if len(caption_list) < 2:
        raise HTTPException(
            status_code=400,
            detail="Enter at least two candidate captions, one per line.",
        )
    if len(caption_list) > 128:
        raise HTTPException(status_code=400, detail="Use no more than 128 captions.")

    name, path = await _save_upload(file)
    try:
        runtime = await asyncio.to_thread(_ensure_runtime)
        matches = await run_in_threadpool(
            _rank_captions, path, caption_list, top_k, runtime
        )
    except (ValueError, OSError, RuntimeError) as error:
        raise HTTPException(status_code=400, detail=f"Could not read audio: {error}") from error
    finally:
        path.unlink(missing_ok=True)

    return {"audio_name": name, "matches": matches, "source": "local"}


@app.post("/api/alignment")
async def alignment(
    file: UploadFile = File(...),
    text: str = Form(..., min_length=1, max_length=1000),
    start_seconds: float = Form(default=0.0, ge=0),
) -> dict:
    name, path = await _save_upload(file)
    try:
        runtime = await asyncio.to_thread(_ensure_runtime)
        result = await run_in_threadpool(
            _encode_alignment, path, text, runtime, start_seconds
        )
    except (ValueError, OSError, RuntimeError) as error:
        raise HTTPException(status_code=400, detail=f"Could not read audio: {error}") from error
    finally:
        path.unlink(missing_ok=True)
    return {"audio_name": name, "text": text, **result}


@app.get("/api/corpus")
def list_corpus() -> dict:
    with _corpus_lock:
        clips = [
            {
                "id": record.id,
                "name": record.name,
                "duration_seconds": record.duration_seconds,
                "segments": len(record.segments),
            }
            for record in _corpus.values()
        ]
    return {"clips": clips, "corpus_count": len(clips)}


@app.post("/api/alignment/corpus/{audio_id}")
async def corpus_alignment(
    audio_id: str,
    text: str = Form(..., min_length=1, max_length=1000),
    start_seconds: float = Form(default=0.0, ge=0),
) -> dict:
    with _corpus_lock:
        record = _corpus.get(audio_id)
    if record is None or not record.path.is_file():
        raise HTTPException(status_code=404, detail="Audio clip not found.")
    runtime = await asyncio.to_thread(_ensure_runtime)
    result = await run_in_threadpool(
        _encode_alignment, record.path, text, runtime, start_seconds
    )
    return {"audio_name": record.name, "text": text, **result}


@app.post("/api/alignment/locate/{audio_id}")
async def locator_alignment(
    audio_id: str,
    text: str = Form(..., min_length=1, max_length=1000),
    start_seconds: float = Form(default=0.0, ge=0),
) -> dict:
    with _corpus_lock:
        record = _locator_record
    if record is None or record.id != audio_id or not record.path.is_file():
        raise HTTPException(status_code=404, detail="Audio clip not found.")
    if start_seconds > record.duration_seconds:
        raise HTTPException(status_code=422, detail="Segment start is outside the clip.")
    runtime = await asyncio.to_thread(_ensure_runtime)
    result = await run_in_threadpool(
        _encode_alignment, record.path, text, runtime, start_seconds
    )
    return {"audio_name": record.name, "text": text, **result}
