from pathlib import Path

import torch
from fastapi.testclient import TestClient

import web_app


def test_segment_starts_cover_short_audio_and_final_partial_window():
    samples_per_second = web_app.SAMPLE_RATE

    assert web_app._segment_starts(5 * samples_per_second) == [0]
    assert web_app._segment_starts(21 * samples_per_second) == [
        0,
        5 * samples_per_second,
        10 * samples_per_second,
        15 * samples_per_second,
    ]


def test_text_search_returns_best_window_for_each_clip(monkeypatch):
    record = web_app.AudioRecord(
        id="clip",
        name="clip.mp3",
        path=Path("clip.mp3"),
        segments=(
            web_app.AudioSegment(0.0, 10.0, torch.tensor([1.0, 0.0])),
            web_app.AudioSegment(5.0, 15.0, torch.tensor([0.0, 1.0])),
        ),
        duration_seconds=15.0,
    )
    monkeypatch.setattr(web_app, "_corpus", {"clip": record})
    monkeypatch.setattr(
        web_app,
        "_encode_text",
        lambda texts, runtime: torch.tensor([[0.1, 0.9]]),
    )

    matches = web_app._rank_audio("driving drums", 1, runtime=object())

    assert len(matches) == 1
    assert matches[0]["segment_start_seconds"] == 5.0
    assert matches[0]["segment_end_seconds"] == 15.0
    assert abs(matches[0]["score"] - 0.9) < 1e-6


def test_single_clip_search_ranks_matching_windows(monkeypatch):
    record = web_app.AudioRecord(
        id="single",
        name="single.mp3",
        path=Path("single.mp3"),
        segments=(
            web_app.AudioSegment(0.0, 10.0, torch.tensor([1.0, 0.0])),
            web_app.AudioSegment(5.0, 15.0, torch.tensor([0.0, 1.0])),
            web_app.AudioSegment(10.0, 20.0, torch.tensor([0.6, 0.8])),
            web_app.AudioSegment(15.0, 25.0, torch.tensor([0.1, 0.9])),
        ),
        duration_seconds=25.0,
    )
    monkeypatch.setattr(
        web_app,
        "_encode_text",
        lambda texts, runtime: torch.tensor([
            [0.0, 1.0] if text == "piano enters" else [1.0, 0.0]
            for text in texts
        ]),
    )

    matches = web_app._rank_record_segments(
        "piano enters", record, top_k=2, runtime=object()
    )

    assert [match["segment_start_seconds"] for match in matches] == [5.0, 15.0]
    assert all(match["audio_url"] == "/api/locate/audio/single" for match in matches)


def test_single_clip_api_persists_and_restores_index(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    index_dir = tmp_path / "locator-indexes"
    active_index = index_dir / "active.json"
    monkeypatch.setattr(web_app, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(web_app, "LOCATOR_INDEX_DIR", index_dir)
    monkeypatch.setattr(web_app, "LOCATOR_ACTIVE_INDEX", active_index)
    monkeypatch.setattr(web_app, "_locator_record", None)
    monkeypatch.setattr(web_app, "_ensure_runtime", lambda: object())
    monkeypatch.setattr(
        web_app,
        "_encode_audio_segments",
        lambda path, runtime: (
            (
                web_app.AudioSegment(0.0, 10.0, torch.tensor([1.0, 0.0])),
                web_app.AudioSegment(5.0, 15.0, torch.tensor([0.0, 1.0])),
            ),
            15.0,
        ),
    )
    monkeypatch.setattr(
        web_app,
        "_encode_text",
        lambda texts, runtime: torch.tensor([
            [0.0, 1.0] if text == "piano enters" else [1.0, 0.0]
            for text in texts
        ]),
    )

    with TestClient(web_app.app) as client:
        indexed = client.post(
            "/api/locate",
            files={"file": ("sample.wav", b"original audio", "audio/wav")},
        )
        assert indexed.status_code == 200
        record = indexed.json()
        assert record["segments"] == 2
        source_path = upload_dir / f"{record['id']}.wav"
        index_path = index_dir / f"{record['id']}.pt"
        assert source_path.exists()
        assert index_path.exists()
        assert active_index.exists()

        search = client.post(
            "/api/retrieve/segments",
            json={"query": "piano enters", "audio_id": record["id"], "top_k": 1},
        )
        assert search.status_code == 200
        match = search.json()["matches"][0]
        assert match["segment_start_seconds"] == 5.0
        assert match["segment_end_seconds"] == 15.0
        assert match["score"] == 1.0
        assert client.get(match["audio_url"]).content == b"original audio"

        comparison = client.post(
            "/api/retrieve/compare-segments",
            json={
                "queries": ["piano enters", "bright guitar solo"],
                "audio_id": record["id"],
            },
        )
        assert comparison.status_code == 200
        comparisons = comparison.json()["comparisons"]
        assert len(comparisons) == 2
        assert [window["score"] for window in comparisons[0]["windows"]] == [0.0, 1.0]
        assert [window["score"] for window in comparisons[1]["windows"]] == [1.0, 0.0]
        assert comparisons[0]["best_match"]["segment_start_seconds"] == 5.0
        assert comparisons[1]["best_match"]["segment_start_seconds"] == 0.0
        too_many_queries = client.post(
            "/api/retrieve/compare-segments",
            json={
                "queries": [f"prompt {index}" for index in range(6)],
                "audio_id": record["id"],
            },
        )
        assert too_many_queries.status_code == 422

        monkeypatch.setattr(web_app, "_locator_record", None)
        web_app._restore_locator_record()
        assert client.get("/api/locate").json()["clip"]["id"] == record["id"]
        assert client.get(match["audio_url"]).content == b"original audio"
        assert source_path.exists()
        assert index_path.exists()
