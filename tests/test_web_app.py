from pathlib import Path

import torch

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
