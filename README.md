# FIGMA: Towards FIne-Grained Music retrievAl

This repository contains the authors' inference implementation and a local web
demonstration for the FIGMA model. FIGMA retrieves music from detailed natural
language descriptions that can specify tempo, key, chord progression, and beat
structure as well as genre and mood.

- **Paper:** [arXiv:2606.06615](https://arxiv.org/abs/2606.06615)
- **Project page:** [nishitanand.github.io/figma-website](https://nishitanand.github.io/figma-website)
- **Official checkpoint:** [nishitanand/FIGMA](https://huggingface.co/nishitanand/FIGMA)
- **FGMCaps benchmark:** [nishitanand/FGMCaps-benchmark](https://huggingface.co/datasets/nishitanand/FGMCaps-benchmark)

## What is included

- The original command-line inference pipeline in `inference.py`.
- The original FIGMA model implementation in `figma_model.py`, with an added
  frame-to-token similarity method for visualizing the trained projection heads.
- A FastAPI-backed, dark-themed local research interface in `web_app.py` and
  `static/`.
- A helper that downloads the official checkpoint to `models/figma.ckpt`.

The clone does not include model weights or audio. The official checkpoint is
about 3.84 GB. The first model load also downloads the pretrained MuQ and E5
encoder files from Hugging Face.

## Windows setup

Python 3.12 or newer is recommended. In PowerShell, from the repository folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_model.py
.\.venv\Scripts\python.exe -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). If using a different
Python launcher or environment, run the same commands with that environment's
Python executable. Set `FIGMA_CHECKPOINT` to use a checkpoint at another path.

Checkpoint use is restricted to **non-commercial research** under CC BY-NC 4.0.
The benchmark dataset is separately licensed CC BY-NC-SA 4.0. Review both
licenses and attribute MuQ and E5 before using the model or data.

## Demonstrating retrieval

1. Select **Load FIGMA model** and wait for the real checkpoint and encoders to
   initialize. The status shows the inference device.
2. Under **Text → Audio**, add up to 20 local audio clips (50 MiB each). Enter a
   musical description and search. Each clip is encoded as overlapping 10-second
   windows with a 5-second stride. Results show the best-scoring window per clip,
   ranked by cosine similarity between FIGMA's actual text and audio embeddings;
   playback is limited to that window. Indexing time grows with clip length because
   each window runs through the model. Select **Find in one clip** to index just
   one file and rank up to five strongest non-overlapping matching windows; use
   **Clear results** to clear the display without deleting the uploaded source or
   its saved window embeddings. Expand **Compare descriptions across the track**
   to enter 2–5 descriptions and compare each description's real FIGMA cosine
   similarity across every window; select any timeline cell to audition it.
   Timeline colors use the same fixed cosine range (−1 to 1) across prompts.
3. Under **Audio → Text**, upload a clip and enter at least two candidate
   descriptions, one per line. FIGMA ranks those descriptions against the
   uploaded audio. Similarities are relative to the candidates supplied.
4. Choose **Inspect alignment** on a result to display the actual projected
   MuQ-frame × E5-token cosine similarities. The heatmap is a model-feature
   visualization, not an evaluation score or ground-truth annotation.

Text → Audio analyzes each clip in overlapping 10-second windows, 5 seconds
apart, after conversion to mono 24 kHz. A final short window is zero-padded to
10 seconds for model input. The returned interval is the audio range actually
present in that window; it is a window-level match, not precise event
localization. Audio → Text analyzes the first 10 seconds. Scores are raw cosine
similarities—not confidence or probabilities. The uploaded collection is held
in the running process and is cleared on server restart. Audio is stored
temporarily in the repository's ignored `data/` directory and is only served by
the local app.

Single-clip search keeps the uploaded source under `data/uploads/` and saves its
window embeddings under `data/locator-indexes/`. The latest indexed clip and
index are restored when the local server starts, and older indexed clips are
retained when another clip is indexed. **Clear results** only clears the visible
search results; it does not delete saved audio or indexes. No separate trimmed
audio files are created.

## Architecture

FIGMA uses frozen MuQ audio and multilingual E5 text encoders. Two projection
heads—each two Transformer encoder layers followed by a linear map—project
features to a shared 512-dimensional space. Retrieval uses normalized global
embeddings (mean-pooled audio frames and the E5 `[CLS]` token). Training also
uses frame-level audio and token-level text features in a multi-view contrastive
objective. The inference repository does not include the training pipeline.

The interface's alignment view applies the released projection heads to the
encoder sequences and displays their pairwise cosine similarities. Local
retrieval scores and this heatmap are computed from the checkpoint and user
inputs; cosine similarity is not a calibrated probability.

## Paper-reported results

The benchmark charts in the interface are **reported paper values**, not
results generated on the local machine. The paper reports the following R@1:

| Benchmark | Direction | FIGMA | LAION-CLAP (Music) |
| --- | --- | ---: | ---: |
| MusicBench | Text → Audio | 34.52% | 25.38% |
| MusicBench | Audio → Text | 39.09% | 25.38% |
| FMACaps-Eval | Text → Audio | 13.00% | 2.60% |
| FMACaps-Eval | Audio → Text | 13.20% | 3.00% |

These are cited from the paper's MusicBench and FMACaps-Eval result tables.
The local demo does not download the benchmark corpus or implement LAION-CLAP;
the FIGMA-vs-CLAP view is therefore a paper-reported comparison only.

FGMCaps contains 380,878 training pairs and a 10,000-pair test set, with
descriptions of chord, tempo, beat, key, genre, and mood. The public benchmark
is hosted as Parquet on Hugging Face and is not downloaded by this application.
Local clip exploration displays only files uploaded by the presenter.

## Command-line inference

```powershell
.\.venv\Scripts\python.exe inference.py --checkpoint .\models\figma.ckpt `
  --audio_dir .\clips --query "A song in F minor at 120 BPM in 4/4 time" --topk 5
```

Programmatic inference is also available through `Figma.from_checkpoint`,
`Figma.encode_text`, and `Figma.encode_audio` in `figma_model.py`.

## Citation

```bibtex
@inproceedings{figma2026,
  title     = {FIGMA: Towards FIne-Grained Music retrievAl},
  author    = {Anand, Nishit and Seth, Ashish and Ghosh, Sreyan and Manocha, Dinesh and Duraiswami, Ramani},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics},
  year      = {2026},
  url       = {https://arxiv.org/abs/2606.06615}
}
```

## License

The original repository code is MIT-licensed. The model checkpoint is
non-commercial research use under CC BY-NC 4.0 because it bundles MuQ weights;
E5 is MIT-licensed. The FGMCaps benchmark has a separate CC BY-NC-SA 4.0 license.
