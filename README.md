# Vision Chess: a specialist versus an adapted vision foundation model

## 1. Problem

Predict the next **recorded human move** from a clean digital chessboard image,
plus turn, castling rights, en-passant availability, halfmove clock and repetition
metadata. This is human behavior prediction, not engine-optimal move selection.
The image always shows White at the bottom. This project does not recognize
photographed boards or infer a full chess state from an arbitrary screenshot.

## 2. Data

Source: [Angel Uriot's Chess Games](https://github.com/angeluriot/Chess_games),
the user's existing `data/dataset.parquet`; the dataset describes an MIT license.
Use the source README for full provenance and underlying collection credits.
No external chess move labels or pretrained chess weights are used.

Default subset: randomly choose up to 5,000 full games, sample
up to four positions per game after 20 plies and before ply 160. The maximum is
20,000 images before cleaning. Actual sizes are written to `manifest.json`.
The first 20 plies are omitted to reduce opening memorization. Images are
112x112 RGB, stored as compressed PNG blobs in one SQLite file, rather than
millions of individual image files. Rendering is deterministic and cached once.

Whole-game move-list fingerprints determine fixed 80/10/10 train/validation/test
partitions. Exact duplicate games are discarded. Positions appearing across
partitions (same board, turn, castling, legal en-passant) are removed from **all**
partitions. Repeated positions within a partition are deduplicated; the first
sampled recorded target is kept. A position can admit several reasonable moves,
so one recorded label does not capture all chess quality. Dataset fingerprint,
sampled source row indices, cleaning counts and seed are recorded. This controls
exact leakage, not every similarity between related opening/game positions.

Split labels are not supplied to the models. Neither model receives FEN piece
placement, piece classes, engine scores, or the target in its input. The FEN is
used only offline for rendering, state metadata, and a common rules-based legal
move mask. Thus the primary constrained metric assumes access to a rules engine
and true board state outside the image model. We additionally report unfiltered
accuracy and illegal-prediction rate so that this assistance is visible.

## 3. Metric

Primary: legal-move-filtered top-1 recorded-move match. Secondary: legal top-3,
unfiltered top-1, raw illegal prediction rate, and unfiltered cross entropy.
Both models use the same 1,968-action vocabulary, images, metadata and masks.
No legal mask depends on the recorded target. Train loss uses label smoothing;
validation/test loss is ordinary unsmoothed CE, so the loss curves are not
identical objectives. Train accuracy is online with dropout; validation is eval mode.
This is not a win-rate or Elo benchmark. Final test is intentionally gated until
all validation-only decisions are fixed, then both selected checkpoints are tested once.

## 4. Work that influenced the approach

- [Chessformer, Monroe et al., ICLR 2026](https://arxiv.org/abs/2605.19091):
  square tokens, board-conditioned geometric attention biases and source/destination
  policy structure. Our visual embeddings and simplified pooled template generator
  are **inspired by**, not an exact reproduction of, this architecture. We do not
  include the paper's value head, Elo inputs, or seven-board history.
- [Vision Transformer](https://arxiv.org/abs/2010.11929): image patch embeddings and attention.
- [DINOv2](https://arxiv.org/abs/2304.07193): a general visual foundation model;
  [official model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md).
- [LoRA](https://arxiv.org/abs/2106.09685): low-rank updates of frozen matrices.
  The small `LoRALinear` is our explicit implementation of W(x) + alpha/r B(A(x));
  it is not copied from PEFT. A is Kaiming initialized, B starts at zero.
- [Decoupled weight decay](https://arxiv.org/abs/1711.05101),
  [stochastic depth](https://arxiv.org/abs/1603.09382), warmup/cosine schedules.
- Piece graphics and chess rules come from [python-chess](https://python-chess.readthedocs.io/),
  rendered using [resvg-py](https://pypi.org/project/resvg-py/), not hand-labeled screenshots.

Implementation assistance: OpenAI Codex generated and tested this pipeline with
the project owner. Review the code, retain attribution, and be able to explain it.
Library, graphics, data and pretrained-weight licenses remain applicable.

## 5. The specialist model

`specialist/model.py`: a from-scratch square-aligned visual transformer.

- A shared 14x14-pixel patch projection maps each board square to a token:
  64 tokens, width 128, four pre-norm transformer blocks, four attention heads.
- Learned row and column embeddings keep rank/file structure explicit. Arbitrary
  translation/rotation invariance is inappropriate: square locations and pawn
  direction affect legal moves. No crops, flips, rotations, MixUp or CutMix.
- A global board summary dynamically mixes eight learned 64x64 attention-bias
  templates per head, while dot-product attention models content relationships.
  These templates are learned, not hard-coded piece-movement rules.
- The output head scores source/destination pairs via query/key dot products,
  with separate promotion offsets. The action vocabulary includes castling,
  en passant and all four promotion choices.
- Photometric brightness/contrast/saturation variation preserves piece locations
  and the label. Three board palettes are assigned deterministically across splits.
- AdamW, matrix weight decay 0.05, dropout 0.1, stochastic depth up to 0.05,
  label smoothing 0.05, clipping 1.0, 10% linear warmup then cosine decay to 10%
  of peak LR. Peak LR 3e-4; best validation CE checkpoint, patience 3.

These are starting hypotheses, **not claimed measured improvements**. The
validation-only ablation script compares the same control against no appearance
augmentation, no regularization bundle, constant LR, and no dynamic geometry.
It reports completed epochs so unequal-length trials are not mistaken for
equal-compute evidence. Use those measurements to justify choices in the submission.

## 6. The generalist

`generalist/model.py`: pretrained **DINOv2-Small**, `facebook/dinov2-small`, pinned
revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. General visual pretraining
on LVD-142M, not chess training. This is a domain-appropriate vision foundation
model, not a pretrained specialist like Maia or DSC.

The 12-layer, width-384, patch14 backbone processes the **same 112x112 input**;
interpolated pretrained positional embeddings give 64 patch tokens plus CLS.
Discard CLS and retain spatial patch tokens for source/destination prediction.
The original backbone weights stay frozen. Rank-8, alpha-16 LoRA updates are
trained in every query and value projection. LoRA dropout 0.05; a new state
embedding, output normalization, and the same kind of move head are trained.
Peak LR 1e-4, with the same optimizer/schedule/evaluation protocol as the specialist.

This is real PEFT inside the vision backbone, not just a frozen-feature classifier.
`best.pt` saves **only LoRA and task-head/state weights**, plus the base-model ID
and pinned revision. Reload downloads/reuses the exact base checkpoint and applies
the saved trainable weights. Cached backbone data is never committed as our work.

112px is a deliberate resolution/compute compromise: square boundaries exactly align with
patch14, reducing attention from 256 patch tokens at 224px to 64. Some fine visual
detail and pretraining resolution may be sacrificed. It is a hypothesis to evaluate.

## 7. Results and compute

**Final training results are pending. No test accuracy is fabricated.** Local synthetic
smoke tests verify mechanics; they are not assignment performance results.
The notebook generates `RESULTS.md` after final evaluation with measured accuracy, selected epoch, total/trainable
parameters, training wall hours, and validation-only ablations.

The notebook records each epoch's training/validation time and overall wall time,
plus device information, parameter counts and seeds. Training stops at the chosen
epoch count or by validation-based early stopping. There are no scheduler scripts,
hardware-specific environment installers, benchmarks, or enforced wall-time cutoffs.
Use the editable game count, positions per game and epochs to control the workload.
Actual runtime depends on the notebook's selected device; a 12-hour completion
time cannot be guaranteed without measuring that environment.

## 8. Interpretation

After running, discuss whether square alignment and geometry helped the specialist,
whether general visual pretraining transferred to small chess sprites, data efficiency,
train-vs-validation gaps, illegal raw predictions, promotions and clock/context
limitations. Neither model sees the historical plans, Elo or player style that can
influence the human target. Losing to the foundation model is a valid outcome.
Do not claim an ablation helped unless its validation result supports that claim.

## Run using the notebook

Open **`vision_chess/vision_harness.ipynb`** and select your Python kernel.
Use an environment with the packages in `requirements.txt`; there is no special
hardware setup. The first generalist run downloads the pinned DINOv2 checkpoint.

1. Set `PROJECT_DIR` to the ChessFormer repository root and `SOURCE` to the Parquet file.
2. Set the game count, positions per game, batch size, epochs and output paths.
3. Run the setup, preparation and preview cells.
4. Run the training cell: it calls the separate specialist/generalist `train()` functions.
5. Inspect the curves and optional validation-only ablations.
6. Fix your choices, set `RUN_FINAL_TEST=True`, and run the final comparison cell once.

The notebook automatically selects CUDA if available, otherwise CPU, and defaults
to zero data-loader workers for reliable notebook use. All model code remains in
separate readable `model.py` files; training entry points remain in their own
`train.py` files. There is no requirement to run anything from a terminal.

### Saved outputs and submission

Each model saves `best.pt`, `history.csv`, `steps.json`, `summary.json`,
`settings.json` and `training_curves.png`. Final evaluation adds `final_test.json`,
`comparison.csv`, `comparison.png` and `RESULTS.md`. The specialist checkpoint
contains full weights; the generalist contains only LoRA and task weights.

Weights retain `config/model/tokens/epoch` fields in a versioned vision format.
Configuration and auxiliary metadata are JSON strings inside the `.pt` file for
portable safe loading; `read_checkpoint()` decodes them. Load using
`vision_chess.engine.load_weights`, not the old move-history loader.

Commit source, notebook, README, final curves, measured reports and selected weights.
Use Git LFS for any file above GitHub's 100 MB limit. Do not commit generated image
datasets, downloaded foundation-model caches, or virtual environments. Complete
the results interpretation in your own words and submit the repository URL.
