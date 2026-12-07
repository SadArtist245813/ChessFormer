# Vision Chess: A Specialist Versus a Generlist

## Problem

Predict the next recorded human move from a clean digital chessboard image, using
plus turn, castling rights, en-passant availability, halfmove clock and repetition
metadata.

This problem is worth investigating in order to see if using vision_transformers could produces results 
of human made moves. Confirming this idea can then allow reinforcement learning to be applied.

## Project files

| Folders | Purpose |
| --- | --- |
| `vision_chess` | The contents of the specialist and generalist |
| `vision_runs` | Model weights and statistics |
| `chess and chess-1.11.2.dist-info` | My way of allowing the hpc to understand the python chess package |
| `data` | The orginal and statistics from https://github.com/angeluriot/Chess_games|

| Files | Purpose |
| --- | --- |
| `best.py` | Model weights |

## Data

Source: [Angel Uriot's Chess Games](https://github.com/angeluriot/Chess_games),

The orginal dataset in the data folder was transformed to represent still close up positions of the board.
This keeped images more consistent and processable giving less constaints of the board itself being processed.

5,000 games were randomly selcted and and up to four positions from each game were sampled.
Each position was then transfomed into a 112 × 112 color image. Each imaged had information 
such as whose turn it is, castling rights, and which moves are legal. Exact duplicate games were
discarded.

80/10/10 train/validation/test

## Metric

| Metric | Purpose |
| --- | --- |
| Legal top-1 accuracy (primary) | Measures how often the highest-scoring legal move matches the recorded human move. |
| Legal top-3 accuracy | Measures how often the recorded move appears among the top three legal predictions. |
| Raw accuracy | Measures accuracy without filtering illegal moves. |
| Illegal prediction rate | Measures how often the unfiltered prediction is illegal. |
| Loss | Guides training and selects the best checkpoint using validation loss. |
| Training time | Measures how long each model takes to train. |
| Parameter count | Shows model size and the number of weights being trained. |

Together, they show prediction quality, reliance on filtering, and computational cost. 
Matching a human move does not necessarily mean choosing the strongest chess move.


## Work That Influenced The approach

- [Chessformer, Monroe et al., ICLR 2026](https://arxiv.org/abs/2605.19091):
  square tokens, board-conditioned geometric attention biases and source/destination
  policy structure. The visual embeddings and simplified pooled template generator
  are inspired by, not an exact reproduction of, this architecture. The paper's value head, 
  Elo inputs, or seven-board history.
- [Vision Transformer](https://arxiv.org/abs/2010.11929): image patch embeddings and attention.
- [DINOv2](https://arxiv.org/abs/2304.07193): a general visual foundation model;
  [official model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md).
- [LoRA](https://arxiv.org/abs/2106.09685): low-rank updates of frozen matrices.
  The small `LoRALinear` a explicit implementation of W(x) + alpha/r B(A(x)).It is not copied from PEFT. 
  A is Kaiming initialized, B starts at zero.
- [Decoupled weight decay](https://arxiv.org/abs/1711.05101),
  [stochastic depth](https://arxiv.org/abs/1603.09382), warmup/cosine schedules.
- Piece graphics and chess rules come from [python-chess](https://python-chess.readthedocs.io/), and
  rendered using [resvg-py](https://pypi.org/project/resvg-py/).

## The Specialist Model

`vision_chess/specialist/model.py`: a from-scratch square-aligned visual transformer.

- A shared 14x14-pixel patch projection maps each board square to a token:
  64 tokens, width 128, four pre-norm transformer blocks, four attention heads.
- Learned row and column embeddings keep rank/file structure explicit. Square locations 
  and pawndirection affect legal moves.
- A global board summary dynamically mixes eight learned 64x64 attention-bias
  templates per head, while dot-product attention models content relationships.
  These templates are learned, not hard-coded piece-movement rules.
- The output head scores source/destination pairs through query/key dot products,
  with separate promotion offsets. The action vocabulary includes castling,
  en passant and all four promotion choices.
- Photometric brightness/contrast/saturation variation preserves piece locations
  and the label. Three board palettes are assigned deterministically across splits.
- AdamW, matrix weight decay 0.05, dropout 0.1, stochastic depth up to 0.05,
  label smoothing 0.05, clipping 1.0, 10% linear warmup then cosine decay to 10%
  of peak learning rate. Peak learning rate 3e-4, best validation CE checkpoint and patience 3.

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

## 7. Results and Compute

Resualts shown in vision_runs/run

| Metric | Specialist |
| --- | --- | --- |
| Validation positions | 1,877 |
| Legal top-1 accuracy (primary) | 19.82% |
| Legal top-3 accuracy | 38.52% |
| Raw top-1 accuracy | 14.86% |
| Raw illegal prediction rate | 30.21% |
| Validation cross-entropy loss | 3.7729 |

The specialist matched the recorded human move in about one in five validation
positions after filtering illegal moves.

### Parameters Trained and Compute Used

| Measurement | Specialist |
| --- | --- | --- |
| Trainable parameters | 1,047,476 |
| Completed epochs | 8 |
| Selected checkpoint epoch | 8 |
| Batch size | 32 |
| Training samples | 15,807 |
| Total training-loop time | 541.17 seconds (9.02 minutes) |
| Total elapsed run time | 592.69 seconds (9.88 minutes) |
| Reported GPU | NVIDIA A100-PCIE-40GB |
| CUDA runtime / PyTorch | 12.9 / 2.13.0 |

All specialist parameters were trained. The run used CUDA, seed
42, learning rate 0.0003,
and training-image augmentation. Training-loop time sums the recorded training
time across epochs; elapsed time also includes validation and other run overhead.
CPU allocation, peak RAM use, peak GPU memory use and energy consumption were
not recorded in the supplied artifacts.

### Performance against training-set size

This run used all 15,807 positions in the prepared training split.
No separate 10%, 25% or 50% runs were supplied, so a training-set-size comparison
cannot be reported. Generalist and held-out test measurements are still needed
to complete the two-model results comparison.

## 8. Interpretation

After running, discuss whether square alignment and geometry helped the specialist,
whether general visual pretraining transferred to small chess sprites, data efficiency,
train-vs-validation gaps, illegal raw predictions, promotions and clock/context
limitations. Neither model sees the historical plans, Elo or player style that can
influence the human target. Losing to the foundation model is a valid outcome.

## Run using the notebook

Use the separate notebooks with the packages in `requirements.txt`.
The first generalist run needs the pinned DINOv2 weights cached or downloaded.

1. Open `vision_chess/specialist_harness.ipynb` and select your Python kernel.
2. Set `DATA` to the folder containing prepared `manifest.json` and `positions.sqlite`; set epochs, batch size and output paths.
3. Run the specialist notebook to load data, preview images, train and show metrics, curves and prediction examples.
4. Open `vision_chess/generalist_harness.ipynb` and train the generalist separately using the same dataset and output root.
5. Review both models' validation results, then use `vision_chess/vision_harness.ipynb` to compare saved results.
6. After choices are fixed, set `RUN_FINAL_TEST=True` in the comparison notebook and run the final evaluation once.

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
