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

`vision_chess/specialist/model.py`

Each 112 × 112 image is divided into 64 patches of 14 × 14 pixels, so each patch represents one chess square. The patches become 128-dimensional embeddings and pass through four transformer blocks with four attention heads each. Learned rank and file embeddings preserve square locations. Dynamic geometry attention learns relationships between squares, while game metadata supplies information such as whose turn it is and castling rights. The move head scores 1,968 possible moves.

These choices reflect the task: piece locations and pawn direction matter, so the model does not assume that rotating, flipping, or cropping a board preserves its label. Instead, training uses mild brightness, contrast, and saturation augmentation, which changes appearance without changing the recorded move.

Training uses AdamW, a peak learning rate of 0.0003, and batches of 32. Regularization includes weight decay of 0.05, dropout of 0.1, stochastic depth up to 0.05, and label smoothing of 0.05. Gradient clipping limits the gradient norm to 1.0. The learning rate warms up during the first 10% of training steps, then follows cosine decay. The best checkpoint is selected using the lowest validation loss. Early stopping is configured to stop after three epochs without sufficient improvement. The recorded run completed all eight epochs and selected epoch eight.

The training and validation curves show loss and accuracy over time. In this run, training loss fell from 5.77 to 3.80, while validation loss fell from 4.78 to 3.77. The selected checkpoint achieved 19.82% legal top-1 validation accuracy. Training loss includes label smoothing, so its numerical value is not directly equivalent to validation loss.

## 6. The generalist

The generalist uses DINOv2-Small, a pretrained vision transformer. It is appropriate because the input is a chessboard image, and its patch-based architecture preserves spatial features that can be used to predict starting and destination squares. The Small variant also offers a practical balance between model capacity and computing cost. It is a suitable choice.

DINOv2 processes each 112 × 112 image as 64 patches plus a classification token. Its backbone has 12 transformer blocks with 384-dimensional embeddings. The classification token is discarded and it uses the square features, combined with game metadata, to predict scores for 1,968 moves.

The model is adapted using LoRA: rank-8 adapters are added to the query and value projections in each attention block. These learn chess-specific adjustments while preserving the original pretrained weights.
- Trained: LoRA adapters, game-metadata embedding, final layer normalization, and move-prediction head.
- Frozen: all original DINOv2 backbone parameters.
This configuration has approximately 22.7 million total parameters, of which about 623,000 are trained. The pretrained weights are still used during every prediction; freezing them only prevents training from changing them.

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
42, learning rate 0.0003, and training-image augmentation. Training-loop time sums 
the recorded training time across epochs and  Elapsed time also includes validation.
CPU allocation, peak RAM use, peak GPU memory use and energy consumption were
not recorded in the supplied artifacts.

## 8. Interpretation

Unfortunately due to the time stress between other projects, finals and work, a generalist run was not completed due to HPC package issues. I also would have loved to test different model parameters and reinforcment learning, but I guess I will have to do that on my free time.

## Run Using the Notebook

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

### Saved Outputs and Submission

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
