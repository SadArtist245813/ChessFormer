# Verification performed

Test environment: isolated local Python 3.10.11, PyTorch **1.13.1+cpu**,
Transformers **4.40.2**, NumPy 1.26.4, PyArrow 17.0.0, Pillow 10.4.0.
This verifies compatibility with an older supported PyTorch API.
No GPU or CUDA performance claim follows from these CPU tests.

- Seven automated tests passed: 1,968-action coverage (including castling and
  promotion), square/image orientation, metadata and image tensor shape,
  specialist image/geometry gradients, LoRA's initial identity and frozen base,
  actual Transformers DINOv2 adapter gradients, adapter-only state, metrics,
  source replay/rendering, game/position split integrity, refusal to overwrite
  prepared data, and safe checkpoint round trips.
- Full end-to-end smoke run used **actual pinned pretrained DINOv2-Small weights**,
  not a substitute model. Both specialist and generalist trained for two epochs
  on 210 positions from 70 synthetic legal random games. Both produced validation
  histories, selected checkpoints, final evaluation, PNG figures, and a report.
  Both checkpoint types reloaded successfully.
- The Jupyter harness was executed cell by cell with CPU/synthetic-data overrides,
  including actual training of both models, plotted images/curves, and final
  evaluation. Notebook JSON schema and all code cells were validated.
- All five validation-only ablation variants executed successfully on the smoke data.
- Generated training/comparison figures were visually inspected for layout.

The smoke accuracies are intentionally not presented as assignment results:
random legal moves are not a human chess benchmark. No assignment test data was
used for development verification. The real Parquet subset, final selected
weights, validation ablations and final comparison still require a full notebook training run.

Actual training throughput and final human-game performance depend on the
notebook environment and chosen dataset size. Tests use synthetic legal games,
not the assignment's held-out data.
