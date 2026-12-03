# Assignment coverage and completion status

| Requirement | Implemented evidence | What still requires the owner's training run/review |
|---|---|---|
| Ambitious deep learning task and attainable data | Image-based recorded chess move prediction; existing public Parquet games | Confirm approved project scope/proposal |
| Purpose-built specialist | `specialist/model.py`: square patch tokens, rank/file embeddings, dynamic geometry, from/to head | Evaluate design on validation data |
| Appropriate adapted generalist | `generalist/model.py`: pinned DINOv2-Small + query/value LoRA, task head | Train adapters on the notebook device |
| Literature grounding | README section 4 links Chessformer, ViT, DINOv2, LoRA and optimization sources | Explain which ideas were adopted and changed |
| Invariances / augmentation | Fixed orientation; only label-preserving color/brightness/contrast changes | Describe the label-preserving transformations |
| Regularization | Weight decay, dropout, stochastic depth, label smoothing, early stopping | Inspect train/validation gaps |
| LR schedule | Linear warmup followed by cosine decay; plotted actual LR | Inspect the measured learning-rate curve |
| Validation selection | Best unsmoothed validation CE, patience-based stopping | Inspect curves; freeze choices before testing |
| Fair comparison | Same generated dataset, metadata, mask, vocabulary and metrics | Run the final-test gate once for both selected checkpoints |
| Curves | Actual 2x4 epoch/step panels for each model | Commit final curves after training |
| Weights | Full specialist checkpoint; generalist adapters/task weights only | Include final `best.pt` files in the repository |
| Compute reporting | Per-epoch training/validation seconds, wall time, hardware and parameter counts | Include actual notebook measurements, not local smoke timings |
| Reproducibility | Fixed seeds, game fingerprints, source row indices, dataset hash, pinned base revision | Preserve environment and manifest; notebook settings |
| Eight-section README | Detailed package README; generated measured `RESULTS.md` | Complete interpretation in own words using real results |
| Optional data-efficiency study | Not part of the default bounded run | Optional 10/25/50/100% study must use the same fixed splits |

The chosen techniques are design decisions; no separate experimental evidence of their individual benefit is claimed. No email, Canvas submission, GitHub publication, or external training job was sent.
