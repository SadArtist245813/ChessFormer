# Attribution and provenance

This project was implemented with OpenAI Codex assistance for the project owner.
The owner should review, understand, and retain attribution for submitted work.

- The specialist's square-token, dynamic geometric bias and action-head concepts
  are inspired by Monroe et al., *Chessformer: A Unified Architecture for Chess
  Modeling*, ICLR 2026, arXiv:2605.19091. This is a simplified vision adaptation,
  not the paper's code or weights.
- Generalist weights: Meta's DINOv2-Small, Apache-2.0, distributed through
  `facebook/dinov2-small`; source/model card and paper linked in the README.
- LoRA: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
  Low-rank modules here are a direct implementation of the published equation.
- Chess rules, SVG graphics and data replay: python-chess (GPL-3.0-or-later).
  Retain applicable license notices when redistributing code/graphics.
- Source games: Angel Uriot's Chess Games, dataset README declares MIT and lists
  collection provenance. Confirm source/underlying dataset terms before publication.
- Other dependencies retain their own licenses. Do not relicense pretrained
  weights, source games, or dependency graphics as original work.
