# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
"""DeepSeek-V4.1-Flash's CUDA engine over two DGX Sparks (TP=2): weights, prepared folders, the forward, the engine.

Torch and Triton are imported inside the modules that need them; ``config`` and ``topology`` are host-only."""
