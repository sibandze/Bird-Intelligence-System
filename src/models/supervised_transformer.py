# src/models/supervised_transformer.py
"""
Mel Spectrogram -> AudioTransformerInput -> Transformer Encoder
-> CLS Token (out[:, 0]) -> LayerNorm -> Linear -> GELU -> Dropout -> Linear -> Logits
"""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .encoder import Encoder


class SupervisedTransformer(nn.Module):
    """Supervised Transformer Classifier for Bird Species ID.

    Init policy (``model.init_std``):

    - ``null``: encoder keeps PyTorch's default init (Kaiming uniform
      for ``nn.Linear``, unit weight / zero bias for ``nn.LayerNorm``);
      head uses ``std=0.02``. Preserves the historical behavior.
    - positive float: every ``nn.Linear`` and ``nn.LayerNorm`` in both
      encoder and head is re-initialized with ``normal_(std=init_std)``
      on weight and zeroed bias (with LN weight reset to 1.0). GPT-2
      convention is ``0.02``; a from-scratch transformer at that value
      is the recommended default for Phase 2.4.

    Encoder parameters that are *not* inside ``nn.Linear`` or
    ``nn.LayerNorm`` — the CLS token in ``AudioTransformerInput`` and
    the positional embedding table in ``PositionalEncoding`` — are not
    re-initialized here. They already use ``std=0.02`` at construction
    time, which matches the recommended ``init_std`` value. If you set
    ``init_std`` to something other than ``0.02``, these two parameters
    stay at ``0.02`` — a small inconsistency worth noting but not
    worth coupling this file to those modules' internals.

    Norm placement (``model.norm_type``) is forwarded to the encoder,
    which passes it to each ``TransformerBlock``. ``"pre"`` is the
    recommended production setting; ``"post"`` is kept for ablation.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        num_classes: int,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        audio_cfg: Dict[str, Any] = config["audio"]
        model_cfg: Dict[str, Any] = config["model"]

        n_mels: int = audio_cfg["n_mels"]
        patch_size: int = model_cfg["patch_size"]
        embed_dim: int = model_cfg["embed_dim"]
        segment_size: int = audio_cfg["segment_size"]

        num_patches: int = segment_size // patch_size
        if num_patches < 1:
            raise ValueError(
                f"segment_size={segment_size} < patch_size={patch_size}; "
                f"no patches would be produced. Check audio.segment_seconds "
                f"and model.patch_size in configs/config.yaml."
            )
        max_len: int = num_patches + 1 + 10  # +1 CLS + buffer

        self.encoder: Encoder = Encoder(
            n_mels=n_mels,
            patch_size=patch_size,
            embed_size=embed_dim,
            num_layers=model_cfg["num_layers"],
            heads=model_cfg["heads"],
            device=device,
            forward_expansion=model_cfg["forward_expansion"],
            dropout=model_cfg["dropout"],
            norm_type=model_cfg["norm_type"],
            max_len=max_len,
        )

        self.head: nn.Sequential = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(model_cfg["dropout"]),
            nn.Linear(embed_dim, num_classes),
        )

        self._init_weights(init_std=model_cfg.get("init_std"))

    def _init_weights(self, init_std: Optional[float] = None) -> None:
        """Initialize ``nn.Linear`` / ``nn.LayerNorm`` modules.

        Args:
            init_std: If ``None``, only the head is (re-)initialized
                with ``std=0.02`` — the encoder keeps its constructor
                default. If a positive float, encoder and head are
                initialized uniformly with that std.
        """
        if init_std is not None:
            if isinstance(init_std, bool) or not isinstance(init_std, (int, float)):
                raise TypeError(
                    f"model.init_std must be a positive float or null; "
                    f"got {init_std!r} ({type(init_std).__name__})"
                )
            if init_std <= 0:
                raise ValueError(f"model.init_std must be > 0; got {init_std}")

        if init_std is None:
            modules = list(self.head.modules())
            std = 0.02
        else:
            modules = list(self.encoder.modules()) + list(self.head.modules())
            std = float(init_std)

        for m in modules:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: (B, n_mels, time)
            mask: (B, 1, 1, seq_len) optional

        Returns:
            (B, num_classes) logits
        """
        enc_out: torch.Tensor = self.encoder(x, mask)
        cls_token: torch.Tensor = enc_out[:, 0]
        logits: torch.Tensor = self.head(cls_token)
        return logits

    def get_encoder(self) -> Encoder:
        return self.encoder
