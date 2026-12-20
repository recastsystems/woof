# SPDX-License-Identifier: Apache-2.0
"""Optional, process-local Transformers AutoModel registration for Hex.

This module requires Transformers. Call register_transformers() explicitly.
No remote Python code, Hub request or generation mixin is needed.
"""
from pathlib import Path

from transformers import AutoConfig, AutoModel, PreTrainedConfig, PreTrainedModel

from .pretrained import HexConfig, HexForWeatherForecasting


class TransformersHexConfig(PreTrainedConfig):
    model_type = HexConfig.model_type

    def __init__(self, **kwargs):
        native = {k:kwargs.pop(k) for k in HexConfig.__dataclass_fields__ if k in kwargs}
        super().__init__(**kwargs)
        for k, value in HexConfig(**native).to_dict().items():
            if k != "model_type":
                setattr(self, k, value)

    def native(self):
        return HexConfig(**{k:getattr(self,k) for k in HexConfig.__dataclass_fields__})


class TransformersHexModel(PreTrainedModel):
    config_class = TransformersHexConfig

    def __init__(self, config, *, model=None):
        super().__init__(config)
        self.hex = model if model is not None else HexForWeatherForecasting(config.native())

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, config=None, **kwargs):
        path = Path(pretrained_model_name_or_path)
        if not path.is_dir() or args:
            raise ValueError("supply one local Hex checkpoint directory")
        if kwargs.get("trust_remote_code"):
            raise ValueError("Hex checkpoints contain data only. Omit trust_remote_code")
        native = HexForWeatherForecasting.from_pretrained(path)
        cfg = config or TransformersHexConfig(**native.config.to_dict())
        if cfg.native() != native.config:
            raise ValueError("runtime config differs from saved Hex configuration")
        return cls(cfg,model=native).eval()

    def save_pretrained(self, save_directory, **kwargs):
        if kwargs.get("push_to_hub"):
            raise ValueError("this adapter only writes local model folders")
        return self.hex.save_pretrained(save_directory)

    def forward(self, state=None, **kwargs):
        return self.hex(state, **kwargs)

    def generate(self, state=None, **kwargs):
        return self.hex.generate(state, **kwargs)


def register_transformers():
    """Register in this Python process only. Safe to repeat."""
    AutoConfig.register(HexConfig.model_type, TransformersHexConfig, exist_ok=True)
    AutoModel.register(TransformersHexConfig, TransformersHexModel, exist_ok=True)
