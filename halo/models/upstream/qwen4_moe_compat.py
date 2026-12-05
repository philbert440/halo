"""Zero-install ``qwen4_moe`` (``Qwen/Qwen4-35B-A3B``) support on ``transformers==5.24.1`` by aliasing Halo's native
``qwen4_exp`` implementation; a no-op once an upstream ``transformers`` release ships ``qwen4_moe`` natively."""

from copy import deepcopy

from huggingface_hub.dataclasses import strict
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText
from transformers.conversion_mapping import (
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
    MODEL_MAPPING_NAMES,
)


def register_qwen4_moe_compat() -> None:
    """Register ``qwen4_moe`` configs and model classes onto ``qwen4_exp`` when transformers lacks ``qwen4_moe``."""
    if "qwen4_moe" in CONFIG_MAPPING:
        return

    from transformers.models.qwen4_exp.configuration_qwen4_exp import (
        Qwen4ExpConfig,
        Qwen4ExpTextConfig,
        Qwen4ExpVisionConfig,
    )
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpModel,
        Qwen4ExpTextModel,
        Qwen4ExpVisionModel,
    )

    @strict
    class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
        """Text tower config for ``qwen4_moe_text`` carrying transformers 5.26 QSA defaults and MTP fields."""

        model_type = "qwen4_moe_text"
        indexer_n_heads: int = 4
        indexer_kv_heads: int = 1
        indexer_head_dim: int = 256
        indexer_budget: int = 2048
        indexer_compress_ratio: int = 4
        num_mtp_layers: int | None = None
        mtp_layer_types: list[str] | None = None

        def __post_init__(self, **kwargs):
            if self.num_mtp_layers is None:
                self.num_mtp_layers = kwargs.get("mtp_num_hidden_layers")
            if self.num_mtp_layers and self.mtp_layer_types is None:
                self.mtp_layer_types = (kwargs.get("mtp") or {}).get(
                    "layer_types", ["indexed_attention"] * self.num_mtp_layers
                )
            if self.mtp_layer_types is not None:
                self.mtp_layer_types = [
                    "indexed_attention" if layer == "full_attention" else layer for layer in self.mtp_layer_types
                ]
            super().__post_init__(**kwargs)

    @strict
    class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
        """Vision tower config for ``qwen4_moe_vision`` with ``out_hidden_size=2048`` default."""

        model_type = "qwen4_moe_vision"
        out_hidden_size: int = 2048

    @strict
    class Qwen4MoeConfig(Qwen4ExpConfig):
        """Composite multimodal config for ``qwen4_moe`` (``Qwen/Qwen4-35B-A3B``)."""

        model_type = "qwen4_moe"
        sub_configs_defaults = {
            "vision_config": Qwen4MoeVisionConfig,
            "text_config": Qwen4MoeTextConfig,
        }
        sub_configs = {
            "vision_config": Qwen4MoeVisionConfig,
            "text_config": Qwen4MoeTextConfig,
        }

        def __post_init__(self, **kwargs):
            if isinstance(self.vision_config, dict) and self.vision_config.get("model_type") == "qwen4_moe":
                self.vision_config["model_type"] = "qwen4_moe_vision"
            super().__post_init__(**kwargs)

    class Qwen4MoeVisionModel(Qwen4ExpVisionModel):
        """Vision tower wrapper bound to ``Qwen4MoeVisionConfig``."""

        config_class = Qwen4MoeVisionConfig

    class Qwen4MoeTextModel(Qwen4ExpTextModel):
        """Text backbone wrapper bound to ``Qwen4MoeTextConfig``."""

        config_class = Qwen4MoeTextConfig

    class Qwen4MoeModel(Qwen4ExpModel):
        """Composite backbone wrapper bound to ``Qwen4MoeConfig``."""

        config_class = Qwen4MoeConfig

    class Qwen4MoeForCausalLM(Qwen4ExpForCausalLM):
        """Causal-LM wrapper bound to ``Qwen4MoeTextConfig``."""

        config_class = Qwen4MoeTextConfig

    class Qwen4MoeForConditionalGeneration(Qwen4ExpForConditionalGeneration):
        """Multimodal VLM wrapper bound to ``Qwen4MoeConfig``."""

        config_class = Qwen4MoeConfig

    AutoConfig.register("qwen4_moe_text", Qwen4MoeTextConfig, exist_ok=True)
    AutoConfig.register("qwen4_moe_vision", Qwen4MoeVisionConfig, exist_ok=True)
    AutoConfig.register("qwen4_moe", Qwen4MoeConfig, exist_ok=True)

    AutoModel.register(Qwen4MoeVisionConfig, Qwen4MoeVisionModel, exist_ok=True)
    AutoModel.register(Qwen4MoeTextConfig, Qwen4MoeTextModel, exist_ok=True)
    AutoModel.register(Qwen4MoeConfig, Qwen4MoeModel, exist_ok=True)
    AutoModelForImageTextToText.register(Qwen4MoeConfig, Qwen4MoeForConditionalGeneration, exist_ok=True)
    AutoModelForCausalLM.register(Qwen4MoeTextConfig, Qwen4MoeForCausalLM, exist_ok=True)

    MODEL_MAPPING_NAMES.setdefault("qwen4_moe", "Qwen4MoeModel")
    MODEL_MAPPING_NAMES.setdefault("qwen4_moe_text", "Qwen4MoeTextModel")
    MODEL_MAPPING_NAMES.setdefault("qwen4_moe_vision", "Qwen4MoeVisionModel")
    MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES.setdefault("qwen4_moe", "Qwen4MoeForConditionalGeneration")
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.setdefault("qwen4_moe_text", "Qwen4MoeForCausalLM")

    exp_text_mapping = get_checkpoint_conversion_mapping("qwen4_exp_text")
    if exp_text_mapping is not None and get_checkpoint_conversion_mapping("qwen4_moe_text") is None:
        register_checkpoint_conversion_mapping("qwen4_moe_text", deepcopy(exp_text_mapping), overwrite=True)


register_qwen4_moe_compat()
