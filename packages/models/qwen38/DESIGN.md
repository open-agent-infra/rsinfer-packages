# qwen38 Package Design

- **Model Family**: `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM` (`qwen3_5`, `qwen3_5_text`).
- **State Requirements**: `kv.paged` (full-attention layers) + `gdn.slots` (linear GDN/Mamba layers).
- **Speculative Decoding**: Implements `DraftModel` and `ModelTransferDescriptor` (`draft_layer = num_hidden_layers`, `draft_weight_prefixes = ("mtp.",)`), enabling heterogeneous EAGLE P-off / D-on PD disaggregation automatically via `TransferableStore`.
- **Cross-Package Wiring**:
  - Reads `model.path`, `model.hf_config`, `model.dtype` from core (`core.state.weights`).
  - Uses standard layers (`layers-common`, `layers-std`) and selects fastest kernels dynamically from `kernels.catalog@1`.
  - Exposes CLI serving & checkpoint recipe via `recipe.py` (`[entry] recipe`).
