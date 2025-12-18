# Qwen3VL Implementation Study Guide

## Step-by-Step Process to Implement a Vision Encoder in llama.cpp

Based on analyzing the Qwen3VL implementation, here's the complete workflow:

---

## Phase 1: Python Conversion (HuggingFace → GGUF)

### Step 1: Create Vision Model Class in `convert_hf_to_gguf.py`

**Location**: Around line 4273 (after other vision models)

**Pattern**:
```python
@ModelBase.register("ModelNameForConditionalGeneration")  # HF model class name
class MyVisionModel(MmprojModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Extract and normalize vision config
        self.hparams_vision["num_attention_heads"] = self.hparams_vision.get("num_heads")
        self.hparams_vision["num_hidden_layers"] = self.hparams_vision.get("depth")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        # Set projector type
        self.gguf_writer.add_clip_projector_type("my_projector_name")

        # Set model-specific metadata
        self.gguf_writer.add_vision_use_gelu(True)  # or use_silu

    def modify_tensors(self, data_torch, name, bid):
        # Transform HF tensor names to GGUF names
        # Handle special cases (Conv3D splitting, QKV fusion, etc.)
        return [(self.map_tensor_name(name), data_torch)]
```

**Key Methods**:
1. `__init__`: Extract and normalize config from HuggingFace
2. `set_gguf_parameters`: Write model architecture metadata to GGUF
3. `modify_tensors`: Transform tensor names and shapes from HF to GGUF format

---

## Phase 2: GGUF Metadata Definition

### Step 2A: Add Projector Type to `gguf-py/gguf/constants.py`

**Location**: Line ~3367 (VisionProjectorType class)

```python
class VisionProjectorType:
    # ... existing ...
    MYMODEL = "mymodel_projector"  # Add your projector name
```

### Step 2B: Add Model-Specific Metadata Keys

**Location**: Line ~282-318 (Keys.ClipVision class)

```python
class ClipVision:
    # ... existing ...
    MY_CUSTOM_PARAM = "clip.vision.my_custom_param"  # Add custom keys if needed
```

### Step 2C: Add Helper Methods to `gguf-py/gguf/gguf_writer.py`

```python
def add_my_custom_param(self, value: float) -> None:
    self.add_float32(Keys.ClipVision.MY_CUSTOM_PARAM, value)
```

---

## Phase 3: C++ Model Infrastructure

### Step 3A: Add Projector Type Enum to `tools/mtmd/clip-impl.h`

**Location**: Line ~50 (projector_type enum)

```cpp
enum projector_type {
    // ... existing ...
    PROJECTOR_TYPE_MYMODEL,
    PROJECTOR_TYPE_UNKNOWN,
};

static std::map<projector_type, std::string> PROJECTOR_TYPE_NAMES = {
    // ... existing ...
    { PROJECTOR_TYPE_MYMODEL, "mymodel_projector" },
};
```

### Step 3B: Define Tensor Name Constants

**Location**: Same file, after projector types

```cpp
#define TN_MY_CUSTOM_TENSOR  "v.my_tensor.weight"
```

### Step 3C: Create Graph Builder Class in `tools/mtmd/models/mymodel.cpp` (NEW FILE)

```cpp
#include "models.h"

struct clip_graph_mymodel : clip_graph {
    clip_graph_mymodel(clip_ctx * ctx, const clip_image_f32 & img)
        : clip_graph(ctx, img) {}

    ggml_cgraph * build() override;
};

ggml_cgraph * clip_graph_mymodel::build() {
    // 1. Setup
    const int n_pos = /* calculate num patches */;

    // 2. Build input (patch embedding)
    ggml_tensor * inp = build_inp();  // Uses model.patch_embeddings

    // 3. Add position encoding
    // Option A: Learned position embeddings
    inp = ggml_add(ctx0, inp, model.position_embeddings);

    // Option B: RoPE (for DINOv3)
    // auto add_pos = [&](ggml_tensor * cur, const clip_layer &) {
    //     return build_rope_2d(ctx0, cur, pos_h, pos_w, 100.0, false);
    // };

    // 4. Build transformer layers
    ggml_tensor * cur = build_vit(
        inp,                    // input tensor
        n_pos,                  // number of positions
        norm_type,              // NORM_TYPE_NORMAL or NORM_TYPE_RMS
        hparams.ffn_op,         // FFN_GELU or FFN_SILU
        model.position_embeddings,  // or nullptr if using RoPE
        nullptr                 // or add_pos lambda for RoPE
    );

    // 5. Post-processing (if needed)

    // 6. Build graph
    ggml_build_forward_expand(gf, cur);
    return gf;
}
```

**Key Helper Methods**:
- `build_inp()`: Creates patch embedding (Conv2D)
- `build_vit()`: Builds ViT transformer layers
- `build_norm()`: Layer normalization
- `build_ffn()`: Feed-forward network
- `build_attn()`: Attention mechanism
- `build_rope_2d()`: 2D rotary position encoding

### Step 3D: Register Graph Builder in `tools/mtmd/models/models.h`

**Location**: After other graph builder declarations

```cpp
struct clip_graph_mymodel : clip_graph {
    clip_graph_mymodel(clip_ctx * ctx, const clip_image_f32 & img) : clip_graph(ctx, img) {}
    ggml_cgraph * build() override;
};
```

---

## Phase 4: Model Loading in `tools/mtmd/clip.cpp`

### Step 4A: Add Graph Builder Instantiation

**Location**: In `clip_graph_builder_factory()` function

```cpp
case PROJECTOR_TYPE_MYMODEL:
    {
        builder = std::make_unique<clip_graph_mymodel>(ctx, img);
    } break;
```

### Step 4B: Add Hyperparameter Setup in `clip_model_load()`

**Location**: In the projector type switch statement (~line 1100)

```cpp
case PROJECTOR_TYPE_MYMODEL:
    {
        // Set model-specific hyperparameters
        hparams.image_size = 224;  // or load from metadata
        hparams.patch_size = 16;
        hparams.rope_theta = 100.0f;  // if using RoPE

        // Set FFN operation type
        if (hparams.n_embd <= 1024) {
            hparams.ffn_op = FFN_GELU;
        } else {
            hparams.ffn_op = FFN_SILU;
        }
    } break;
```

### Step 4C: Load Model Tensors

**Location**: In `load_tensors()` function (~line 1280+)

```cpp
// Load patch embeddings
model.patch_embeddings = get_tensor(TN_PATCH_EMBD, false);

// Load position embeddings (if not using RoPE)
model.position_embeddings = get_tensor(TN_POS_EMBD, false);

// Load CLS token (if applicable)
model.class_embedding = get_tensor(TN_CLASS_EMBD, false);

// Load custom tensors (e.g., storage tokens for DINOv3)
model.storage_tokens = get_tensor(TN_STORAGE_TOKENS, false);

// Load layer tensors in loop
for (int il = 0; il < n_layer; il++) {
    auto & layer = model.layers[il];

    // Attention tensors
    layer.qkv_w = get_tensor(format(TN_ATTN_QKV, prefix, il, "weight"));
    layer.qkv_b = get_tensor(format(TN_ATTN_QKV, prefix, il, "bias"));
    layer.o_w = get_tensor(format(TN_ATTN_O, prefix, il, "weight"));
    layer.o_b = get_tensor(format(TN_ATTN_O, prefix, il, "bias"));

    // Normalization tensors
    layer.ln_1_w = get_tensor(format(TN_LN_1, prefix, il, "weight"));
    layer.ln_1_b = get_tensor(format(TN_LN_1, prefix, il, "bias"));
    layer.ln_2_w = get_tensor(format(TN_LN_2, prefix, il, "weight"));
    layer.ln_2_b = get_tensor(format(TN_LN_2, prefix, il, "bias"));

    // FFN tensors
    layer.ff_up_w = get_tensor(format(TN_FFN_UP, prefix, il, "weight"));
    layer.ff_up_b = get_tensor(format(TN_FFN_UP, prefix, il, "bias"));
    layer.ff_down_w = get_tensor(format(TN_FFN_DOWN, prefix, il, "weight"));
    layer.ff_down_b = get_tensor(format(TN_FFN_DOWN, prefix, il, "bias"));

    // LayerScale tensors (for DINOv3)
    layer.ls_1_w = get_tensor(format(TN_LS_1, prefix, il, "weight"), false);
    layer.ls_2_w = get_tensor(format(TN_LS_2, prefix, il, "weight"), false);
}
```

### Step 4D: Update n_pos Calculation

**Location**: In token counting logic (~line 3053)

```cpp
const int n_storage = model.storage_tokens ? 4 : 0;  // DINOv3 storage tokens
const int n_pos = num_patches + (model.class_embedding ? 1 : 0) + n_storage;
```

---

## Phase 5: Build System Integration

### Step 5: Update CMakeLists.txt

**Location**: tools/mtmd/CMakeLists.txt or main CMakeLists.txt

```cmake
set(MTMD_SOURCES
    # ... existing sources ...
    models/mymodel.cpp  # Add your new file
)
```

---

## Complete Workflow Diagram

```
HuggingFace Checkpoint
    ↓
[Python] convert_hf_to_gguf.py
    ├─ MyVisionModel.__init__()          # Extract config
    ├─ MyVisionModel.set_gguf_parameters()  # Write metadata
    └─ MyVisionModel.modify_tensors()    # Transform tensors
    ↓
GGUF File (my_model.gguf)
    ├─ Metadata (projector type, hyperparameters)
    └─ Tensors (weights and biases)
    ↓
[C++] clip_model_load() in clip.cpp
    ├─ Read metadata
    ├─ Set hyperparameters (projector switch case)
    └─ Load tensors into clip_model struct
    ↓
clip_ctx (model context)
    ↓
[Runtime] clip_encode_internal()
    ├─ Preprocess image
    ├─ Create clip_graph_mymodel builder
    ├─ Call build() to create computation graph
    └─ Execute graph with ggml_backend_graph_compute()
    ↓
Output Embeddings
```

---

## Key Patterns from Qwen3VL

### 1. Dual Conv2D for Conv3D
```cpp
// Split Conv3D along temporal dimension
ggml_tensor * inp_0 = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, ...);
ggml_tensor * inp_1 = ggml_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, ...);
ggml_tensor * inp = ggml_add(ctx0, inp_0, inp_1);
```

### 2. Dynamic Position Embeddings
```cpp
ggml_tensor * resize_position_embeddings() {
    // Bilinear interpolation for arbitrary image sizes
    const int target_h = n_patches_y;
    const int target_w = n_patches_x;
    const int orig_h = /* from metadata */;
    const int orig_w = /* from metadata */;

    return ggml_scale_2d(ctx0, model.position_embeddings,
                        target_h / orig_h, target_w / orig_w);
}
```

### 3. M-RoPE Position Calculation
```cpp
// Create 4D position indices (h, w, h, w) for each patch
std::vector<int> positions(n_pos * 4);
for (int y = 0; y < ph; y++) {
    for (int x = 0; x < pw; x++) {
        positions[0 * n_pos + idx] = y;
        positions[1 * n_pos + idx] = x;
        positions[2 * n_pos + idx] = y;
        positions[3 * n_pos + idx] = x;
        idx++;
    }
}
```

### 4. Deepstack Feature Extraction
```cpp
// Extract features from specific layers
for (int il = 0; il < n_layer; il++) {
    // ... standard transformer processing ...

    if (layer.has_deepstack()) {
        ggml_tensor * feat = process_deepstack(cur);
        deepstack_features = ggml_concat(ctx0, deepstack_features, feat, 0);
    }
}
```

---

## Testing Checklist

After implementing each phase:

1. **Python Conversion**:
   - [ ] HF checkpoint loads without errors
   - [ ] Tensor names match expected GGUF format
   - [ ] Tensor shapes are correct
   - [ ] Metadata is written correctly

2. **C++ Loading**:
   - [ ] GGUF file loads without errors
   - [ ] All tensors found and loaded
   - [ ] Hyperparameters set correctly
   - [ ] Memory allocation successful

3. **Graph Building**:
   - [ ] Graph builds without errors
   - [ ] No memory leaks
   - [ ] Computation completes
   - [ ] Output shape is correct

4. **Numerical Validation**:
   - [ ] CLS token matches HuggingFace (cosine sim > 0.9999)
   - [ ] Patch tokens match HuggingFace
   - [ ] Quantized models maintain accuracy

---

## Common Pitfalls

1. **Tensor Name Mismatches**: Ensure HF→GGUF name mapping is exact
2. **Shape Transformations**: Watch for transpose, reshape, permute operations
3. **Position Encoding**: Verify coordinate scaling and order
4. **Normalization**: Check LayerNorm vs RMSNorm, eps values
5. **Bias Terms**: Some models don't have biases, check with `false` parameter
6. **Token Order**: CLS token position (start vs end), storage tokens placement

---

This guide provides the exact pattern followed by llama.cpp for vision encoder integration. Follow these steps systematically for DINOv3 implementation.
