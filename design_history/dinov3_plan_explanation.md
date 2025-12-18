# DINOv3 Implementation Plan - Step-by-Step Explanation with Qwen3VL Examples

## Related Documents

- [Test-Driven Development Plan](dinov3_tdd_test_plan.md) - High-level TDD approach with 6 phases
- [Test Specification Document](dinov3_test_specification.md) - Complete specifications for all 36 tests
- [Qwen3VL Implementation Study](qwen3vl_implementation_study.md) - Generic workflow guide for vision encoders
- [Design History README](README.md) - Quick start guide and document overview

## Why Each Step is Needed (with Concrete Qwen3VL Examples)

This document explains the rationale behind each step in the DINOv3 implementation plan, with side-by-side examples from the Qwen3VL implementation in llama.cpp.

---

## Overview: Why This Architecture?

**Question**: Why implement vision encoders in `tools/mtmd/` instead of `src/models/`?

**Answer**: llama.cpp maintains a clear separation:
- `src/models/` → Language models (LLaMA, GPT, etc.) that use the main inference engine
- `tools/mtmd/` → Vision encoders (CLIP, SigLIP, Qwen3VL) that are modular components

This separation allows:
1. **Independent compilation**: Vision models can be built separately
2. **Modularity**: Vision encoders can be mixed with any language model
3. **Cleaner abstractions**: Different computation graphs for vision vs language
4. **Future flexibility**: Easy to add new vision encoders without touching core LLM code

---

## Phase 1: C++ Vision Encoder Implementation

### Step 1A: Create `tools/mtmd/models/dinov3.cpp` (~200 lines)

**What**: Graph builder class implementing DINOv3's forward pass

**Why Needed**:
- **Computation graph**: GGML requires explicitly building the computation graph (not automatic like PyTorch)
- **DINOv3-specific operations**: Unique to DINOv3:
  - Storage token concatenation (4 tokens)
  - 2D RoPE position encoding (not learned embeddings)
  - LayerScale application (per-layer scaling)
  - Dynamic image size handling

**Why Separate File**:
- Follows llama.cpp pattern (one file per vision model: qwen3vl.cpp, internvl.cpp, etc.)
- Keeps code modular and maintainable
- Makes it easy to add/remove vision encoders

#### Qwen3VL Example:

**File**: `tools/mtmd/models/qwen3vl.cpp` (192 lines total)

```cpp
// Qwen3VL graph builder structure
ggml_cgraph * clip_graph_qwen3vl::build() {
    // 1. Assertions and setup
    GGML_ASSERT(model.patch_bias != nullptr);
    GGML_ASSERT(model.position_embeddings != nullptr);
    GGML_ASSERT(model.class_embedding == nullptr);  // Qwen3VL doesn't use CLS token

    const int n_pos = n_patches;
    const int num_position_ids = n_pos * 4;  // M-RoPE requires 4 dims per position

    // 2. Build patch embedding (Conv3D → dual Conv2D)
    ggml_tensor * inp_raw = build_inp_raw();
    ggml_tensor * inp = ggml_conv_2d(ctx0, model.patch_embeddings_0, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    auto inp_1 = ggml_conv_2d(ctx0, model.patch_embeddings_1, inp_raw, patch_size, patch_size, 0, 0, 1, 1);
    inp = ggml_add(ctx0, inp, inp_1);  // Sum the two temporal slices

    // 3. Reshape from 4D to 3D (spatial merging)
    inp = ggml_permute(ctx0, inp, 1, 2, 0, 3);  // [w, h, c, b] -> [c, w, h, b]
    // ... complex reshaping for 2x2 spatial merge ...

    // 4. Add patch bias
    if (model.patch_bias != nullptr) {
        inp = ggml_add(ctx0, inp, model.patch_bias);
    }

    // 5. Add dynamic position embeddings (bilinear interpolation)
    ggml_tensor * learned_pos_embd = resize_position_embeddings();
    inp = ggml_add(ctx0, inp, learned_pos_embd);

    // 6. Create position tensor for M-RoPE (4D positions)
    ggml_tensor * positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, num_position_ids);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // 7. Build transformer layers
    ggml_tensor * inpL = inp;
    for (int il = 0; il < n_layer; il++) {
        auto & layer = model.layers[il];

        // Attention with M-RoPE
        cur = build_norm(cur, layer.ln_1_w, layer.ln_1_b, norm_t, eps, il);
        cur = ggml_mul_mat(ctx0, layer.qkv_w, cur);  // QKV is fused
        cur = ggml_add(ctx0, cur, layer.qkv_b);

        // View QKV tensors (fused → separate)
        ggml_tensor * Qcur = ggml_view_3d(ctx0, cur, d_head, n_head, n_pos, ...);
        ggml_tensor * Kcur = ggml_view_3d(ctx0, cur, d_head, n_head, n_pos, ...);
        ggml_tensor * Vcur = ggml_view_3d(ctx0, cur, d_head, n_head, n_pos, ...);

        // Apply M-RoPE (multi-dimensional RoPE)
        Qcur = ggml_rope_multi(ctx0, Qcur, positions, nullptr, d_head/2, mrope_sections, ...);
        Kcur = ggml_rope_multi(ctx0, Kcur, positions, nullptr, d_head/2, mrope_sections, ...);

        // Attention
        cur = build_attn(layer.o_w, layer.o_b, Qcur, Kcur, Vcur, nullptr, kq_scale, il);
        cur = ggml_add(ctx0, cur, inpL);  // Residual

        // FFN
        cur = build_norm(cur, layer.ln_2_w, layer.ln_2_b, norm_t, eps, il);
        cur = build_ffn(cur, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b, ...);
        cur = ggml_add(ctx0, inpL, cur);  // Residual

        // Deepstack feature extraction (optional, layer-specific)
        if (layer.has_deepstack()) {
            ggml_tensor * feat = ggml_reshape_3d(ctx0, cur, ...);
            feat = build_norm(feat, layer.deepstack_norm_w, ...);
            feat = build_ffn(feat, layer.deepstack_fc1_w, ...);
            deepstack_features = ggml_concat(ctx0, deepstack_features, feat, 0);
        }

        inpL = cur;
    }

    // 8. Multimodal projection
    embeddings = ggml_reshape_3d(ctx0, inpL, n_embd * 4, n_pos / 4, batch_size);
    embeddings = build_ffn(embeddings, model.mm_0_w, model.mm_0_b, nullptr, nullptr, model.mm_1_w, model.mm_1_b, ...);
    embeddings = ggml_concat(ctx0, embeddings, deepstack_features, 0);

    // 9. Build graph
    ggml_build_forward_expand(gf, embeddings);
    return gf;
}
```

**Key Differences for DINOv3**:

| Aspect | Qwen3VL | DINOv3 |
|--------|---------|--------|
| **Patch embedding** | Dual Conv2D (Conv3D split) | Single Conv2D |
| **Position encoding** | Learned + M-RoPE (4D) | 2D RoPE only |
| **Token structure** | Patches only (no CLS/storage) | storage(4) + cls(1) + patches |
| **RoPE type** | M-RoPE (multi-dimensional, 4D) | Axial RoPE (2D, simpler) |
| **LayerScale** | Not used | Used (per-layer scaling) |
| **FFN** | SwiGLU (gated) | GELU or SwiGLU (variant-specific) |
| **Projector** | Built-in (mm_0, mm_1) | None (standalone vision encoder) |

#### DINOv3 Implementation Pattern:

```cpp
// DINOv3 graph builder (to be implemented)
ggml_cgraph * clip_graph_dinov3::build() {
    // 1. Setup
    const int n_storage = model.storage_tokens ? 4 : 0;
    const int n_cls = model.class_embedding ? 1 : 0;
    const int n_pos = num_patches + n_cls + n_storage;

    // 2. Build patch embedding (single Conv2D, simpler than Qwen3VL)
    ggml_tensor * inp = build_inp();  // Uses model.patch_embeddings

    // 3. Concatenate tokens: storage + cls + patches
    // (Qwen3VL doesn't have this step)
    ggml_tensor * storage = model.storage_tokens;  // [n_embd, 4]
    ggml_tensor * cls = model.class_embedding;     // [n_embd, 1]
    // Concat: [storage(4) | cls(1) | patches(H*W)]

    // 4. Create 2D RoPE positions (simpler than Qwen3VL's 4D M-RoPE)
    // For image size 256x256:
    // - H = W = 256/16 = 16
    // - pos_h: [0,0,...,1,1,...,15,15,...]
    // - pos_w: [0,1,...,15,0,1,...,15,...]
    // - Apply rescale: pos * 2.0

    // 5. Build ViT layers with RoPE callback
    auto add_pos = [&](ggml_tensor * cur, const clip_layer &) {
        return build_rope_2d(ctx0, cur, pos_h, pos_w, 100.0, false);
    };

    ggml_tensor * cur = build_vit(
        inp,                           // input tensor
        n_pos,                         // total tokens (storage + cls + patches)
        NORM_TYPE_NORMAL,              // LayerNorm (not RMSNorm)
        hparams.ffn_op,                // FFN_GELU or FFN_SILU
        nullptr,                       // no learned position embeddings
        add_pos                        // RoPE callback
    );

    // 6. No projector (unlike Qwen3VL which has mm_0, mm_1)
    // Output is raw vision embeddings

    // 7. Build graph
    ggml_build_forward_expand(gf, cur);
    return gf;
}
```

**Why DINOv3 is Simpler**:
1. **Single Conv2D**: No Conv3D splitting (Qwen3VL has dual Conv2D)
2. **2D RoPE**: Simpler than M-RoPE (2 dims vs 4 dims)
3. **No projector**: Qwen3VL has built-in projection, DINOv3 is standalone
4. **Standard ViT**: Can use existing `build_vit()` helper (Qwen3VL needs custom loop for deepstack)

---

### Step 1B: Update `tools/mtmd/models/models.h` (4 lines)

**What**: Register the graph builder class in the header

**Why Needed**:
- C++ requires forward declarations for classes used in other files
- The factory pattern in `clip.cpp` needs to know about `clip_graph_dinov3`

#### Qwen3VL Example:

**File**: `tools/mtmd/models/models.h`

```cpp
// Qwen3VL graph builder declaration
struct clip_graph_qwen3vl : clip_graph {
    clip_graph_qwen3vl(clip_ctx * ctx, const clip_image_f32 & img) : clip_graph(ctx, img) {}
    ggml_cgraph * build() override;
};
```

#### DINOv3 Implementation:

```cpp
// DINOv3 graph builder declaration (add after Qwen3VL)
struct clip_graph_dinov3 : clip_graph {
    clip_graph_dinov3(clip_ctx * ctx, const clip_image_f32 & img) : clip_graph(ctx, img) {}
    ggml_cgraph * build() override;
};
```

**Why Override `build()`**:
- Base class `clip_graph` has pure virtual `build()` method
- Each vision model implements its own forward pass
- Polymorphism allows factory pattern: `clip_graph_builder_factory()` can instantiate any vision model

---

### Step 1C: Update `tools/mtmd/clip-impl.h` (5 lines)

**What**: Add DINOv3 projector type enum and tensor name constant

**Why Add Projector Type**:
- **Runtime dispatch**: Code needs to know which graph builder to instantiate
- **Metadata key**: GGUF file stores projector type ("dinov3") to identify the model architecture
- **Future-proofing**: When adding multimodal support, projector type tells the system how to connect vision encoder to LLM

#### Qwen3VL Example:

**File**: `tools/mtmd/clip-impl.h`

```cpp
// Projector type enum
enum projector_type {
    PROJECTOR_TYPE_MLP,
    PROJECTOR_TYPE_CLIP,
    PROJECTOR_TYPE_QWEN2VL,
    PROJECTOR_TYPE_QWEN25VL,
    PROJECTOR_TYPE_QWEN3VL,      // Added for Qwen3VL
    PROJECTOR_TYPE_INTERNVL,
    // ... other types ...
    PROJECTOR_TYPE_UNKNOWN,
};

// String mapping (for GGUF metadata)
static std::map<projector_type, std::string> PROJECTOR_TYPE_NAMES = {
    { PROJECTOR_TYPE_CLIP, "clip" },
    { PROJECTOR_TYPE_QWEN3VL, "qwen3vl" },  // Matches Python converter
    // ... other mappings ...
};
```

**Qwen3VL Tensor Names**:

Qwen3VL reuses existing tensor names:
- `TN_PATCH_EMBD` for patch_embeddings
- `TN_POS_EMBD` for position_embeddings
- `TN_ATTN_QKV` for fused QKV weights

**Qwen3VL-specific**:
```cpp
#define TN_V_ENC_EMBD_PATCH_BIAS  "v.patch_embd.bias"  // Patch bias (unique to Qwen3VL)
```

#### DINOv3 Implementation:

```cpp
enum projector_type {
    // ... existing ...
    PROJECTOR_TYPE_QWEN3VL,
    PROJECTOR_TYPE_DINOV3,       // NEW: Add DINOv3
    PROJECTOR_TYPE_UNKNOWN,
};

static std::map<projector_type, std::string> PROJECTOR_TYPE_NAMES = {
    // ... existing ...
    { PROJECTOR_TYPE_QWEN3VL, "qwen3vl" },
    { PROJECTOR_TYPE_DINOV3, "dinov3" },    // NEW: Must match Python converter
};

// NEW: DINOv3-specific tensor name
#define TN_STORAGE_TOKENS  "v.storage_tokens"  // 4 register tokens
```

**Why `TN_STORAGE_TOKENS` is Needed**:
- DINOv3 has unique storage tokens (not in other models)
- Prevents hardcoding string "v.storage_tokens" throughout the code
- Easy to search for all uses with grep

---

### Step 1D: Update `tools/mtmd/clip-model.h` (1 line)

**What**: Add `storage_tokens` field to `clip_model` struct

**Why Needed**:
- **Storage location**: Need to store the 4 storage token embeddings after loading from GGUF
- **Graph building**: `dinov3.cpp` will access `model.storage_tokens` to concatenate with patches
- **Memory management**: GGML tensors must be part of the model struct to stay alive

#### Qwen3VL Example:

**File**: `tools/mtmd/clip-model.h`

Qwen3VL added several model-specific fields:

```cpp
struct clip_model {
    // Standard vision model fields
    ggml_tensor * class_embedding = nullptr;      // CLS token (not used by Qwen3VL)
    ggml_tensor * patch_embeddings = nullptr;     // Conv2D weights (standard)
    ggml_tensor * position_embeddings = nullptr;  // Learned positions

    // Qwen3VL-specific fields
    ggml_tensor * patch_embeddings_0 = nullptr;   // Conv3D temporal slice 0
    ggml_tensor * patch_embeddings_1 = nullptr;   // Conv3D temporal slice 1
    ggml_tensor * patch_bias = nullptr;           // Patch bias (after conv)

    // Multimodal projector weights (Qwen3VL has built-in projector)
    ggml_tensor * mm_0_w = nullptr;
    ggml_tensor * mm_0_b = nullptr;
    ggml_tensor * mm_1_w = nullptr;
    ggml_tensor * mm_1_b = nullptr;

    // Deepstack feature extraction (per-layer)
    int n_deepstack_layers = 0;
    // ... layer-specific deepstack tensors in clip_layer ...
};
```

#### DINOv3 Implementation:

```cpp
struct clip_model {
    // ... existing fields ...

    // Standard vision tokens
    ggml_tensor * class_embedding = nullptr;      // CLS token (1 token)
    ggml_tensor * storage_tokens = nullptr;       // NEW: 4 register tokens

    // Patch embedding (standard Conv2D)
    ggml_tensor * patch_embeddings = nullptr;

    // DINOv3 doesn't use learned position embeddings (uses RoPE instead)
    // So position_embeddings field stays nullptr

    // No projector weights (standalone vision encoder)
    // ...
};
```

**Why `= nullptr`**:
- Optional field (not all vision models have storage tokens)
- Will be populated during model loading if tensor exists in GGUF file
- Can be checked with `if (model.storage_tokens)` in graph builder

**Comparison**:

| Field | Qwen3VL | DINOv3 | Reason |
|-------|---------|--------|--------|
| `class_embedding` | Not used (nullptr) | Used (CLS token) | Different architectures |
| `storage_tokens` | Not used | **NEW** (4 tokens) | DINOv3-specific |
| `patch_embeddings_0/1` | Used (dual Conv2D) | Not used | Qwen3VL uses Conv3D split |
| `patch_bias` | Used | Not used | Qwen3VL-specific |
| `position_embeddings` | Used (learned) | Not used | DINOv3 uses RoPE |
| `mm_0_w, mm_1_w` | Used (projector) | Not used | DINOv3 is standalone |

---

### Step 1E: Update `tools/mtmd/clip.cpp` (~50 lines in 3 locations)

**What**: Add model loading logic for DINOv3

**Why Three Separate Changes**:

#### Change 1: Graph Builder Factory (~10 lines, line ~801-804)

**What**: Instantiate `clip_graph_dinov3` when projector type is DINOV3

**Why Needed**:
- Factory pattern: single function creates the correct graph builder based on projector type
- Called during inference: `clip_encode_internal()` → `clip_graph_builder_factory()` → `new clip_graph_dinov3()`

**Qwen3VL Example**:

**File**: `tools/mtmd/clip.cpp` (line 801-804)

```cpp
std::unique_ptr<clip_graph> clip_graph_builder_factory(clip_ctx * ctx, const clip_image_f32 & img) {
    // ... other cases ...

    case PROJECTOR_TYPE_QWEN3VL:
        {
            builder = std::make_unique<clip_graph_qwen3vl>(ctx, img);
        } break;

    // ... other cases ...
}
```

**DINOv3 Implementation**:

```cpp
std::unique_ptr<clip_graph> clip_graph_builder_factory(clip_ctx * ctx, const clip_image_f32 & img) {
    // ... other cases ...

    case PROJECTOR_TYPE_QWEN3VL:
        {
            builder = std::make_unique<clip_graph_qwen3vl>(ctx, img);
        } break;

    case PROJECTOR_TYPE_DINOV3:  // NEW
        {
            builder = std::make_unique<clip_graph_dinov3>(ctx, img);
        } break;

    // ... other cases ...
}
```

---

#### Change 2: Hyperparameter Setup (~30 lines, line 1142-1156)

**What**: Set model-specific hyperparameters (image_size, patch_size, rope_theta, n_merge, etc.)

**Why Needed**:
- **Image size defaults**: Different models use different image sizes
- **RoPE configuration**: theta values differ between models
- **Merge patterns**: Qwen3VL uses spatial merging, DINOv3 doesn't
- **Token limits**: Prevent OOM on large images

**Qwen3VL Example**:

**File**: `tools/mtmd/clip.cpp` (line 1142-1156)

```cpp
case PROJECTOR_TYPE_QWEN2VL:
case PROJECTOR_TYPE_QWEN25VL:
case PROJECTOR_TYPE_QWEN3VL:
    {
        // Spatial merge (2x2 patches merged into 1 token)
        hparams.n_merge = 2;  // Default value for Qwen 2/2.5/3
        get_u32(KEY_SPATIAL_MERGE_SIZE, hparams.n_merge, false);  // Override from metadata

        // Window attention pattern (Qwen2.5VL only)
        get_u32(KEY_WIN_ATTN_PATTERN, hparams.n_wa_pattern, model.proj_type == PROJECTOR_TYPE_QWEN25VL);

        // Set token limits (prevent OOM)
        // ref: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/main/preprocessor_config.json
        hparams.set_limit_image_tokens(8, 4096);  // Min 8 tokens, max 4096 tokens

        // Warmup to avoid OOM on first inference
        hparams.set_warmup_n_tokens(46*46);  // ~2K tokens

        // Warning if image_min_pixels is too low
        const int warn_min_pixels = 1024 * hparams.n_merge * hparams.n_merge * hparams.patch_size * hparams.patch_size;
        if (hparams.image_min_pixels < warn_min_pixels) {
            LOG_WRN("%s: Qwen-VL models require at minimum 1024 image tokens to function correctly on grounding tasks\n", __func__);
            LOG_WRN("%s: if you encounter problems with accuracy, try adding --image-min-tokens 1024\n", __func__);
        }
    } break;
```

**Why These Settings**:
- `n_merge = 2`: Qwen3VL merges 2x2 patches spatially → reduces tokens by 4x
- `set_limit_image_tokens(8, 4096)`: Prevents using too few or too many tokens
- `set_warmup_n_tokens(46*46)`: Allocates memory upfront to avoid reallocation
- Warnings: Help users debug accuracy issues

**DINOv3 Implementation**:

```cpp
case PROJECTOR_TYPE_DINOV3:  // NEW
    {
        // RoPE configuration (DINOv3-specific)
        hparams.rope_theta = 100.0f;        // DINOv3 uses theta=100 (vs Qwen3VL's default)

        // Image size (flexible, but need a default)
        hparams.image_size = 256;           // Default: 256x256
        hparams.patch_size = 16;            // Fixed for all DINOv3 variants

        // No spatial merging (unlike Qwen3VL)
        hparams.n_merge = 0;

        // Auto-detect FFN type based on model size
        if (hparams.n_embd <= 1024) {
            hparams.ffn_op = FFN_GELU;      // ViT-S/B/L use GELU
        } else {
            hparams.ffn_op = FFN_SILU;      // ViT-H+/7B use SwiGLU
        }

        // No token limits (DINOv3 is flexible on image size)
        // Users can use 224, 256, 384, 512, etc.
    } break;
```

**Key Differences**:

| Hyperparameter | Qwen3VL | DINOv3 | Why Different |
|----------------|---------|--------|---------------|
| `rope_theta` | Default (10000?) | 100.0 | Different RoPE scaling |
| `image_size` | 560 (from metadata) | 256 (default, flexible) | Different preprocessing |
| `n_merge` | 2 (2x2 spatial merge) | 0 (no merging) | Architecture difference |
| `n_wa_pattern` | Required (Qwen2.5VL) | Not used | Window attention specific to Qwen2.5 |
| `ffn_op` | SwiGLU (from metadata) | GELU or SwiGLU (auto-detect) | Variant-specific |
| Token limits | Set (8-4096 tokens) | Not set | Qwen3VL needs limits, DINOv3 is flexible |

---

#### Change 3: Tensor Loading (~20 lines, line 1476-1482 + layer loop)

**What**: Load model-specific tensors from GGUF file

**Why Needed**:
- **Model weights**: Must be loaded into memory before inference
- **Projector**: Qwen3VL has built-in projector, DINOv3 doesn't
- **Special tokens**: Storage tokens, CLS tokens, etc.

**Qwen3VL Example**:

**File**: `tools/mtmd/clip.cpp` (line 1476-1482)

```cpp
// Qwen3VL projector loading
case PROJECTOR_TYPE_QWEN3VL:
    {
        // Load projector weights (fc1 and fc2)
        model.mm_0_w = get_tensor(string_format(TN_LLAVA_PROJ, 0, "weight"));
        model.mm_0_b = get_tensor(string_format(TN_LLAVA_PROJ, 0, "bias"));
        model.mm_1_w = get_tensor(string_format(TN_LLAVA_PROJ, 2, "weight"));
        model.mm_1_b = get_tensor(string_format(TN_LLAVA_PROJ, 2, "bias"));
    } break;
```

**Qwen3VL Layer-Specific Loading** (in layer loop):

```cpp
// Load layer tensors
for (int il = 0; il < n_layer; il++) {
    auto & layer = model.layers[il];

    // Standard attention tensors
    layer.qkv_w = get_tensor(format(TN_ATTN_QKV, prefix, il, "weight"));  // Fused QKV
    layer.qkv_b = get_tensor(format(TN_ATTN_QKV, prefix, il, "bias"));
    layer.o_w = get_tensor(format(TN_ATTN_O, prefix, il, "weight"));
    layer.o_b = get_tensor(format(TN_ATTN_O, prefix, il, "bias"));

    // Normalization
    layer.ln_1_w = get_tensor(format(TN_LN_1, prefix, il, "weight"));
    layer.ln_1_b = get_tensor(format(TN_LN_1, prefix, il, "bias"));
    layer.ln_2_w = get_tensor(format(TN_LN_2, prefix, il, "weight"));
    layer.ln_2_b = get_tensor(format(TN_LN_2, prefix, il, "bias"));

    // FFN (SwiGLU, so has gate)
    layer.ff_up_w = get_tensor(format(TN_FFN_UP, prefix, il, "weight"));
    layer.ff_up_b = get_tensor(format(TN_FFN_UP, prefix, il, "bias"));
    layer.ff_gate_w = get_tensor(format(TN_FFN_GATE, prefix, il, "weight"));
    layer.ff_gate_b = get_tensor(format(TN_FFN_GATE, prefix, il, "bias"));
    layer.ff_down_w = get_tensor(format(TN_FFN_DOWN, prefix, il, "weight"));
    layer.ff_down_b = get_tensor(format(TN_FFN_DOWN, prefix, il, "bias"));

    // Deepstack (optional, layer-specific)
    if (layer.has_deepstack()) {
        layer.deepstack_norm_w = get_tensor(format(TN_V_DS_NORM, prefix, il, "weight"));
        layer.deepstack_norm_b = get_tensor(format(TN_V_DS_NORM, prefix, il, "bias"));
        layer.deepstack_fc1_w = get_tensor(format(TN_V_DS_FC1, prefix, il, "weight"));
        layer.deepstack_fc1_b = get_tensor(format(TN_V_DS_FC1, prefix, il, "bias"));
        layer.deepstack_fc2_w = get_tensor(format(TN_V_DS_FC2, prefix, il, "weight"));
        layer.deepstack_fc2_b = get_tensor(format(TN_V_DS_FC2, prefix, il, "bias"));
    }
}
```

**Qwen3VL Global Tensors** (before layer loop):

```cpp
// Patch embeddings (dual Conv2D for Conv3D)
model.patch_embeddings_0 = get_tensor(TN_PATCH_EMBD ".weight");
model.patch_embeddings_1 = get_tensor(TN_PATCH_EMBD ".weight.1");
model.patch_bias = get_tensor(TN_PATCH_EMBD ".bias");

// Position embeddings (learned)
model.position_embeddings = get_tensor(TN_POS_EMBD);

// Pre/post layer norms
model.pre_ln_w = get_tensor(TN_LN_PRE "weight", false);  // Optional
model.pre_ln_b = get_tensor(TN_LN_PRE "bias", false);
model.post_ln_w = get_tensor(TN_LN_POST "weight", false);
model.post_ln_b = get_tensor(TN_LN_POST "bias", false);
```

**DINOv3 Implementation**:

```cpp
// DINOv3: No projector (standalone vision encoder)
case PROJECTOR_TYPE_DINOV3:
    {
        // DINOv3 doesn't have built-in projector
        // No mm_0_w, mm_1_w to load
    } break;
```

**DINOv3 Global Tensors**:

```cpp
// Patch embeddings (single Conv2D)
model.patch_embeddings = get_tensor(TN_PATCH_EMBD ".weight");
// No patch_bias for DINOv3

// Token embeddings
model.class_embedding = get_tensor(TN_CLASS_EMBD, false);      // CLS token [n_embd, 1]
model.storage_tokens = get_tensor(TN_STORAGE_TOKENS, false);   // NEW: 4 storage tokens [n_embd, 4]

// No position embeddings (DINOv3 uses RoPE instead)
// model.position_embeddings stays nullptr
```

**DINOv3 Layer Tensors**:

```cpp
for (int il = 0; il < n_layer; il++) {
    auto & layer = model.layers[il];

    // Attention (Q, K, V separate, not fused like Qwen3VL)
    layer.q_w = get_tensor(format(TN_ATTN_Q, prefix, il, "weight"));
    layer.q_b = get_tensor(format(TN_ATTN_Q, prefix, il, "bias"));
    layer.k_w = get_tensor(format(TN_ATTN_K, prefix, il, "weight"));
    layer.k_b = get_tensor(format(TN_ATTN_K, prefix, il, "bias"));
    layer.v_w = get_tensor(format(TN_ATTN_V, prefix, il, "weight"));
    layer.v_b = get_tensor(format(TN_ATTN_V, prefix, il, "bias"));
    layer.o_w = get_tensor(format(TN_ATTN_O, prefix, il, "weight"));
    layer.o_b = get_tensor(format(TN_ATTN_O, prefix, il, "bias"));

    // Normalization
    layer.ln_1_w = get_tensor(format(TN_LN_1, prefix, il, "weight"));
    layer.ln_1_b = get_tensor(format(TN_LN_1, prefix, il, "bias"));
    layer.ln_2_w = get_tensor(format(TN_LN_2, prefix, il, "weight"));
    layer.ln_2_b = get_tensor(format(TN_LN_2, prefix, il, "bias"));

    // FFN (GELU: no gate; SwiGLU: has gate)
    layer.ff_up_w = get_tensor(format(TN_FFN_UP, prefix, il, "weight"));
    layer.ff_up_b = get_tensor(format(TN_FFN_UP, prefix, il, "bias"));
    if (hparams.ffn_op == FFN_SILU) {  // SwiGLU variants (H+, 7B)
        layer.ff_gate_w = get_tensor(format(TN_FFN_GATE, prefix, il, "weight"));
        layer.ff_gate_b = get_tensor(format(TN_FFN_GATE, prefix, il, "bias"));
    }
    layer.ff_down_w = get_tensor(format(TN_FFN_DOWN, prefix, il, "weight"));
    layer.ff_down_b = get_tensor(format(TN_FFN_DOWN, prefix, il, "bias"));

    // LayerScale (DINOv3-specific, optional)
    layer.ls_1_w = get_tensor(format(TN_LS_1, prefix, il, "weight"), false);
    layer.ls_2_w = get_tensor(format(TN_LS_2, prefix, il, "weight"), false);
}
```

**Why `false` Parameter**:
- Second parameter to `get_tensor()` means "optional"
- If tensor doesn't exist in GGUF, returns `nullptr` instead of erroring
- Allows backward compatibility (models without LayerScale still work)

**Comparison**:

| Tensor | Qwen3VL | DINOv3 | Loading |
|--------|---------|--------|---------|
| **Patch embedding** | Dual (0, 1) | Single | `get_tensor(TN_PATCH_EMBD ".weight")` |
| **Patch bias** | Yes | No | `get_tensor(..., false)` |
| **CLS token** | No | Yes | `get_tensor(TN_CLASS_EMBD, false)` |
| **Storage tokens** | No | **Yes** | `get_tensor(TN_STORAGE_TOKENS, false)` |
| **Position embeddings** | Yes (learned) | No (uses RoPE) | `get_tensor(TN_POS_EMBD)` |
| **QKV** | Fused (qkv_w) | Separate (q_w, k_w, v_w) | Different tensor names |
| **FFN gate** | Always (SwiGLU) | Conditional (variant-specific) | `if (ffn_op == FFN_SILU)` |
| **LayerScale** | No | Yes | `get_tensor(..., false)` (optional) |
| **Projector** | Yes (mm_0, mm_1) | No | Not loaded for DINOv3 |
| **Deepstack** | Yes (layer-specific) | No | Not loaded for DINOv3 |

---

## Phase 2: Python Conversion Script

### Step 2: Add `Dinov3VisionModel` Class to `convert_hf_to_gguf.py` (~150 lines)

**What**: Converter class that transforms HuggingFace/PyTorch checkpoints to GGUF format

**Why Needed**:
- **Bridge ecosystems**: HuggingFace uses different tensor names/shapes than llama.cpp
- **Extract metadata**: Pull hyperparameters from HF config and write to GGUF
- **Transform tensors**: Reshape, transpose, split, or merge tensors as needed

**Why Inherit from `MmprojModel`**:
- Base class provides common vision model functionality
- Handles tokenizer, vocabulary (if any)
- Provides GGUF writer interface

#### Qwen3VL Example:

**File**: `convert_hf_to_gguf.py` (line 4272-4373)

```python
@ModelBase.register("Qwen3VLForConditionalGeneration", "Qwen3VLMoeForConditionalGeneration")
class Qwen3VLVisionModel(MmprojModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.hparams_vision is not None

        # Compute image_size if not present
        if "image_size" not in self.hparams_vision:
            # For Qwen3VL, compute from num_position_embeddings
            num_pos = self.hparams_vision.get("num_position_embeddings", 2304)
            patch_size = self.hparams_vision.get("patch_size", 16)
            # num_position_embeddings = (image_size / patch_size) ** 2
            image_size = int(num_pos**0.5 * patch_size)
            self.hparams_vision["image_size"] = image_size

        # Rename config values for compatibility
        self.hparams_vision["num_attention_heads"] = self.hparams_vision.get("num_heads")
        self.hparams_vision["num_hidden_layers"] = self.hparams_vision.get("depth")

        # Deepstack layer tracking
        self.is_deepstack_layers = [False] * int(self.hparams_vision["num_hidden_layers"] or 0)
        for idx in self.hparams_vision.get("deepstack_visual_indexes", []):
            self.is_deepstack_layers[idx] = True

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        # Set projector type
        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.QWEN3VL)

        # FFN activation
        self.gguf_writer.add_vision_use_gelu(True)

        # Spatial merge size
        if self.hparams_vision is not None:
            merge_size = self.hparams_vision.get("spatial_merge_size")
            if merge_size is not None:
                self.gguf_writer.add_vision_spatial_merge_size(int(merge_size))

        # Use text config's rms_norm_eps for vision attention layernorm eps
        rms_norm_eps = self.global_config.get("text_config", {}).get("rms_norm_eps", 1e-6)
        self.gguf_writer.add_vision_attention_layernorm_eps(rms_norm_eps)

        # Deepstack layer info
        if self.is_deepstack_layers:
            self.gguf_writer.add_vision_is_deepstack_layers(self.is_deepstack_layers)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # Skip text model tensors
        if name.startswith("model.language_model.") or name.startswith("lm_head."):
            return []

        # Normalize prefix
        if name.startswith("model.visual."):
            name = name.replace("model.visual.", "visual.", 1)

        # Handle deepstack merger tensors (special naming)
        if name.startswith("visual.deepstack_merger_list."):
            prefix, rest = name.split(".", maxsplit=3)[2:]
            idx = self.hparams_vision.get("deepstack_visual_indexes", [])[int(prefix)]
            # ... tensor type mapping ...
            return [(new_name, data_torch)]

        # Handle merger (projector) tensors
        if name.startswith("visual.merger."):
            # Map fc1/fc2 to GGUF indices (0, 2)
            # ...
            return [(new_name, data_torch)]

        # Split Conv3D into dual Conv2D
        if name == "visual.patch_embed.proj.weight":
            c1, c2, kt, _, _ = data_torch.shape
            if kt != 2:
                raise ValueError("Current implementation only supports temporal_patch_size of 2")
            return [
                (gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.V_ENC_EMBD_PATCH] + ".weight", data_torch[:, :, 0, ...]),
                (gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.V_ENC_EMBD_PATCH] + ".weight.1", data_torch[:, :, 1, ...]),
            ]

        # Default: map tensor name
        return [(self.map_tensor_name(name), data_torch)]
```

**Key Qwen3VL Patterns**:
1. **Config normalization**: Rename HF keys to llama.cpp conventions
2. **Computed values**: Calculate `image_size` from `num_position_embeddings`
3. **Deepstack tracking**: Track which layers have deepstack features
4. **Conv3D splitting**: Split temporal dimension into 2 Conv2D slices
5. **Projector mapping**: Map fc1/fc2 to indices 0 and 2

#### DINOv3 Implementation:

```python
@ModelBase.register("Dinov2Model")  # HuggingFace model class name
class Dinov3VisionModel(MmprojModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Extract and normalize vision config
        # DINOv3 HF config uses different key names than llama.cpp
        self.hparams_vision["num_attention_heads"] = self.hparams_vision.get("num_heads")
        self.hparams_vision["num_hidden_layers"] = self.hparams_vision.get("depth")

        # Detect variant based on embed_dim
        embed_dim = self.hparams_vision["hidden_size"]
        variants = {
            384: "small",      # ViT-S/16
            768: "base",       # ViT-B/16
            1024: "large",     # ViT-L/16
            1280: "huge_plus", # ViT-H+/16
            4096: "giant"      # ViT-7B/16
        }
        self.model_variant = variants.get(embed_dim, "unknown")
        logger.info(f"Detected DINOv3 variant: {self.model_variant}")

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        # Set projector type (critical!)
        self.gguf_writer.add_clip_projector_type("dinov3")

        # RoPE configuration
        self.gguf_writer.add_vision_rope_theta(100.0)
        self.gguf_writer.add_vision_rope_rescale_coords(2.0)

        # FFN activation (variant-specific)
        if self.model_variant in ["small", "base", "large"]:
            self.gguf_writer.add_vision_use_gelu(True)
        else:  # huge_plus, giant
            self.gguf_writer.add_vision_use_silu(True)

        # Storage tokens
        self.gguf_writer.add_vision_num_storage_tokens(4)

    def modify_tensors(self, data_torch, name, bid):
        # CLS token: [1, 1, embed_dim] → [embed_dim, 1]
        if "cls_token" in name:
            return [(self.map_tensor_name(name), data_torch.squeeze(0).transpose(0, 1))]

        # Storage tokens: [1, 4, embed_dim] → [embed_dim, 4]
        if "register_tokens" in name:
            return [(self.map_tensor_name(name), data_torch.squeeze(0).transpose(0, 1))]

        # LayerScale: gamma → weight
        if ".ls1.gamma" in name or ".ls2.gamma" in name:
            name = name.replace(".gamma", ".weight")
            return [(self.map_tensor_name(name), data_torch)]

        # Split fused QKV if present
        if ".qkv." in name:
            c = data_torch.shape[0] // 3
            return [
                (self.map_tensor_name(name.replace("qkv", "q")), data_torch[:c]),
                (self.map_tensor_name(name.replace("qkv", "k")), data_torch[c:c*2]),
                (self.map_tensor_name(name.replace("qkv", "v")), data_torch[c*2:]),
            ]

        # Default: map tensor name
        return [(self.map_tensor_name(name), data_torch)]
```

**Comparison**:

| Aspect | Qwen3VL | DINOv3 |
|--------|---------|--------|
| **HF model class** | Qwen3VLForConditionalGeneration | Dinov2Model |
| **Variant detection** | From depth/num_heads | From hidden_size |
| **Conv3D splitting** | Yes (temporal dimension) | No (single Conv2D) |
| **CLS token** | Not present | Transpose [1,1,768]→[768,1] |
| **Storage tokens** | Not present | Transpose [1,4,768]→[768,4] |
| **QKV splitting** | Same pattern | Same pattern |
| **LayerScale** | Not present | Rename gamma→weight |
| **Projector** | Has merger tensors | No projector |
| **Deepstack** | Complex handling | Not present |

### Tensor Shape Evolution Diagrams

The following diagrams show how tensor shapes evolve during the conversion process.

#### 1. CLS Token Transformation

```mermaid
graph LR
    A["HuggingFace<br/>cls_token<br/>[1, 1, 768]<br/>(batch, seq, embd)"] --> B["squeeze(0)<br/>[1, 768]<br/>(seq, embd)"]
    B --> C["transpose(0, 1)<br/>[768, 1]<br/>(embd, seq)"]
    C --> D["GGUF<br/>v.class_embd<br/>[768, 1]<br/>(row-major)"]

    style A fill:#ffebee
    style D fill:#e8f5e9
```

**Why**: GGML expects embeddings in column-major-like format where embedding dimension is the first dimension.

#### 2. Storage Tokens Transformation

```mermaid
graph LR
    A["HuggingFace<br/>register_tokens<br/>[1, 4, 768]<br/>(batch, num_tokens, embd)"] --> B["squeeze(0)<br/>[4, 768]<br/>(num_tokens, embd)"]
    B --> C["transpose(0, 1)<br/>[768, 4]<br/>(embd, num_tokens)"]
    C --> D["GGUF<br/>v.storage_tokens<br/>[768, 4]<br/>(row-major)"]

    style A fill:#ffebee
    style D fill:#e8f5e9
```

**Why**: Same reasoning as CLS token - GGML's layout convention requires embedding dimension first.

#### 3. QKV Split Transformation

```mermaid
graph TD
    A["HuggingFace<br/>qkv.weight<br/>[2304, 768]<br/>(3×hidden_size, embd)"] --> B{Split along<br/>dimension 0}
    B --> C["Q tensor<br/>[768, 768]<br/>[:768]"]
    B --> D["K tensor<br/>[768, 768]<br/>[768:1536]"]
    B --> E["V tensor<br/>[768, 768]<br/>[1536:2304]"]

    C --> F["GGUF<br/>v.blk.N.attn_q.weight<br/>[768, 768]"]
    D --> G["GGUF<br/>v.blk.N.attn_k.weight<br/>[768, 768]"]
    E --> H["GGUF<br/>v.blk.N.attn_v.weight<br/>[768, 768]"]

    style A fill:#ffebee
    style F fill:#e8f5e9
    style G fill:#e8f5e9
    style H fill:#e8f5e9
```

**Why**: HuggingFace fuses QKV into a single tensor for efficiency. GGML requires separate Q, K, V tensors for flexible attention implementations.

#### 4. Complete Token Concatenation Flow (Runtime)

```mermaid
graph TD
    A["Input Image<br/>256×256×3"] --> B["Patch Embedding<br/>Conv2D(16×16)"]
    B --> C["Patch Tokens<br/>[256, 768]<br/>(16×16=256 patches)"]

    D["Storage Tokens<br/>[4, 768]<br/>loaded from GGUF"] --> E["Token Concat"]
    F["CLS Token<br/>[1, 768]<br/>loaded from GGUF"] --> E
    C --> E

    E --> G["Final Sequence<br/>[261, 768]<br/>4+1+256=261 tokens"]
    G --> H["2D RoPE<br/>Position Encoding"]
    H --> I["ViT Transformer<br/>12 layers"]
    I --> J["Output Embeddings<br/>[261, 768]"]

    style A fill:#e3f2fd
    style G fill:#fff3e0
    style J fill:#e8f5e9
```

**Token Order**: `[storage_0, storage_1, storage_2, storage_3, cls, patch_0, ..., patch_255]`

**Note**: For 224×224 images: 14×14 = 196 patches → 4+1+196 = 201 tokens total

---

## Phase 3: GGUF Metadata Extensions

### Step 3A: Update `gguf-py/gguf/constants.py` (~10 lines)

**What**: Add metadata key definitions for DINOv3-specific parameters

**Why Needed**:
- **Key registry**: All GGUF metadata keys must be registered in constants
- **Type safety**: Keys are string constants (prevents typos)
- **Documentation**: Central place to see all available metadata

#### Qwen3VL Example:

**File**: `gguf-py/gguf/constants.py`

```python
# VisionProjectorType enum (line ~3367)
class VisionProjectorType:
    CLIP = "clip"
    QWEN2VL = "qwen2vl"
    QWEN25VL = "qwen2_5vl"
    QWEN3VL = "qwen3vl"     # Added for Qwen3VL
    INTERNVL = "internvl"
    # ... other types ...

# ClipVision metadata keys (line ~282-318)
class ClipVision:
    IMAGE_SIZE = "clip.vision.image_size"
    PATCH_SIZE = "clip.vision.patch_size"
    # ... existing keys ...

    # Qwen3VL uses existing keys:
    # - SPATIAL_MERGE_SIZE for n_merge
    # - IS_DEEPSTACK_LAYERS for deepstack tracking
```

**Qwen3VL didn't add new keys**, it reused existing ones:
- `SPATIAL_MERGE_SIZE`: Already existed for spatial merging
- `IS_DEEPSTACK_LAYERS`: Added for deepstack layer tracking

#### DINOv3 Implementation:

```python
# VisionProjectorType enum
class VisionProjectorType:
    # ... existing ...
    QWEN3VL = "qwen3vl"
    DINOV3 = "dinov3"       # NEW

# ClipVision metadata keys
class ClipVision:
    # ... existing keys ...

    # NEW: DINOv3-specific keys
    ROPE_THETA = "clip.vision.rope_theta"
    ROPE_RESCALE_COORDS = "clip.vision.rope_rescale_coords"
    NUM_STORAGE_TOKENS = "clip.vision.num_storage_tokens"
```

**Why New Keys for DINOv3**:
- `ROPE_THETA`: No other model uses theta=100.0 (most use 10000.0)
- `ROPE_RESCALE_COORDS`: DINOv3-specific coordinate rescaling (2.0x)
- `NUM_STORAGE_TOKENS`: Unique to DINOv3 (4 storage tokens)

**Why Namespace Under `ClipVision`**:
- All vision encoder metadata goes under `clip.vision.*`
- Even though DINOv3 isn't CLIP, it's a vision encoder
- Follows existing pattern (Qwen3VL also uses `clip.vision.*`)

---

### Step 3B: Update `gguf-py/gguf/gguf_writer.py` (~10 lines)

**What**: Add helper methods for writing DINOv3 metadata

**Why Needed**:
- **Convenience**: Encapsulates key name and type
- **Type enforcement**: Method signature ensures correct data type
- **Consistency**: All metadata uses helper methods

#### Qwen3VL Example:

**File**: `gguf-py/gguf/gguf_writer.py`

Qwen3VL reused existing helper methods:

```python
# Already existed (used by Qwen3VL)
def add_vision_spatial_merge_size(self, size: int) -> None:
    self.add_uint32(Keys.ClipVision.SPATIAL_MERGE_SIZE, size)

def add_vision_is_deepstack_layers(self, layers: list[bool]) -> None:
    self.add_bool_array(Keys.ClipVision.IS_DEEPSTACK_LAYERS, layers)

def add_vision_use_gelu(self, use_gelu: bool) -> None:
    self.add_bool(Keys.ClipVision.USE_GELU, use_gelu)
```

#### DINOv3 Implementation:

```python
# NEW: DINOv3-specific helper methods
def add_vision_rope_theta(self, theta: float) -> None:
    self.add_float32(Keys.ClipVision.ROPE_THETA, theta)

def add_vision_rope_rescale_coords(self, rescale: float) -> None:
    self.add_float32(Keys.ClipVision.ROPE_RESCALE_COORDS, rescale)

def add_vision_num_storage_tokens(self, num_tokens: int) -> None:
    self.add_uint32(Keys.ClipVision.NUM_STORAGE_TOKENS, num_tokens)
```

**Why Specific Data Types**:
- `rope_theta`: float32 (continuous value)
- `rope_rescale_coords`: float32 (scaling factor)
- `num_storage_tokens`: uint32 (count, always integer)

---

### Step 3C: Update `gguf-py/gguf/tensor_mapping.py` (TBD)

**What**: Map HuggingFace tensor names to GGUF standard names

**Why TBD**:
- Need to download actual DINOv3 checkpoint to inspect tensor names
- HF model structure might differ from expectations
- Must verify before finalizing mappings

**Note**: This will be determined by inspecting the actual HuggingFace checkpoint structure.

---

## Phase 4: Build System

### Step 4: Update Build Configuration

**What**: Add `tools/mtmd/models/dinov3.cpp` to CMake source list

**Why Needed**:
- CMake must know about new source file to compile it
- Otherwise: linker error "undefined reference to clip_graph_dinov3::build()"

#### Qwen3VL Example:

When Qwen3VL was added, `tools/mtmd/models/qwen3vl.cpp` was added to the build system.

**Location**: Look for `MTMD_SOURCES` or similar in CMakeLists.txt

```cmake
set(MTMD_SOURCES
    tools/mtmd/clip.cpp
    tools/mtmd/models/clip.cpp
    tools/mtmd/models/qwen2vl.cpp
    tools/mtmd/models/qwen3vl.cpp    # Added for Qwen3VL
    tools/mtmd/models/internvl.cpp
    # ... other models ...
)
```

#### DINOv3 Implementation:

```cmake
set(MTMD_SOURCES
    tools/mtmd/clip.cpp
    tools/mtmd/models/clip.cpp
    tools/mtmd/models/qwen3vl.cpp
    tools/mtmd/models/dinov3.cpp     # NEW: Add DINOv3
    tools/mtmd/models/internvl.cpp
    # ... other models ...
)
```

---

## Phase 5: Testing and Validation

### Step 5A: Create `tests/test_dinov3_validation.py`

**What**: Python script that compares llama.cpp output to HuggingFace reference

**Why Critical**:
- **Correctness verification**: Only way to know if implementation is correct
- **Regression testing**: Detect if future changes break DINOv3
- **Debugging aid**: Identifies which component has errors

#### Qwen3VL Example:

Qwen3VL likely had similar validation (not in public repo), but the pattern is:

```python
# Hypothetical Qwen3VL validation
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

# Load HF model
model = Qwen2VLForConditionalGeneration.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

# Inference
inputs = processor(images=image, return_tensors="pt")
outputs = model.vision_model(**inputs)
emb_hf = outputs.last_hidden_state

# Load llama.cpp output
emb_cpp = load_cpp_output("qwen3vl_output.npy")

# Validate
cos_sim = cosine_similarity(emb_hf, emb_cpp)
assert cos_sim > 0.9999, f"Similarity too low: {cos_sim}"
```

#### DINOv3 Validation Script:

```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

# Load HuggingFace model
model_name = "facebook/dinov3-base-pretrain-lvd1689m"
processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, device_map="cpu")
model.eval()

# Load test image
image = Image.open("test_images/cat.jpg")

# HuggingFace inference
inputs = processor(images=image, return_tensors="pt")
with torch.inference_mode():
    outputs = model(**inputs)

# Extract outputs
cls_emb_hf = outputs.last_hidden_state[:, 0, :].numpy()  # CLS token
storage_emb_hf = outputs.last_hidden_state[:, 1:5, :].numpy()  # Storage tokens (indices 1-4)
patch_emb_hf = outputs.last_hidden_state[:, 5:, :].numpy()  # Patch tokens (skip storage+cls)

# llama.cpp inference (run separately)
# ./build/bin/llama-vision-test dinov3-base.gguf test_images/cat.jpg output.npy
emb_cpp = np.load("output.npy")

# Parse llama.cpp output
# Token order: [storage(4) | cls(1) | patches(...)]
n_embd = 768
storage_emb_cpp = emb_cpp[:n_embd*4].reshape(4, n_embd)
cls_emb_cpp = emb_cpp[n_embd*4:n_embd*5]
patch_emb_cpp = emb_cpp[n_embd*5:].reshape(-1, n_embd)

# Validation: CLS token
cos_sim_cls = np.dot(cls_emb_hf[0], cls_emb_cpp) / (
    np.linalg.norm(cls_emb_hf[0]) * np.linalg.norm(cls_emb_cpp)
)
print(f"CLS cosine similarity: {cos_sim_cls:.6f}")
assert cos_sim_cls > 0.9999, f"CLS similarity too low: {cos_sim_cls}"

# Validation: Storage tokens
for i in range(4):
    cos_sim = np.dot(storage_emb_hf[0, i], storage_emb_cpp[i]) / (
        np.linalg.norm(storage_emb_hf[0, i]) * np.linalg.norm(storage_emb_cpp[i])
    )
    print(f"Storage token {i} cosine similarity: {cos_sim:.6f}")
    assert cos_sim > 0.9999, f"Storage token {i} similarity too low: {cos_sim}"

# Validation: Patch tokens (sample)
for i in range(min(10, patch_emb_hf.shape[1])):
    cos_sim = np.dot(patch_emb_hf[0, i], patch_emb_cpp[i]) / (
        np.linalg.norm(patch_emb_hf[0, i]) * np.linalg.norm(patch_emb_cpp[i])
    )
    assert cos_sim > 0.9999, f"Patch {i} similarity too low: {cos_sim}"

print("✅ All validations PASSED")
```

**Key Validation Points**:
1. **CLS token**: First output token, most important for classification
2. **Storage tokens**: 4 additional tokens, verify they exist and are correct
3. **Patch tokens**: Sample random patches, verify similarity
4. **Token order**: Ensure [storage | cls | patches] order is correct

---

## Summary: Complete Workflow with Examples

### Visual Workflow Diagram

```mermaid
flowchart TD
    A[HuggingFace Checkpoint<br/>.pth/.safetensors] --> B[Python: convert_hf_to_gguf.py]

    B --> B1[Dinov3VisionModel.__init__]
    B1 --> |Extract config| B1a[Normalize keys<br/>num_heads → num_attention_heads]
    B1a --> |Detect variant| B1b[By embed_dim:<br/>384→S, 768→B, 1024→L]

    B --> B2[Dinov3VisionModel.set_gguf_parameters]
    B2 --> |Write metadata| B2a[projector_type=dinov3<br/>rope_theta=100.0<br/>num_storage_tokens=4]

    B --> B3[Dinov3VisionModel.modify_tensors]
    B3 --> |Transform tensors| B3a[Transpose CLS & storage<br/>Split QKV<br/>Handle LayerScale]

    B1b & B2a & B3a --> C[GGUF File<br/>dinov3-base.gguf]

    C --> |Metadata| C1[projector_type<br/>rope_theta<br/>num_storage_tokens]
    C --> |Tensors| C2[storage_tokens<br/>class_embd<br/>patch_embd<br/>attn_q/k/v<br/>ls1/ls2]

    C1 & C2 --> D[C++: clip_model_load]

    D --> D1[Read Metadata]
    D1 --> |Parse| D1a[PROJECTOR_TYPE_DINOV3<br/>rope_theta=100.0]

    D --> D2[Set Hyperparameters]
    D2 --> |Configure| D2a[image_size=256<br/>patch_size=16<br/>ffn_op=GELU/SILU]

    D --> D3[Load Tensors]
    D3 --> |Map to structs| D3a[model.storage_tokens<br/>model.class_embedding<br/>layer.ls_1_w]

    D1a & D2a & D3a --> E[clip_ctx<br/>In-Memory Model]

    E --> F[Runtime: clip_encode_internal]

    F --> F1[Preprocess Image]
    F1 --> |Resize/crop| F1a[256x256 → 224x224<br/>or keep 256]

    F --> F2[Create Graph Builder]
    F2 --> |Factory pattern| F2a[clip_graph_dinov3<br/>instance]

    F --> F3[Build Computation Graph]
    F3 --> F3a[Patch Embedding<br/>Conv2D]
    F3a --> F3b[Token Concat<br/>storage+cls+patches]
    F3b --> F3c[2D RoPE<br/>Position Encoding]
    F3c --> F3d[ViT Transformer<br/>+ LayerScale]

    F --> F4[Execute Graph]
    F4 --> |ggml_backend_graph_compute| F4a[Forward pass]

    F4a --> G[Output Embeddings<br/>n_embd × n_tokens]

    G --> H[Validation:<br/>test_dinov3_validation.py]

    H --> H1{Compare vs HuggingFace}
    H1 --> |CLS token| H1a[cosine_sim > 0.9999 ✓]
    H1 --> |Storage tokens| H1b[cosine_sim > 0.9999 ✓]
    H1 --> |Patch tokens| H1c[cosine_sim > 0.9999 ✓]

    H1a & H1b & H1c --> I[Success!]

    style A fill:#e1f5ff
    style C fill:#fff3e0
    style E fill:#f3e5f5
    style G fill:#e8f5e9
    style I fill:#c8e6c9
```

### Text-Based Information Flow

**For Copy/Paste Reference**:

```
HuggingFace Checkpoint (.pth or .safetensors)
    ↓
[Python] convert_hf_to_gguf.py
    ├─ Dinov3VisionModel.__init__()
    │   - Extract config (Qwen3VL example: compute image_size from num_pos)
    │   - Normalize keys (num_heads → num_attention_heads)
    │   - Detect variant (DINOv3: by embed_dim; Qwen3VL: by depth)
    │
    ├─ Dinov3VisionModel.set_gguf_parameters()
    │   - Write projector_type="dinov3" (Qwen3VL: "qwen3vl")
    │   - Write rope_theta=100.0 (Qwen3VL: uses default)
    │   - Write num_storage_tokens=4 (Qwen3VL: spatial_merge_size=2)
    │
    └─ Dinov3VisionModel.modify_tensors()
        - Transpose CLS token (Qwen3VL: N/A)
        - Transpose storage tokens (Qwen3VL: N/A)
        - Split QKV (Qwen3VL: same pattern)
        - Split Conv3D (Qwen3VL: temporal split; DINOv3: N/A)
    ↓
GGUF File (dinov3-base.gguf)
    ├─ Metadata
    │   - projector_type="dinov3"
    │   - rope_theta=100.0
    │   - num_storage_tokens=4
    │
    └─ Tensors
        - v.storage_tokens [768, 4]
        - v.class_embd [768, 1]
        - v.patch_embd.weight [768, 3, 16, 16]
        - v.blk.{N}.attn_{q,k,v}.{weight,bias}
        - v.blk.{N}.ls{1,2}.weight (LayerScale)
    ↓
[C++] clip_model_load() in clip.cpp
    ├─ Read metadata
    │   - projector_type → PROJECTOR_TYPE_DINOV3
    │   - rope_theta → hparams.rope_theta = 100.0
    │
    ├─ Set hyperparameters (switch on projector_type)
    │   - image_size = 256
    │   - patch_size = 16
    │   - ffn_op = FFN_GELU or FFN_SILU (auto-detect)
    │
    └─ Load tensors
        - model.storage_tokens = get_tensor(TN_STORAGE_TOKENS)
        - model.class_embedding = get_tensor(TN_CLASS_EMBD)
        - model.patch_embeddings = get_tensor(TN_PATCH_EMBD)
        - layer.ls_1_w = get_tensor(...) (LayerScale)
    ↓
clip_ctx (in-memory model)
    ↓
[Runtime] clip_encode_internal()
    ├─ Preprocess image (resize to 256, crop to 224, or use full 256)
    │
    ├─ Create graph builder: clip_graph_builder_factory()
    │   → Returns clip_graph_dinov3 instance
    │
    ├─ Call build() to create computation graph
    │   - Patch embedding (Conv2D)
    │   - Token concatenation (storage + cls + patches)
    │   - 2D RoPE position encoding
    │   - ViT transformer layers
    │   - LayerScale application
    │
    └─ Execute graph: ggml_backend_graph_compute()
    ↓
Output Embeddings [n_embd * n_tokens]
    ↓
[Validation] test_dinov3_validation.py
    - Load HuggingFace model
    - Compare CLS token: cosine_sim > 0.9999 ✓
    - Compare storage tokens: cosine_sim > 0.9999 ✓
    - Compare patch tokens: cosine_sim > 0.9999 ✓
```

This implementation follows llama.cpp's established patterns (as demonstrated by Qwen3VL) while handling DINOv3's unique architecture features (storage tokens, 2D RoPE, LayerScale).
