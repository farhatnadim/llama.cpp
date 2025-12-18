# DINOv3 Implementation - Test-Driven Development Plan

## Related Documents

- [Implementation Plan with Explanations](dinov3_plan_explanation.md) - Step-by-step implementation guide with Qwen3VL comparisons
- [Test Specification Document](dinov3_test_specification.md) - Complete specifications for all 36 tests
- [Qwen3VL Implementation Study](qwen3vl_implementation_study.md) - Generic workflow guide for vision encoders
- [Design History README](README.md) - Quick start guide and document overview

## Overview

This document defines the TDD approach for DINOv3 implementation. Each step has:
- **Input**: What goes into the component
- **Output**: What should come out
- **Test Cases**: How to verify correctness
- **Success Criteria**: What makes the test pass

**Implementation Order**: We'll implement bottom-up with tests at each layer:
1. Python conversion (GGUF generation)
2. C++ metadata loading
3. C++ tensor loading
4. C++ graph building
5. C++ execution
6. End-to-end validation

---

## Test Infrastructure Setup

### Prerequisites

```bash
# Install dependencies
pip install torch transformers pillow numpy pytest gguf

# Download test assets
mkdir -p tests/fixtures/dinov3
cd tests/fixtures/dinov3

# Download small test image (for quick iteration)
wget https://github.com/pytorch/hub/raw/master/images/dog.jpg -O test_dog.jpg

# Download DINOv3 ViT-B/16 model (base variant, good starting point)
python -c "
from transformers import AutoModel, AutoImageProcessor
model = AutoModel.from_pretrained('facebook/dinov2-base')
processor = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
model.save_pretrained('hf_checkpoint/')
processor.save_pretrained('hf_checkpoint/')
"
```

### Test Data Fixtures

Create `tests/fixtures/dinov3/test_config.json`:
```json
{
  "model_type": "dinov2",
  "image_size": 256,
  "patch_size": 16,
  "hidden_size": 768,
  "num_hidden_layers": 12,
  "num_attention_heads": 12,
  "mlp_ratio": 4,
  "test_image": "test_dog.jpg",
  "expected_tokens": {
    "224x224": 201,
    "256x256": 261,
    "384x384": 581,
    "512x512": 1029
  }
}
```

---

## Phase 1: Python Conversion (HuggingFace → GGUF)

### Step 1.1: Metadata Extraction

**File**: `gguf-py/gguf/constants.py` + `gguf-py/gguf/gguf_writer.py`

**Input**:
- None (just adding constants)

**Output**:
- New constants defined
- New helper methods available

**Test Case 1.1.1**: Constants are defined correctly

```python
# tests/test_dinov3_constants.py
import pytest
from gguf import constants, gguf_writer

def test_dinov3_projector_type_exists():
    """Test that DINOV3 projector type is registered"""
    assert hasattr(constants.VisionProjectorType, 'DINOV3')
    assert constants.VisionProjectorType.DINOV3 == "dinov3"

def test_dinov3_metadata_keys_exist():
    """Test that DINOv3-specific metadata keys are defined"""
    assert hasattr(constants.Keys.ClipVision, 'ROPE_THETA')
    assert hasattr(constants.Keys.ClipVision, 'ROPE_RESCALE_COORDS')
    assert hasattr(constants.Keys.ClipVision, 'NUM_STORAGE_TOKENS')

    # Verify key string format
    assert constants.Keys.ClipVision.ROPE_THETA == "clip.vision.rope_theta"
    assert constants.Keys.ClipVision.ROPE_RESCALE_COORDS == "clip.vision.rope_rescale_coords"
    assert constants.Keys.ClipVision.NUM_STORAGE_TOKENS == "clip.vision.num_storage_tokens"

def test_gguf_writer_methods_exist():
    """Test that helper methods are available"""
    writer = gguf_writer.GGUFWriter("test.gguf", "test")

    assert hasattr(writer, 'add_vision_rope_theta')
    assert hasattr(writer, 'add_vision_rope_rescale_coords')
    assert hasattr(writer, 'add_vision_num_storage_tokens')

    # Test method signatures (should not raise)
    writer.add_vision_rope_theta(100.0)
    writer.add_vision_rope_rescale_coords(2.0)
    writer.add_vision_num_storage_tokens(4)
```

**Success Criteria**:
- ✅ All constants defined
- ✅ Helper methods callable
- ✅ No import errors

---

### Step 1.2: Converter Class Registration

**File**: `convert_hf_to_gguf.py`

**Input**:
- HuggingFace checkpoint directory: `tests/fixtures/dinov3/hf_checkpoint/`

**Output**:
- Converter class successfully registered
- Can instantiate `Dinov3VisionModel`

**Test Case 1.2.1**: Model registration

```python
# tests/test_dinov3_converter_registration.py
import pytest
from pathlib import Path
from convert_hf_to_gguf import ModelBase, Dinov3VisionModel

def test_dinov3_model_registered():
    """Test that Dinov3VisionModel is registered"""
    # Check registration decorator worked
    assert "Dinov2Model" in ModelBase._model_classes
    assert ModelBase._model_classes["Dinov2Model"] == Dinov3VisionModel

def test_dinov3_model_instantiation():
    """Test that we can instantiate the converter"""
    from transformers import AutoConfig

    # Load HF config
    config_path = Path("tests/fixtures/dinov3/hf_checkpoint/")
    hf_config = AutoConfig.from_pretrained(config_path)

    # Create converter instance
    converter = Dinov3VisionModel(
        dir_model=config_path,
        ftype=gguf.GGMLQuantizationType.F32,
        fname_out="test_output.gguf",
        is_big_endian=False,
    )

    assert converter is not None
    assert converter.model_arch == gguf.MODEL_ARCH.CLIP  # Vision model
    assert converter.model_variant is not None  # Should detect "base"

def test_dinov3_variant_detection():
    """Test that variant is detected correctly from embed_dim"""
    test_cases = [
        (384, "small"),
        (768, "base"),
        (1024, "large"),
        (1280, "huge_plus"),
        (4096, "giant"),
    ]

    for embed_dim, expected_variant in test_cases:
        # Mock config with specific embed_dim
        mock_config = {"hidden_size": embed_dim, "num_heads": 12, "depth": 12}
        # ... instantiate converter with mock config ...
        # assert converter.model_variant == expected_variant
```

**Success Criteria**:
- ✅ Model class registered under "Dinov2Model"
- ✅ Can instantiate converter
- ✅ Variant detection works for all 5 variants

---

### Step 1.3: Metadata Writing

**Input**:
- Converter instance with loaded HF config

**Output**:
- GGUF file with correct metadata

**Test Case 1.3.1**: GGUF metadata correctness

```python
# tests/test_dinov3_metadata_writing.py
import pytest
import gguf
from pathlib import Path

def test_dinov3_metadata_written(tmp_path):
    """Test that all DINOv3 metadata is written to GGUF"""
    # Run converter
    output_path = tmp_path / "dinov3_base.gguf"
    converter = Dinov3VisionModel(
        dir_model=Path("tests/fixtures/dinov3/hf_checkpoint/"),
        ftype=gguf.GGMLQuantizationType.F32,
        fname_out=output_path,
        is_big_endian=False,
    )
    converter.write()

    # Read GGUF metadata
    reader = gguf.GGUFReader(output_path)
    metadata = {field.name: field for field in reader.fields}

    # Test projector type
    assert "clip.projector_type" in metadata
    assert metadata["clip.projector_type"].parts[0] == b"dinov3"

    # Test RoPE configuration
    assert "clip.vision.rope_theta" in metadata
    assert abs(metadata["clip.vision.rope_theta"].parts[0] - 100.0) < 1e-6

    assert "clip.vision.rope_rescale_coords" in metadata
    assert abs(metadata["clip.vision.rope_rescale_coords"].parts[0] - 2.0) < 1e-6

    # Test storage tokens
    assert "clip.vision.num_storage_tokens" in metadata
    assert metadata["clip.vision.num_storage_tokens"].parts[0] == 4

    # Test FFN activation (base model should use GELU)
    assert "clip.vision.use_gelu" in metadata
    assert metadata["clip.vision.use_gelu"].parts[0] == True

    # Test standard vision metadata
    assert "clip.vision.image_size" in metadata
    assert "clip.vision.patch_size" in metadata
    assert metadata["clip.vision.patch_size"].parts[0] == 16

def test_dinov3_ffn_activation_by_variant(tmp_path):
    """Test that FFN activation is set correctly based on variant"""
    test_cases = [
        ("small", True, False),   # GELU
        ("base", True, False),    # GELU
        ("large", True, False),   # GELU
        ("huge_plus", False, True),  # SwiGLU
        ("giant", False, True),   # SwiGLU
    ]

    for variant, expect_gelu, expect_silu in test_cases:
        # ... create GGUF with specific variant ...
        # reader = gguf.GGUFReader(output_path)
        # metadata = {field.name: field for field in reader.fields}
        # assert metadata["clip.vision.use_gelu"].parts[0] == expect_gelu
        # assert metadata["clip.vision.use_silu"].parts[0] == expect_silu
```

**Success Criteria**:
- ✅ Projector type = "dinov3"
- ✅ RoPE theta = 100.0
- ✅ RoPE rescale = 2.0
- ✅ Storage tokens = 4
- ✅ FFN activation correct for variant
- ✅ Standard metadata (image_size, patch_size, etc.)

---

### Step 1.4: Tensor Name Mapping

**Input**:
- HuggingFace tensor with original name
- Tensor data (PyTorch tensor)

**Output**:
- GGUF tensor with mapped name
- Correctly transformed shape

**Test Case 1.4.1**: Tensor name mapping

```python
# tests/test_dinov3_tensor_mapping.py
import pytest
import torch
from convert_hf_to_gguf import Dinov3VisionModel

def test_cls_token_mapping():
    """Test CLS token name and shape transformation"""
    # Input: HF format
    name_hf = "cls_token"
    data_hf = torch.randn(1, 1, 768)  # [batch, tokens, embed_dim]

    # Expected output: GGUF format
    name_gguf_expected = "v.class_embd"
    shape_gguf_expected = (768, 1)  # [embed_dim, tokens]

    # Test conversion
    converter = create_test_converter()
    results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

    assert len(results) == 1
    name_gguf, data_gguf = results[0]

    assert name_gguf == name_gguf_expected
    assert data_gguf.shape == shape_gguf_expected
    assert torch.allclose(data_gguf, data_hf.squeeze(0).transpose(0, 1))

def test_storage_tokens_mapping():
    """Test storage tokens name and shape transformation"""
    # Input: HF format
    name_hf = "register_tokens"
    data_hf = torch.randn(1, 4, 768)  # [batch, 4 tokens, embed_dim]

    # Expected output: GGUF format
    name_gguf_expected = "v.storage_tokens"
    shape_gguf_expected = (768, 4)  # [embed_dim, 4 tokens]

    converter = create_test_converter()
    results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

    assert len(results) == 1
    name_gguf, data_gguf = results[0]

    assert name_gguf == name_gguf_expected
    assert data_gguf.shape == shape_gguf_expected

def test_qkv_splitting():
    """Test that fused QKV is split into separate Q, K, V tensors"""
    # Input: HF format (fused QKV)
    name_hf = "blocks.0.attn.qkv.weight"
    embed_dim = 768
    data_hf = torch.randn(embed_dim * 3, embed_dim)  # [3*embed_dim, embed_dim]

    # Expected output: 3 separate tensors
    converter = create_test_converter()
    results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

    assert len(results) == 3

    # Check Q tensor
    name_q, data_q = results[0]
    assert "attn_q" in name_q
    assert data_q.shape == (embed_dim, embed_dim)
    assert torch.allclose(data_q, data_hf[:embed_dim])

    # Check K tensor
    name_k, data_k = results[1]
    assert "attn_k" in name_k
    assert data_k.shape == (embed_dim, embed_dim)
    assert torch.allclose(data_k, data_hf[embed_dim:embed_dim*2])

    # Check V tensor
    name_v, data_v = results[2]
    assert "attn_v" in name_v
    assert data_v.shape == (embed_dim, embed_dim)
    assert torch.allclose(data_v, data_hf[embed_dim*2:])

def test_layerscale_mapping():
    """Test LayerScale gamma → weight renaming"""
    # Input: HF format
    name_hf = "blocks.0.ls1.gamma"
    data_hf = torch.ones(768) * 1e-5  # LayerScale initialized to 1e-5

    # Expected output: renamed to .weight
    name_gguf_expected = "v.blk.0.ls1.weight"

    converter = create_test_converter()
    results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

    assert len(results) == 1
    name_gguf, data_gguf = results[0]

    assert "ls1.weight" in name_gguf
    assert torch.allclose(data_gguf, data_hf)

def test_patch_embed_mapping():
    """Test patch embedding Conv2D mapping"""
    # Input: HF format
    name_hf = "patch_embed.proj.weight"
    data_hf = torch.randn(768, 3, 16, 16)  # [out_channels, in_channels, kh, kw]

    # Expected output: GGUF format
    name_gguf_expected = "v.patch_embd.weight"

    converter = create_test_converter()
    results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

    assert len(results) == 1
    name_gguf, data_gguf = results[0]

    assert name_gguf == name_gguf_expected
    assert data_gguf.shape == data_hf.shape  # Conv2D shape unchanged
```

**Success Criteria**:
- ✅ CLS token: `cls_token` → `v.class_embd`, shape [1,1,768] → [768,1]
- ✅ Storage tokens: `register_tokens` → `v.storage_tokens`, shape [1,4,768] → [768,4]
- ✅ QKV splitting: 1 fused tensor → 3 separate tensors
- ✅ LayerScale: `.gamma` → `.weight`
- ✅ Patch embedding: correct name mapping

---

### Step 1.5: End-to-End Conversion

**Input**:
- HuggingFace checkpoint directory: `tests/fixtures/dinov3/hf_checkpoint/`

**Output**:
- GGUF file: `tests/fixtures/dinov3/dinov3_base_f32.gguf`

**Test Case 1.5.1**: Full conversion pipeline

```python
# tests/test_dinov3_full_conversion.py
import pytest
import subprocess
from pathlib import Path

def test_full_conversion_runs():
    """Test that conversion completes without errors"""
    cmd = [
        "python", "convert_hf_to_gguf.py",
        "tests/fixtures/dinov3/hf_checkpoint/",
        "--outfile", "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        "--outtype", "f32",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    assert result.returncode == 0, f"Conversion failed: {result.stderr}"
    assert Path("tests/fixtures/dinov3/dinov3_base_f32.gguf").exists()

def test_gguf_file_structure():
    """Test that GGUF file has expected structure"""
    reader = gguf.GGUFReader("tests/fixtures/dinov3/dinov3_base_f32.gguf")

    # Test metadata count
    assert len(reader.fields) > 20  # Should have many metadata fields

    # Test tensor count
    # ViT-B/16 has:
    # - 1 patch_embd.weight
    # - 1 class_embd
    # - 1 storage_tokens
    # - Per layer (12 layers):
    #   - 6 attention tensors (q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b) = 8
    #   - 4 norm tensors (ln1_w, ln1_b, ln2_w, ln2_b) = 4
    #   - 4-6 FFN tensors (up_w, up_b, down_w, down_b, [gate_w, gate_b]) = 4-6
    #   - 2-4 LayerScale tensors (ls1_w, ls2_w) = 2
    # Total: ~3 + 12*(8+4+4+2) = 3 + 216 = 219 tensors minimum

    tensor_names = list(reader.tensors.keys())
    assert len(tensor_names) >= 200, f"Expected ~219 tensors, got {len(tensor_names)}"

    # Test specific tensors exist
    assert "v.class_embd" in tensor_names
    assert "v.storage_tokens" in tensor_names
    assert "v.patch_embd.weight" in tensor_names
    assert "v.blk.0.attn_q.weight" in tensor_names
    assert "v.blk.11.attn_v.bias" in tensor_names  # Last layer

    # Test tensor shapes
    tensors = {name: reader.tensors[name] for name in tensor_names}

    assert tensors["v.class_embd"].shape == (768, 1)
    assert tensors["v.storage_tokens"].shape == (768, 4)
    assert tensors["v.patch_embd.weight"].shape == (768, 3, 16, 16)
    assert tensors["v.blk.0.attn_q.weight"].shape == (768, 768)

def test_no_missing_tensors():
    """Test that no HF tensors were skipped"""
    import torch
    from transformers import AutoModel

    # Load HF model
    hf_model = AutoModel.from_pretrained("tests/fixtures/dinov3/hf_checkpoint/")
    hf_state_dict = hf_model.state_dict()

    # Load GGUF
    reader = gguf.GGUFReader("tests/fixtures/dinov3/dinov3_base_f32.gguf")
    gguf_tensor_names = set(reader.tensors.keys())

    # Check that all important HF tensors are present in GGUF
    important_hf_tensors = [
        "cls_token",
        "register_tokens",
        "patch_embed.proj.weight",
        "blocks.0.norm1.weight",
        "blocks.0.attn.qkv.weight",
        "blocks.11.norm2.bias",
    ]

    for hf_name in important_hf_tensors:
        # Convert HF name to GGUF name (simplified check)
        found = False
        if "cls_token" in hf_name:
            found = "v.class_embd" in gguf_tensor_names
        elif "register_tokens" in hf_name:
            found = "v.storage_tokens" in gguf_tensor_names
        # ... more checks ...

        assert found, f"HF tensor {hf_name} not found in GGUF"
```

**Success Criteria**:
- ✅ Conversion completes without errors
- ✅ GGUF file created
- ✅ ~219 tensors in GGUF (ViT-B/16)
- ✅ All critical tensors present
- ✅ Tensor shapes correct
- ✅ No HF tensors skipped

---

## Phase 2: C++ Model Loading

### Step 2.1: Projector Type Registration

**File**: `tools/mtmd/clip-impl.h`

**Input**:
- Header file with enum definitions

**Output**:
- New projector type enum value
- String mapping added

**Test Case 2.1.1**: Compile-time checks

```cpp
// tests/test_dinov3_projector_type.cpp
#include "clip-impl.h"
#include <cassert>
#include <string>

void test_dinov3_projector_type_exists() {
    // Test enum value exists
    projector_type type = PROJECTOR_TYPE_DINOV3;
    assert(type != PROJECTOR_TYPE_UNKNOWN);

    // Test string mapping exists
    std::string name = PROJECTOR_TYPE_NAMES[PROJECTOR_TYPE_DINOV3];
    assert(name == "dinov3");
}

void test_projector_type_ordering() {
    // Ensure DINOV3 comes before UNKNOWN
    assert(PROJECTOR_TYPE_DINOV3 < PROJECTOR_TYPE_UNKNOWN);
}

int main() {
    test_dinov3_projector_type_exists();
    test_projector_type_ordering();
    return 0;
}
```

**Success Criteria**:
- ✅ Code compiles
- ✅ Enum value accessible
- ✅ String mapping correct

---

### Step 2.2: Model Structure Extension

**File**: `tools/mtmd/clip-model.h`

**Input**:
- Model struct definition

**Output**:
- `storage_tokens` field added

**Test Case 2.2.1**: Structure size check

```cpp
// tests/test_dinov3_model_structure.cpp
#include "clip-model.h"
#include <cassert>

void test_storage_tokens_field_exists() {
    clip_model model;

    // Test field exists and is initialized to nullptr
    assert(model.storage_tokens == nullptr);

    // Test can assign tensor pointer
    ggml_tensor dummy_tensor;
    model.storage_tokens = &dummy_tensor;
    assert(model.storage_tokens == &dummy_tensor);
}

int main() {
    test_storage_tokens_field_exists();
    return 0;
}
```

**Success Criteria**:
- ✅ Code compiles
- ✅ Field accessible
- ✅ Can assign tensor pointer

---

### Step 2.3: GGUF Metadata Loading

**File**: `tools/mtmd/clip.cpp` (hyperparameter setup)

**Input**:
- GGUF file: `tests/fixtures/dinov3/dinov3_base_f32.gguf`

**Output**:
- `clip_ctx` with correct hyperparameters

**Test Case 2.3.1**: Hyperparameter loading

```cpp
// tests/test_dinov3_metadata_loading.cpp
#include "clip.h"
#include <cassert>
#include <cmath>

void test_load_dinov3_metadata() {
    // Load GGUF file
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);
    assert(ctx != nullptr);

    // Test projector type detected
    assert(ctx->proj_type() == PROJECTOR_TYPE_DINOV3);

    // Test hyperparameters
    const auto & hparams = ctx->model.hparams;

    // Image dimensions
    assert(hparams.image_size == 256);  // Default
    assert(hparams.patch_size == 16);

    // RoPE configuration
    assert(std::abs(hparams.rope_theta - 100.0f) < 1e-5);

    // Model architecture
    assert(hparams.n_embd == 768);  // ViT-B
    assert(hparams.n_layer == 12);
    assert(hparams.n_head == 12);

    // FFN configuration
    assert(hparams.ffn_op == FFN_GELU);  // Base model uses GELU

    // No spatial merging (unlike Qwen3VL)
    assert(hparams.n_merge == 0);

    clip_free(ctx);
}

void test_load_dinov3_huge_metadata() {
    // Test with huge+ model (should use SwiGLU)
    // (assuming we have a huge+ GGUF file)
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_huge_f32.gguf", 1);
    assert(ctx != nullptr);

    const auto & hparams = ctx->model.hparams;
    assert(hparams.n_embd == 1280);  // ViT-H+
    assert(hparams.ffn_op == FFN_SILU);  // Huge+ uses SwiGLU

    clip_free(ctx);
}

int main() {
    test_load_dinov3_metadata();
    // test_load_dinov3_huge_metadata();  // Optional: if we have huge model
    return 0;
}
```

**Success Criteria**:
- ✅ GGUF loads without errors
- ✅ Projector type = PROJECTOR_TYPE_DINOV3
- ✅ image_size = 256
- ✅ patch_size = 16
- ✅ rope_theta = 100.0
- ✅ ffn_op correct (GELU for base, SILU for huge+)
- ✅ n_merge = 0

---

### Step 2.4: Tensor Loading

**File**: `tools/mtmd/clip.cpp` (tensor loading)

**Input**:
- GGUF file with tensors

**Output**:
- `clip_model` with loaded tensors

**Test Case 2.4.1**: Tensor loading verification

```cpp
// tests/test_dinov3_tensor_loading.cpp
#include "clip.h"
#include <cassert>

void test_global_tensors_loaded() {
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);
    assert(ctx != nullptr);

    const auto & model = ctx->model;

    // Test CLS token loaded
    assert(model.class_embedding != nullptr);
    assert(model.class_embedding->ne[0] == 768);  // embed_dim
    assert(model.class_embedding->ne[1] == 1);    // 1 token

    // Test storage tokens loaded
    assert(model.storage_tokens != nullptr);
    assert(model.storage_tokens->ne[0] == 768);  // embed_dim
    assert(model.storage_tokens->ne[1] == 4);    // 4 tokens

    // Test patch embeddings loaded
    assert(model.patch_embeddings != nullptr);
    assert(model.patch_embeddings->ne[0] == 16);  // kernel_h
    assert(model.patch_embeddings->ne[1] == 16);  // kernel_w
    assert(model.patch_embeddings->ne[2] == 3);   // in_channels (RGB)
    assert(model.patch_embeddings->ne[3] == 768); // out_channels

    // Test position embeddings NOT loaded (DINOv3 uses RoPE)
    assert(model.position_embeddings == nullptr);

    clip_free(ctx);
}

void test_layer_tensors_loaded() {
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);
    assert(ctx != nullptr);

    const auto & model = ctx->model;
    const int n_layer = 12;

    // Test all layers loaded
    assert(model.layers.size() == n_layer);

    // Test first layer tensors
    const auto & layer0 = model.layers[0];

    // Attention tensors (Q, K, V separate, not fused)
    assert(layer0.q_w != nullptr);
    assert(layer0.q_b != nullptr);
    assert(layer0.k_w != nullptr);
    assert(layer0.k_b != nullptr);
    assert(layer0.v_w != nullptr);
    assert(layer0.v_b != nullptr);
    assert(layer0.o_w != nullptr);
    assert(layer0.o_b != nullptr);

    // Check attention tensor shapes
    assert(layer0.q_w->ne[0] == 768);  // embed_dim
    assert(layer0.q_w->ne[1] == 768);  // embed_dim

    // Normalization tensors
    assert(layer0.ln_1_w != nullptr);
    assert(layer0.ln_1_b != nullptr);
    assert(layer0.ln_2_w != nullptr);
    assert(layer0.ln_2_b != nullptr);

    // FFN tensors
    assert(layer0.ff_up_w != nullptr);
    assert(layer0.ff_up_b != nullptr);
    assert(layer0.ff_down_w != nullptr);
    assert(layer0.ff_down_b != nullptr);

    // FFN gate (only for SwiGLU models)
    // Base model uses GELU, so no gate
    // assert(layer0.ff_gate_w == nullptr);

    // LayerScale tensors (optional)
    // assert(layer0.ls_1_w != nullptr);
    // assert(layer0.ls_2_w != nullptr);

    // Test last layer
    const auto & layer11 = model.layers[11];
    assert(layer11.q_w != nullptr);
    assert(layer11.o_b != nullptr);

    clip_free(ctx);
}

void test_no_projector_tensors_loaded() {
    // DINOv3 should NOT load projector tensors (standalone vision encoder)
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);
    assert(ctx != nullptr);

    const auto & model = ctx->model;

    // These should be nullptr (no projector)
    assert(model.mm_0_w == nullptr);
    assert(model.mm_0_b == nullptr);
    assert(model.mm_1_w == nullptr);
    assert(model.mm_1_b == nullptr);

    clip_free(ctx);
}

int main() {
    test_global_tensors_loaded();
    test_layer_tensors_loaded();
    test_no_projector_tensors_loaded();
    return 0;
}
```

**Success Criteria**:
- ✅ CLS token: shape [768, 1]
- ✅ Storage tokens: shape [768, 4]
- ✅ Patch embeddings: shape [16, 16, 3, 768]
- ✅ Position embeddings: nullptr (uses RoPE)
- ✅ All 12 layers loaded
- ✅ Attention tensors: Q, K, V separate (not fused)
- ✅ LayerScale tensors present
- ✅ No projector tensors loaded

---

## Phase 3: C++ Graph Building

### Step 3.1: Graph Builder Registration

**File**: `tools/mtmd/models/models.h`

**Input**:
- Header with class declaration

**Output**:
- `clip_graph_dinov3` class declared

**Test Case 3.1.1**: Compilation check

```cpp
// tests/test_dinov3_graph_builder_registration.cpp
#include "models.h"
#include <cassert>
#include <memory>

void test_graph_builder_declaration() {
    // Test that class is declared
    clip_ctx dummy_ctx;
    clip_image_f32 dummy_img;

    // Should compile
    std::unique_ptr<clip_graph_dinov3> builder =
        std::make_unique<clip_graph_dinov3>(&dummy_ctx, dummy_img);

    assert(builder != nullptr);
}

int main() {
    test_graph_builder_declaration();
    return 0;
}
```

**Success Criteria**:
- ✅ Code compiles
- ✅ Can instantiate graph builder

---

### Step 3.2: Graph Builder Factory

**File**: `tools/mtmd/clip.cpp` (factory function)

**Input**:
- `clip_ctx` with DINOV3 projector type
- Test image

**Output**:
- `clip_graph_dinov3` instance

**Test Case 3.2.1**: Factory instantiation

```cpp
// tests/test_dinov3_graph_factory.cpp
#include "clip.h"
#include <cassert>

void test_factory_creates_dinov3_builder() {
    // Load DINOv3 model
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);
    assert(ctx != nullptr);
    assert(ctx->proj_type() == PROJECTOR_TYPE_DINOV3);

    // Create dummy image
    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3);

    // Test factory
    std::unique_ptr<clip_graph> builder = clip_graph_builder_factory(ctx, *img);

    assert(builder != nullptr);
    // Can't directly test type, but we can verify it doesn't throw

    clip_image_f32_free(img);
    clip_free(ctx);
}

int main() {
    test_factory_creates_dinov3_builder();
    return 0;
}
```

**Success Criteria**:
- ✅ Factory returns non-null builder
- ✅ Correct builder type instantiated

---

### Step 3.3: Graph Building (Structure)

**File**: `tools/mtmd/models/dinov3.cpp`

**Input**:
- `clip_ctx` with loaded model
- Test image (256x256)

**Output**:
- `ggml_cgraph` with correct structure

**Test Case 3.3.1**: Graph node count

```cpp
// tests/test_dinov3_graph_structure.cpp
#include "clip.h"
#include "models.h"
#include <cassert>

void test_graph_builds_successfully() {
    // Load model
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);
    assert(ctx != nullptr);

    // Create test image (256x256)
    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3, 0.5f);  // Fill with dummy data

    // Build graph
    clip_graph_dinov3 builder(ctx, *img);
    ggml_cgraph * graph = builder.build();

    assert(graph != nullptr);
    assert(graph->n_nodes > 0);

    // Expected number of nodes (rough estimate):
    // - 1 input node (patch embedding)
    // - Per layer (12):
    //   - 1 norm1
    //   - 3 QKV matmuls + 1 concat
    //   - 1 attention
    //   - 1 norm2
    //   - 2-3 FFN matmuls
    //   - 2 residuals
    //   = ~11-12 nodes per layer
    // Total: ~1 + 12*11 = ~133 nodes

    assert(graph->n_nodes >= 100);  // Should have many operations
    assert(graph->n_nodes <= 300);  // But not too many

    clip_image_f32_free(img);
    clip_free(ctx);
}

void test_graph_output_shape() {
    // Load model
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);

    // Create test image (256x256)
    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3, 0.5f);

    // Build graph
    clip_graph_dinov3 builder(ctx, *img);
    ggml_cgraph * graph = builder.build();

    // Get output node (last node in graph)
    ggml_tensor * output = graph->nodes[graph->n_nodes - 1];

    // For 256x256 image:
    // - Patches: (256/16)^2 = 16*16 = 256
    // - Storage: 4
    // - CLS: 1
    // - Total: 256 + 4 + 1 = 261 tokens

    const int expected_tokens = 261;
    const int embed_dim = 768;

    assert(output->ne[0] == embed_dim);
    assert(output->ne[1] == expected_tokens);

    clip_image_f32_free(img);
    clip_free(ctx);
}

void test_graph_multiple_resolutions() {
    // Test that graph handles different image sizes (RoPE flexibility)
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);

    int test_sizes[] = {224, 256, 384, 512};
    int expected_tokens[] = {
        4 + 1 + (224/16)*(224/16),  // 4 + 1 + 196 = 201
        4 + 1 + (256/16)*(256/16),  // 4 + 1 + 256 = 261
        4 + 1 + (384/16)*(384/16),  // 4 + 1 + 576 = 581
        4 + 1 + (512/16)*(512/16),  // 4 + 1 + 1024 = 1029
    };

    for (int i = 0; i < 4; i++) {
        int size = test_sizes[i];
        int expected = expected_tokens[i];

        // Create image
        clip_image_f32 * img = clip_image_f32_init();
        img->nx = size;
        img->ny = size;
        img->buf.resize(size * size * 3, 0.5f);

        // Build graph
        clip_graph_dinov3 builder(ctx, *img);
        ggml_cgraph * graph = builder.build();

        // Check output shape
        ggml_tensor * output = graph->nodes[graph->n_nodes - 1];
        assert(output->ne[1] == expected);

        clip_image_f32_free(img);
    }

    clip_free(ctx);
}

int main() {
    test_graph_builds_successfully();
    test_graph_output_shape();
    test_graph_multiple_resolutions();
    return 0;
}
```

**Success Criteria**:
- ✅ Graph builds without errors
- ✅ Node count reasonable (~100-300 nodes)
- ✅ Output shape: [768, 261] for 256x256 image
- ✅ Handles multiple resolutions (224, 256, 384, 512)

---

## Phase 4: C++ Execution

### Step 4.1: Graph Execution (Dummy Data)

**Input**:
- Built graph
- Dummy input data (all 0.5)

**Output**:
- Embeddings tensor (non-NaN, non-Inf)

**Test Case 4.1.1**: Execution completes

```cpp
// tests/test_dinov3_graph_execution.cpp
#include "clip.h"
#include <cassert>
#include <cmath>

void test_graph_executes_successfully() {
    // Load model
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);

    // Create test image (256x256, filled with 0.5)
    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3, 0.5f);

    // Encode (builds and executes graph)
    float * embeddings = clip_image_encode(ctx, 1, img, true);

    assert(embeddings != nullptr);

    // Test output dimensions
    const int n_tokens = 261;  // 4 + 1 + 256
    const int n_embd = 768;
    const int total_elements = n_tokens * n_embd;

    // Test values are reasonable (no NaN, no Inf)
    int nan_count = 0;
    int inf_count = 0;
    int zero_count = 0;

    for (int i = 0; i < total_elements; i++) {
        if (std::isnan(embeddings[i])) nan_count++;
        if (std::isinf(embeddings[i])) inf_count++;
        if (embeddings[i] == 0.0f) zero_count++;
    }

    assert(nan_count == 0);  // No NaNs
    assert(inf_count == 0);  // No Infs
    assert(zero_count < total_elements * 0.9);  // Not all zeros (at least 10% non-zero)

    // Test value range (should be roughly normalized)
    float min_val = embeddings[0];
    float max_val = embeddings[0];
    float sum = 0.0f;

    for (int i = 0; i < total_elements; i++) {
        if (embeddings[i] < min_val) min_val = embeddings[i];
        if (embeddings[i] > max_val) max_val = embeddings[i];
        sum += embeddings[i];
    }

    float mean = sum / total_elements;

    // Rough sanity checks (embeddings should be somewhat normalized)
    assert(min_val > -100.0f);  // Not extremely negative
    assert(max_val < 100.0f);   // Not extremely positive
    assert(std::abs(mean) < 10.0f);  // Mean close to zero (roughly)

    clip_image_f32_free(img);
    clip_free(ctx);
}

void test_deterministic_execution() {
    // Test that same input produces same output
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);

    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3, 0.5f);

    // First run
    float * embeddings1 = clip_image_encode(ctx, 1, img, true);

    // Second run
    float * embeddings2 = clip_image_encode(ctx, 1, img, true);

    // Compare outputs
    const int total_elements = 261 * 768;
    int mismatch_count = 0;

    for (int i = 0; i < total_elements; i++) {
        if (std::abs(embeddings1[i] - embeddings2[i]) > 1e-5) {
            mismatch_count++;
        }
    }

    // Should be deterministic (no dropout in inference)
    assert(mismatch_count == 0);

    clip_image_f32_free(img);
    clip_free(ctx);
}

int main() {
    test_graph_executes_successfully();
    test_deterministic_execution();
    return 0;
}
```

**Success Criteria**:
- ✅ Execution completes without errors
- ✅ Output dimensions: [768, 261]
- ✅ No NaN or Inf values
- ✅ Values in reasonable range (-100 to +100)
- ✅ Deterministic (same input → same output)

---

## Phase 5: End-to-End Validation

### Step 5.1: HuggingFace Reference Generation

**Input**:
- Test image: `tests/fixtures/dinov3/test_dog.jpg`

**Output**:
- Reference embeddings: `tests/fixtures/dinov3/reference_embeddings.npy`

**Test Case 5.1.1**: Generate HuggingFace reference

```python
# tests/generate_dinov3_reference.py
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

def generate_reference(model_name, image_path, output_path):
    """Generate reference embeddings using HuggingFace"""
    # Load model
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, device_map="cpu")
    model.eval()

    # Load image
    image = Image.open(image_path)

    # Preprocess
    inputs = processor(images=image, return_tensors="pt")

    # Inference
    with torch.inference_mode():
        outputs = model(**inputs)

    # Extract embeddings
    embeddings = outputs.last_hidden_state.numpy()  # [1, n_tokens, embed_dim]

    # Save
    np.save(output_path, embeddings)

    print(f"Generated reference embeddings:")
    print(f"  Shape: {embeddings.shape}")
    print(f"  CLS token: {embeddings[0, 0, :5]}")
    print(f"  Saved to: {output_path}")

    return embeddings

if __name__ == "__main__":
    generate_reference(
        model_name="facebook/dinov2-base",
        image_path="tests/fixtures/dinov3/test_dog.jpg",
        output_path="tests/fixtures/dinov3/reference_embeddings_base.npy"
    )
```

**Success Criteria**:
- ✅ Reference embeddings generated
- ✅ Shape: [1, n_tokens, 768]
- ✅ No NaN or Inf values

---

### Step 5.2: llama.cpp Embedding Generation

**Input**:
- GGUF model: `tests/fixtures/dinov3/dinov3_base_f32.gguf`
- Test image: `tests/fixtures/dinov3/test_dog.jpg`

**Output**:
- llama.cpp embeddings: `tests/fixtures/dinov3/llamacpp_embeddings.npy`

**Test Case 5.2.1**: Generate llama.cpp embeddings

```cpp
// tests/generate_dinov3_embeddings.cpp
#include "clip.h"
#include <cstdio>
#include <vector>

void save_embeddings_npy(const char* filename, float* data, int dim0, int dim1) {
    FILE* f = fopen(filename, "wb");

    // Write NPY header (simplified)
    // ... NPY format header ...

    // Write data
    fwrite(data, sizeof(float), dim0 * dim1, f);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        printf("Usage: %s <model.gguf> <image.jpg> <output.npy>\n", argv[0]);
        return 1;
    }

    const char* model_path = argv[1];
    const char* image_path = argv[2];
    const char* output_path = argv[3];

    // Load model
    clip_ctx * ctx = clip_model_load(model_path, 1);
    if (!ctx) {
        printf("Failed to load model\n");
        return 1;
    }

    // Load image
    clip_image_u8 * img_u8 = clip_image_u8_init();
    if (!clip_image_load_from_file(image_path, img_u8)) {
        printf("Failed to load image\n");
        return 1;
    }

    // Preprocess
    clip_image_f32 * img_f32 = clip_image_preprocess(ctx, img_u8);

    // Encode
    float * embeddings = clip_image_encode(ctx, 1, img_f32, true);

    // Get dimensions
    int n_tokens = clip_n_output_tokens(ctx, img_f32);
    int n_embd = clip_n_embd(ctx);

    printf("Generated embeddings:\n");
    printf("  Tokens: %d\n", n_tokens);
    printf("  Embed dim: %d\n", n_embd);
    printf("  CLS token: %.6f %.6f %.6f %.6f %.6f\n",
           embeddings[0], embeddings[1], embeddings[2], embeddings[3], embeddings[4]);

    // Save
    save_embeddings_npy(output_path, embeddings, n_tokens, n_embd);

    // Cleanup
    clip_image_u8_free(img_u8);
    clip_image_f32_free(img_f32);
    clip_free(ctx);

    return 0;
}
```

**Success Criteria**:
- ✅ Embeddings generated
- ✅ Shape: [n_tokens, 768]
- ✅ No NaN or Inf values

---

### Step 5.3: Numerical Validation

**Input**:
- Reference embeddings: `tests/fixtures/dinov3/reference_embeddings_base.npy`
- llama.cpp embeddings: `tests/fixtures/dinov3/llamacpp_embeddings.npy`

**Output**:
- Validation report (pass/fail)

**Test Case 5.3.1**: CLS token validation

```python
# tests/test_dinov3_validation.py
import numpy as np
import pytest

def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors"""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def test_cls_token_match():
    """Test that CLS token matches HuggingFace with high precision"""
    # Load embeddings
    ref_emb = np.load("tests/fixtures/dinov3/reference_embeddings_base.npy")  # [1, n_tokens, 768]
    cpp_emb = np.load("tests/fixtures/dinov3/llamacpp_embeddings.npy")  # [n_tokens, 768]

    # Extract CLS token (first token after storage tokens in llama.cpp output)
    # Token order in llama.cpp: [storage(4) | cls(1) | patches(...)]
    # Token order in HF: [cls(1) | patches(...) | storage(4)] or [cls(1) | storage(4) | patches(...)]
    # Need to verify HF token order first!

    cls_ref = ref_emb[0, 0, :]  # Assuming CLS is first in HF
    cls_cpp = cpp_emb[4, :]     # CLS is after 4 storage tokens in llama.cpp

    # Compute metrics
    cos_sim = cosine_similarity(cls_ref, cls_cpp)
    mse = np.mean((cls_ref - cls_cpp) ** 2)
    max_diff = np.max(np.abs(cls_ref - cls_cpp))

    print(f"\nCLS Token Validation:")
    print(f"  Cosine similarity: {cos_sim:.8f}")
    print(f"  MSE: {mse:.2e}")
    print(f"  Max difference: {max_diff:.2e}")
    print(f"  CLS ref: {cls_ref[:5]}")
    print(f"  CLS cpp: {cls_cpp[:5]}")

    # Strict validation (F32)
    assert cos_sim > 0.9999, f"CLS cosine similarity too low: {cos_sim}"
    assert mse < 1e-6, f"CLS MSE too high: {mse}"
    assert max_diff < 1e-4, f"CLS max difference too high: {max_diff}"

def test_storage_tokens_match():
    """Test that storage tokens match HuggingFace"""
    ref_emb = np.load("tests/fixtures/dinov3/reference_embeddings_base.npy")
    cpp_emb = np.load("tests/fixtures/dinov3/llamacpp_embeddings.npy")

    # Extract storage tokens (need to verify HF order)
    # Assuming HF has storage at end: [-4:, :]
    storage_ref = ref_emb[0, -4:, :]  # Last 4 tokens
    storage_cpp = cpp_emb[:4, :]      # First 4 tokens in llama.cpp

    # Validate each storage token
    for i in range(4):
        cos_sim = cosine_similarity(storage_ref[i], storage_cpp[i])
        print(f"  Storage token {i} similarity: {cos_sim:.8f}")
        assert cos_sim > 0.9999, f"Storage token {i} similarity too low: {cos_sim}"

def test_patch_tokens_match():
    """Test that patch tokens match HuggingFace (sample)"""
    ref_emb = np.load("tests/fixtures/dinov3/reference_embeddings_base.npy")
    cpp_emb = np.load("tests/fixtures/dinov3/llamacpp_embeddings.npy")

    # Extract patch tokens (after cls and storage)
    # HF: [cls(1) | patches(...) | storage(4)] → patches are [1:-4]
    # llama.cpp: [storage(4) | cls(1) | patches(...)] → patches are [5:]

    patches_ref = ref_emb[0, 1:-4, :]  # Assuming CLS first, storage last
    patches_cpp = cpp_emb[5:, :]       # Patches after storage+cls

    # Check shape matches
    assert patches_ref.shape == patches_cpp.shape, \
        f"Patch token shape mismatch: {patches_ref.shape} vs {patches_cpp.shape}"

    # Sample 20 random patches
    n_patches = patches_ref.shape[0]
    indices = np.random.choice(n_patches, min(20, n_patches), replace=False)

    similarities = []
    for idx in indices:
        cos_sim = cosine_similarity(patches_ref[idx], patches_cpp[idx])
        similarities.append(cos_sim)

    avg_sim = np.mean(similarities)
    min_sim = np.min(similarities)

    print(f"\nPatch Token Validation (n={len(indices)}):")
    print(f"  Average similarity: {avg_sim:.8f}")
    print(f"  Minimum similarity: {min_sim:.8f}")

    assert avg_sim > 0.9999, f"Average patch similarity too low: {avg_sim}"
    assert min_sim > 0.999, f"Minimum patch similarity too low: {min_sim}"

def test_full_embedding_match():
    """Test overall embedding similarity"""
    ref_emb = np.load("tests/fixtures/dinov3/reference_embeddings_base.npy")
    cpp_emb = np.load("tests/fixtures/dinov3/llamacpp_embeddings.npy")

    # Flatten embeddings (after aligning token order)
    ref_flat = ref_emb[0].flatten()
    cpp_flat = cpp_emb.flatten()

    # Compute global metrics
    cos_sim = cosine_similarity(ref_flat, cpp_flat)
    mse = np.mean((ref_flat - cpp_flat) ** 2)

    print(f"\nFull Embedding Validation:")
    print(f"  Cosine similarity: {cos_sim:.8f}")
    print(f"  MSE: {mse:.2e}")

    assert cos_sim > 0.9999, f"Full embedding similarity too low: {cos_sim}"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
```

**Success Criteria**:
- ✅ CLS token: cosine_sim > 0.9999, MSE < 1e-6, max_diff < 1e-4
- ✅ Storage tokens: cosine_sim > 0.9999 for each
- ✅ Patch tokens: avg_cosine_sim > 0.9999, min_cosine_sim > 0.999
- ✅ Full embedding: cosine_sim > 0.9999

---

### Step 5.4: Cross-Resolution Validation

**Input**:
- Test images at multiple resolutions: 224, 256, 384, 512

**Output**:
- Validation passes for all resolutions

**Test Case 5.4.1**: Multi-resolution validation

```python
# tests/test_dinov3_cross_resolution.py
import pytest
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
import subprocess

def test_cross_resolution_validation():
    """Test that DINOv3 works correctly at multiple resolutions"""
    model_name = "facebook/dinov2-base"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, device_map="cpu")
    model.eval()

    test_sizes = [224, 256, 384, 512]
    expected_tokens = [
        4 + 1 + (224//16)**2,  # 201
        4 + 1 + (256//16)**2,  # 261
        4 + 1 + (384//16)**2,  # 581
        4 + 1 + (512//16)**2,  # 1029
    ]

    for size, expected_n_tokens in zip(test_sizes, expected_tokens):
        print(f"\nTesting resolution: {size}x{size}")

        # Load and resize image
        image = Image.open("tests/fixtures/dinov3/test_dog.jpg")
        image = image.resize((size, size))
        image.save(f"tests/fixtures/dinov3/test_dog_{size}.jpg")

        # HuggingFace inference
        inputs = processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
        ref_emb = outputs.last_hidden_state.numpy()

        # llama.cpp inference
        subprocess.run([
            "./build/bin/generate_dinov3_embeddings",
            "tests/fixtures/dinov3/dinov3_base_f32.gguf",
            f"tests/fixtures/dinov3/test_dog_{size}.jpg",
            f"tests/fixtures/dinov3/llamacpp_embeddings_{size}.npy"
        ])

        cpp_emb = np.load(f"tests/fixtures/dinov3/llamacpp_embeddings_{size}.npy")

        # Validate token count
        assert ref_emb.shape[1] == expected_n_tokens, \
            f"HF token count mismatch at {size}: {ref_emb.shape[1]} vs {expected_n_tokens}"
        assert cpp_emb.shape[0] == expected_n_tokens, \
            f"llama.cpp token count mismatch at {size}: {cpp_emb.shape[0]} vs {expected_n_tokens}"

        # Validate CLS token (using proper token order)
        cls_ref = ref_emb[0, 0, :]  # Adjust if HF order differs
        cls_cpp = cpp_emb[4, :]      # After 4 storage tokens

        cos_sim = cosine_similarity(cls_ref, cls_cpp)
        print(f"  CLS similarity: {cos_sim:.8f}")

        assert cos_sim > 0.9999, \
            f"CLS similarity too low at {size}x{size}: {cos_sim}"
```

**Success Criteria**:
- ✅ Token counts correct: 201, 261, 581, 1029
- ✅ CLS similarity > 0.9999 at all resolutions
- ✅ No errors at any resolution

---

## Phase 6: Regression Testing

### Step 6.1: Ensure Existing Models Still Work

**Test Case 6.1.1**: Qwen3VL still works

```bash
# tests/test_no_regression.sh
#!/bin/bash

# Test that adding DINOv3 didn't break existing models

# Test Qwen3VL
./build/bin/llama-vision-test \
    tests/fixtures/qwen3vl/qwen3vl_base.gguf \
    tests/fixtures/qwen3vl/test_image.jpg

echo "Qwen3VL: PASS"

# Test CLIP
./build/bin/llama-vision-test \
    tests/fixtures/clip/clip_base.gguf \
    tests/fixtures/clip/test_image.jpg

echo "CLIP: PASS"
```

**Success Criteria**:
- ✅ All existing models still work
- ✅ No performance regression

---

## Test Execution Order

### Phase 1: Python Layer (Bottom-Up)
1. ✅ Test 1.1: Constants defined
2. ✅ Test 1.2: Converter registered
3. ✅ Test 1.3: Metadata written
4. ✅ Test 1.4: Tensor mapping correct
5. ✅ Test 1.5: Full conversion works

### Phase 2: C++ Loading
6. ✅ Test 2.1: Projector type registered
7. ✅ Test 2.2: Model structure extended
8. ✅ Test 2.3: Metadata loaded
9. ✅ Test 2.4: Tensors loaded

### Phase 3: C++ Graph
10. ✅ Test 3.1: Graph builder registered
11. ✅ Test 3.2: Factory creates builder
12. ✅ Test 3.3: Graph builds correctly

### Phase 4: C++ Execution
13. ✅ Test 4.1: Graph executes

### Phase 5: Validation
14. ✅ Test 5.1: HF reference generated
15. ✅ Test 5.2: llama.cpp embeddings generated
16. ✅ Test 5.3: Numerical validation passes
17. ✅ Test 5.4: Cross-resolution works

### Phase 6: Regression
18. ✅ Test 6.1: Existing models still work

---

## Continuous Integration

### CI Pipeline

```yaml
# .github/workflows/test_dinov3.yml
name: DINOv3 Tests

on: [push, pull_request]

jobs:
  test-python:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Install dependencies
        run: pip install -r requirements-test.txt
      - name: Test constants
        run: pytest tests/test_dinov3_constants.py
      - name: Test converter
        run: pytest tests/test_dinov3_converter*.py
      - name: Test full conversion
        run: pytest tests/test_dinov3_full_conversion.py

  test-cpp:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Build
        run: cmake -B build && cmake --build build
      - name: Test loading
        run: ./build/tests/test_dinov3_metadata_loading
      - name: Test execution
        run: ./build/tests/test_dinov3_graph_execution

  test-validation:
    runs-on: ubuntu-latest
    needs: [test-python, test-cpp]
    steps:
      - uses: actions/checkout@v2
      - name: Run validation
        run: pytest tests/test_dinov3_validation.py -v
```

---

## Phase 7: Error Handling Tests

### Step 7.1: Invalid GGUF File Handling

**Test Case 7.1.1**: Corrupted GGUF file

```cpp
// tests/test_dinov3_error_handling.cpp
void test_corrupted_gguf_file() {
    // Create corrupted file
    FILE* f = fopen("tests/fixtures/dinov3/corrupted.gguf", "wb");
    const char* garbage = "INVALID_GGUF_DATA";
    fwrite(garbage, 1, strlen(garbage), f);
    fclose(f);

    // Attempt to load
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/corrupted.gguf", 1);

    // Should fail gracefully
    assert(ctx == nullptr);
}
```

**Test Case 7.1.2**: Missing required tensors

```cpp
void test_missing_tensors() {
    // Load GGUF with missing storage_tokens tensor
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/incomplete.gguf", 1);

    // Should detect missing tensors during load
    assert(ctx == nullptr);
}
```

**Test Case 7.1.3**: Wrong projector type

```cpp
void test_wrong_projector_type() {
    // Load a CLIP model as if it were DINOv3
    clip_ctx * ctx = clip_model_load("tests/fixtures/clip/clip_base.gguf", 1);

    // Should successfully load but use correct projector type (CLIP, not DINOv3)
    assert(ctx != nullptr);
    assert(ctx->hparams.projector_type == PROJECTOR_TYPE_CLIP);  // Not DINOV3

    clip_free(ctx);
}
```

**Success Criteria**:
- ✅ Corrupted files return NULL, don't crash
- ✅ Missing required tensors detected during load
- ✅ Wrong projector type handled gracefully

---

### Step 7.2: Invalid Image Handling

**Test Case 7.2.1**: Invalid image file

```cpp
void test_invalid_image_file() {
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);

    clip_image_u8 * img = clip_image_u8_init();
    bool success = clip_image_load_from_file("nonexistent.jpg", img);

    assert(!success);  // Should fail gracefully
    assert(img->buf.size() == 0);  // Buffer should be empty

    clip_image_u8_free(img);
    clip_free(ctx);
}
```

**Test Case 7.2.2**: Zero-size image

```cpp
void test_zero_size_image() {
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);

    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 0;
    img->ny = 0;
    img->buf.resize(0);

    // Should handle gracefully, not crash
    float * embeddings = clip_image_encode(ctx, 1, img, true);

    assert(embeddings == nullptr || clip_n_output_tokens(ctx, img) == 0);

    clip_image_f32_free(img);
    clip_free(ctx);
}
```

**Test Case 7.2.3**: Extremely large image

```python
# tests/test_dinov3_error_handling.py
def test_extremely_large_image():
    """Test that extremely large images are handled gracefully"""
    import numpy as np
    from PIL import Image

    # Create 8K image (7680x4320)
    large_img = Image.new("RGB", (7680, 4320), color=(128, 128, 128))
    large_img.save("tests/fixtures/dinov3/test_8k.jpg")

    # Should either:
    # 1. Successfully process (after resize/crop)
    # 2. Fail with clear error message (not crash)
    # 3. Apply max resolution limit

    # Test with llama.cpp (should not crash)
    import subprocess
    result = subprocess.run([
        "./build/bin/llama-vision-test",
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        "tests/fixtures/dinov3/test_8k.jpg"
    ], capture_output=True, timeout=30)

    # Should complete (success or graceful failure)
    assert result.returncode in [0, 1]  # Not segfault
```

**Success Criteria**:
- ✅ Invalid image paths return error, don't crash
- ✅ Zero-size images handled gracefully
- ✅ Large images processed or rejected with clear error

---

### Step 7.3: Memory Allocation Failures

**Test Case 7.3.1**: OOM simulation (optional, requires special setup)

```cpp
void test_oom_handling() {
    // Attempt to load model with extremely limited memory budget
    // This is platform-specific and may require special test setup

    // Mock allocation failure by requesting unreasonably large model
    // (Would require modifying GGML to support injection of allocation failures)

    // Expected behavior:
    // - clip_model_load() should return nullptr
    // - No memory leaks
    // - Clean error message

    // NOTE: Full implementation requires GGML test hooks
}
```

**Success Criteria**:
- ✅ OOM detected, not crash
- ✅ Partial allocations cleaned up
- ✅ Clear error message returned

---

### Step 7.4: Invalid Metadata

**Test Case 7.4.1**: Missing metadata fields

```python
# tests/test_dinov3_metadata_errors.py
def test_missing_rope_theta():
    """Test that missing DINOv3 metadata is handled"""
    import gguf
    import torch

    # Create GGUF without rope_theta
    writer = gguf.GGUFWriter("tests/fixtures/dinov3/no_rope_theta.gguf", "llama")

    writer.add_clip_projector_type("dinov3")
    # Intentionally skip: writer.add_vision_rope_theta(100.0)
    writer.add_vision_rope_rescale_coords(2.0)
    writer.add_vision_num_storage_tokens(4)

    # ... write minimal tensors ...
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()

    # Test C++ loading
    import subprocess
    result = subprocess.run([
        "./build/bin/test_dinov3_metadata_loading",
        "tests/fixtures/dinov3/no_rope_theta.gguf"
    ], capture_output=True)

    # Should either:
    # 1. Use default value (theta = 10000.0)
    # 2. Detect missing required field and fail gracefully

    assert result.returncode in [0, 1]  # Not crash
```

**Success Criteria**:
- ✅ Missing optional metadata uses defaults
- ✅ Missing required metadata fails with error
- ✅ No crashes on malformed metadata

---

### Step 7.5: Thread Safety

**Test Case 7.5.1**: Concurrent encoding (if supported)

```cpp
void test_concurrent_encoding() {
    // Load model once
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 4);  // 4 threads

    // Create multiple images
    std::vector<clip_image_f32*> images;
    for (int i = 0; i < 10; i++) {
        auto img = clip_image_f32_init();
        img->nx = 256;
        img->ny = 256;
        img->buf.resize(256 * 256 * 3, 0.5f);
        images.push_back(img);
    }

    // Encode concurrently (if API supports batch encoding)
    // Note: clip_image_encode may not be thread-safe by design

    // For now: test sequential encoding doesn't have issues
    for (auto img : images) {
        float * embeddings = clip_image_encode(ctx, 1, img, true);
        assert(embeddings != nullptr);
    }

    // Cleanup
    for (auto img : images) {
        clip_image_f32_free(img);
    }
    clip_free(ctx);
}
```

**Success Criteria**:
- ✅ Sequential encoding works without issues
- ✅ No data races or memory corruption
- ✅ (If concurrent): Thread-safe or documented as single-threaded

---

## Phase 8: Performance Benchmarks

### Step 8.1: Inference Speed Benchmarks

**Test Case 8.1.1**: Single image latency

```cpp
// tests/benchmark_dinov3.cpp
void benchmark_single_image_latency() {
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 1);

    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3, 0.5f);

    // Warmup
    for (int i = 0; i < 3; i++) {
        clip_image_encode(ctx, 1, img, true);
    }

    // Benchmark
    const int n_runs = 100;
    auto start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < n_runs; i++) {
        clip_image_encode(ctx, 1, img, true);
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    double avg_latency_ms = duration.count() / (double)n_runs;

    printf("DINOv3 Single Image Latency:\n");
    printf("  Average: %.2f ms\n", avg_latency_ms);
    printf("  Throughput: %.2f images/sec\n", 1000.0 / avg_latency_ms);

    // Sanity check: should complete in reasonable time
    // Baseline (CPU, no optimization): ~100-500ms per image
    // With optimizations: ~10-50ms per image
    assert(avg_latency_ms < 5000);  // Should not take > 5 seconds per image

    clip_image_f32_free(img);
    clip_free(ctx);
}
```

**Test Case 8.1.2**: Batch throughput (if supported)

```cpp
void benchmark_batch_throughput() {
    clip_ctx * ctx = clip_model_load("tests/fixtures/dinov3/dinov3_base_f32.gguf", 4);

    const int batch_size = 8;
    std::vector<clip_image_f32*> images;

    for (int i = 0; i < batch_size; i++) {
        auto img = clip_image_f32_init();
        img->nx = 256;
        img->ny = 256;
        img->buf.resize(256 * 256 * 3, 0.5f);
        images.push_back(img);
    }

    // Warmup
    for (auto img : images) {
        clip_image_encode(ctx, 1, img, true);
    }

    // Benchmark
    const int n_runs = 20;
    auto start = std::chrono::high_resolution_clock::now();

    for (int run = 0; run < n_runs; run++) {
        for (auto img : images) {
            clip_image_encode(ctx, 1, img, true);
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    double total_images = n_runs * batch_size;
    double throughput = total_images / (duration.count() / 1000.0);

    printf("DINOv3 Batch Throughput:\n");
    printf("  Total images: %.0f\n", total_images);
    printf("  Total time: %.2f seconds\n", duration.count() / 1000.0);
    printf("  Throughput: %.2f images/sec\n", throughput);

    // Cleanup
    for (auto img : images) {
        clip_image_f32_free(img);
    }
    clip_free(ctx);
}
```

**Success Criteria**:
- ✅ Single image latency < 5 seconds (CPU baseline)
- ✅ Batch throughput measured and documented
- ✅ No performance regression vs CLIP/Qwen3VL

---

### Step 8.2: Memory Usage

**Test Case 8.2.1**: Peak memory usage

```python
# tests/test_dinov3_memory.py
import psutil
import subprocess
import os

def test_peak_memory_usage():
    """Measure peak memory usage during DINOv3 inference"""

    # Get baseline memory
    process = psutil.Process()
    baseline_mb = process.memory_info().rss / (1024 * 1024)

    # Run inference in subprocess and monitor
    result = subprocess.run([
        "./build/bin/benchmark_dinov3",
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        "tests/fixtures/dinov3/test_dog.jpg"
    ])

    # Check model file size
    model_size_mb = os.path.getsize("tests/fixtures/dinov3/dinov3_base_f32.gguf") / (1024 * 1024)

    # Expected memory usage:
    # - DINOv3-base: ~350MB model
    # - Activations: ~50-100MB
    # - Total: ~400-500MB

    print(f"Model size: {model_size_mb:.2f} MB")
    print(f"Expected memory: ~{model_size_mb * 1.5:.2f} MB")

    # Memory usage should be reasonable (< 2x model size)
    # This is a rough sanity check, not a strict requirement
```

**Success Criteria**:
- ✅ Memory usage documented
- ✅ No memory leaks (constant over time)
- ✅ Peak usage < 2x model size (reasonable overhead)

---

## Phase 9: Documentation Updates

### Step 9.1: Update README

**Required Updates**:
1. Add DINOv3 to supported models list
2. Add example usage for DINOv3
3. Document DINOv3-specific features (storage tokens, 2D RoPE)

**File**: `README.md`

```markdown
## Supported Vision Models

- **CLIP**: OpenAI's vision-language model
- **SigLIP**: Google's improved CLIP variant
- **Qwen3VL**: Qwen's vision encoder with deepstack
- **InternVL**: InternLM's vision encoder
- **DINOv3**: Meta's self-supervised vision encoder (NEW)

## DINOv3 Example

```bash
# Convert DINOv3 model from HuggingFace
python convert_hf_to_gguf.py facebook/dinov2-base

# Use with llama.cpp
./build/bin/llama-vision-encode \
    --model dinov2-base-f32.gguf \
    --image photo.jpg
```

### DINOv3 Features

- **Storage tokens**: 4 learnable tokens for global context
- **2D RoPE**: Spatial position encoding (theta=100.0)
- **Multiple resolutions**: 224x224, 256x256, 384x384, 512x512
- **Self-supervised**: No projector, pure vision encoding
```

**Success Criteria**:
- ✅ README updated with DINOv3 section
- ✅ Example usage provided
- ✅ Unique features documented

---

### Step 9.2: Update HOWTO-add-model.md

**Required Updates**:
1. Add DINOv3 as a worked example
2. Document storage token pattern
3. Document 2D RoPE implementation

**File**: `docs/development/HOWTO-add-model.md`

```markdown
## Example: Adding DINOv3

DINOv3 demonstrates several unique patterns:

### Storage Tokens

DINOv3 uses 4 learnable "storage" tokens that provide global context:

```cpp
// Load storage tokens
model.storage_tokens = get_tensor(TN_STORAGE_TOKENS);  // [768, 4]

// Concatenate at runtime
ggml_tensor * storage = ggml_reshape_2d(ctx0, model.storage_tokens, n_embd, 4);
ggml_tensor * cls = ggml_reshape_2d(ctx0, model.class_embedding, n_embd, 1);
ggml_tensor * patches = /* from patch embedding */;

// Order: [storage(4) | cls(1) | patches(n)]
ggml_tensor * inp = ggml_concat(ctx0, storage, cls, patches, /*dim=*/1);
```

### 2D RoPE

DINOv3 uses 2D RoPE with special parameters:

```cpp
// Create 2D position grid
ggml_tensor * positions = create_2d_rope_positions(ctx0, h, w, rescale_factor=2.0);

// Apply RoPE with theta=100.0
Qcur = ggml_rope_custom(ctx0, Qcur, positions, d_head/2,
                        /*rope_type=*/GGML_ROPE_TYPE_VISION,
                        /*n_ctx=*/0, /*freq_base=*/100.0, ...);
```

See `tools/mtmd/models/dinov3.cpp` for complete implementation.
```

**Success Criteria**:
- ✅ HOWTO guide updated with DINOv3 example
- ✅ Unique patterns documented
- ✅ Code examples provided

---

### Step 9.3: Update convert_hf_to_gguf.py Documentation

**Required Updates**:
1. Add docstrings to `Dinov3VisionModel` class
2. Document tensor transformations
3. Add usage examples

**File**: `convert_hf_to_gguf.py`

```python
@ModelBase.register("Dinov2Model")
class Dinov3VisionModel(MmprojModel):
    """
    Converter for Meta's DINOv3 self-supervised vision encoder.

    DINOv3 is a Vision Transformer trained with self-supervised learning,
    producing high-quality image embeddings without any text supervision.

    Key features:
    - 4 storage tokens (register tokens) for global context
    - 2D RoPE position encoding (theta=100.0, rescale=2.0)
    - LayerScale per-layer scaling
    - FFN activation: GELU (S/B/L) or SwiGLU (H+/7B)
    - No learned position embeddings
    - Standalone encoder (no projector)

    Supported variants:
    - dinov2-small: 384 embedding dim
    - dinov2-base: 768 embedding dim
    - dinov2-large: 1024 embedding dim
    - dinov2-huge: 1280 embedding dim (SwiGLU)
    - dinov2-giant: 4096 embedding dim (SwiGLU)

    Example usage:
        python convert_hf_to_gguf.py facebook/dinov2-base

    Output:
        dinov2-base-f32.gguf
    """

    # ... implementation ...
```

**Success Criteria**:
- ✅ Class docstring added
- ✅ Method docstrings added
- ✅ Usage examples in comments

---

## Summary

This TDD plan provides:
- **Clear inputs/outputs** for each step
- **Testable assertions** at each layer
- **Incremental validation** (test as you build)
- **Regression protection** (ensure existing models work)
- **Numerical validation** (match HuggingFace with high precision)
- **Error handling** (graceful failure, no crashes)
- **Performance benchmarks** (latency, throughput, memory)
- **Documentation updates** (README, guides, code comments)

**Total Test Cases**: 30+ test cases covering all phases

**Success Criteria**: All tests pass with strict thresholds (cosine_sim > 0.9999)
