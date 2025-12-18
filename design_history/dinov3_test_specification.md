# DINOv3 Implementation - Test Specification Document

## Document Information

**Version**: 1.0
**Date**: 2025-12-18
**Status**: Draft
**Test Framework**: pytest (Python), CTest (C++)

## Related Documents

- [Implementation Plan with Explanations](dinov3_plan_explanation.md) - Step-by-step implementation guide with Qwen3VL comparisons
- [Test-Driven Development Plan](dinov3_tdd_test_plan.md) - High-level TDD approach with 6 phases
- [Qwen3VL Implementation Study](qwen3vl_implementation_study.md) - Generic workflow guide for vision encoders
- [Design History README](README.md) - Quick start guide and document overview

---

## Overview

This document provides complete specifications for all tests in the DINOv3 implementation. Each test specification includes:

- **Test ID**: Unique identifier
- **Purpose**: What the test validates
- **Input Specification**: Exact input requirements
- **Expected Output**: Detailed output specification
- **Success Criteria**: Pass/fail thresholds
- **Dependencies**: Prerequisites for running the test
- **Test Data**: Required fixtures and files

---

## Test Infrastructure Requirements

### Required Python Packages
```
torch >= 2.0.0
transformers >= 4.35.0
pillow >= 10.0.0
numpy >= 1.24.0
pytest >= 7.4.0
gguf (from llama.cpp)
```

### Required Test Fixtures

#### Directory Structure
```
tests/fixtures/dinov3/
├── hf_checkpoint/              # HuggingFace checkpoint
│   ├── config.json
│   ├── model.safetensors
│   └── preprocessor_config.json
├── test_images/
│   ├── dog.jpg                 # Primary test image
│   ├── cat.jpg                 # Secondary test image
│   └── multi_size/             # Different resolutions
│       ├── 224x224.jpg
│       ├── 256x256.jpg
│       ├── 384x384.jpg
│       └── 512x512.jpg
├── reference_outputs/          # HuggingFace reference outputs
│   ├── base_dog_embeddings.npy
│   ├── base_cat_embeddings.npy
│   └── multi_size/
│       ├── 224_embeddings.npy
│       ├── 256_embeddings.npy
│       ├── 384_embeddings.npy
│       └── 512_embeddings.npy
└── test_config.json            # Test configuration
```

#### Test Configuration File (`test_config.json`)
```json
{
  "model_variant": "base",
  "model_name": "facebook/dinov2-base",
  "test_image_size": 256,
  "patch_size": 16,
  "hidden_size": 768,
  "num_layers": 12,
  "num_heads": 12,
  "expected_token_counts": {
    "224": 201,
    "256": 261,
    "384": 581,
    "512": 1029
  },
  "validation_thresholds": {
    "cosine_similarity_min": 0.9999,
    "mse_max": 1e-6,
    "max_diff_max": 1e-4
  }
}
```

---

# Phase 1: Python Layer Tests

## Test Suite 1.1: GGUF Constants

### Test 1.1.1: VisionProjectorType Registration

**Test ID**: `TEST_CONST_001`
**File**: `tests/test_dinov3_constants.py::test_dinov3_projector_type_exists`

**Purpose**: Verify DINOv3 projector type is registered in GGUF constants

**Input Specification**:
- None (imports only)

**Expected Output**:
- `gguf.constants.VisionProjectorType.DINOV3` exists
- Value equals string `"dinov3"`

**Success Criteria**:
```python
assert hasattr(gguf.constants.VisionProjectorType, 'DINOV3')
assert gguf.constants.VisionProjectorType.DINOV3 == "dinov3"
```

**Dependencies**:
- `gguf-py/gguf/constants.py` modified

**Test Data**: None required

---

### Test 1.1.2: Metadata Keys Definition

**Test ID**: `TEST_CONST_002`
**File**: `tests/test_dinov3_constants.py::test_dinov3_metadata_keys_exist`

**Purpose**: Verify DINOv3-specific metadata keys are defined

**Input Specification**:
- None (imports only)

**Expected Output**:
All three keys defined:
- `gguf.constants.Keys.ClipVision.ROPE_THETA`
- `gguf.constants.Keys.ClipVision.ROPE_RESCALE_COORDS`
- `gguf.constants.Keys.ClipVision.NUM_STORAGE_TOKENS`

**Success Criteria**:
```python
# Keys exist
assert hasattr(gguf.constants.Keys.ClipVision, 'ROPE_THETA')
assert hasattr(gguf.constants.Keys.ClipVision, 'ROPE_RESCALE_COORDS')
assert hasattr(gguf.constants.Keys.ClipVision, 'NUM_STORAGE_TOKENS')

# Key values correct
assert Keys.ClipVision.ROPE_THETA == "clip.vision.rope_theta"
assert Keys.ClipVision.ROPE_RESCALE_COORDS == "clip.vision.rope_rescale_coords"
assert Keys.ClipVision.NUM_STORAGE_TOKENS == "clip.vision.num_storage_tokens"
```

**Dependencies**:
- `gguf-py/gguf/constants.py` modified

**Test Data**: None required

---

### Test 1.1.3: GGUFWriter Helper Methods

**Test ID**: `TEST_CONST_003`
**File**: `tests/test_dinov3_constants.py::test_gguf_writer_methods_exist`

**Purpose**: Verify helper methods for writing DINOv3 metadata exist

**Input Specification**:
- Temporary GGUF file path
- Mock model architecture

**Expected Output**:
- Methods exist and are callable
- Methods write correct data types

**Success Criteria**:
```python
writer = gguf.GGUFWriter("test.gguf", "test")

# Methods exist
assert hasattr(writer, 'add_vision_rope_theta')
assert hasattr(writer, 'add_vision_rope_rescale_coords')
assert hasattr(writer, 'add_vision_num_storage_tokens')

# Methods callable with correct types
writer.add_vision_rope_theta(100.0)  # float
writer.add_vision_rope_rescale_coords(2.0)  # float
writer.add_vision_num_storage_tokens(4)  # int
```

**Dependencies**:
- `gguf-py/gguf/gguf_writer.py` modified
- TEST_CONST_002 passed

**Test Data**: None required

---

## Test Suite 1.2: Converter Registration

### Test 1.2.1: Model Class Registration

**Test ID**: `TEST_CONV_001`
**File**: `tests/test_dinov3_converter.py::test_dinov3_model_registered`

**Purpose**: Verify Dinov3VisionModel is registered with ModelBase

**Input Specification**:
- None (imports only)

**Expected Output**:
- "Dinov2Model" key exists in ModelBase._model_classes
- Maps to Dinov3VisionModel class

**Success Criteria**:
```python
from convert_hf_to_gguf import ModelBase, Dinov3VisionModel

assert "Dinov2Model" in ModelBase._model_classes
assert ModelBase._model_classes["Dinov2Model"] == Dinov3VisionModel
```

**Dependencies**:
- `convert_hf_to_gguf.py` modified with Dinov3VisionModel class

**Test Data**: None required

---

### Test 1.2.2: Converter Instantiation

**Test ID**: `TEST_CONV_002`
**File**: `tests/test_dinov3_converter.py::test_dinov3_model_instantiation`

**Purpose**: Verify converter can be instantiated with HF config

**Input Specification**:
- HuggingFace checkpoint: `tests/fixtures/dinov3/hf_checkpoint/`
- Contains:
  - `config.json` with DINOv2 configuration
  - `model.safetensors` with weights

**Expected Output**:
- Converter instance created successfully
- `model_arch` set to `gguf.MODEL_ARCH.CLIP`
- `model_variant` detected correctly

**Success Criteria**:
```python
from pathlib import Path
from convert_hf_to_gguf import Dinov3VisionModel
import gguf

converter = Dinov3VisionModel(
    dir_model=Path("tests/fixtures/dinov3/hf_checkpoint/"),
    ftype=gguf.GGMLQuantizationType.F32,
    fname_out="test_output.gguf",
    is_big_endian=False,
)

assert converter is not None
assert converter.model_arch == gguf.MODEL_ARCH.CLIP
assert converter.model_variant in ["small", "base", "large", "huge_plus", "giant"]
```

**Dependencies**:
- TEST_CONV_001 passed
- HuggingFace checkpoint downloaded

**Test Data**:
- `tests/fixtures/dinov3/hf_checkpoint/` (DINOv2-base)

---

### Test 1.2.3: Variant Detection

**Test ID**: `TEST_CONV_003`
**File**: `tests/test_dinov3_converter.py::test_dinov3_variant_detection`

**Purpose**: Verify correct variant detection from hidden_size

**Input Specification**:
Mock configs with different hidden_size values:
- 384 → "small"
- 768 → "base"
- 1024 → "large"
- 1280 → "huge_plus"
- 4096 → "giant"

**Expected Output**:
Correct variant string for each hidden_size

**Success Criteria**:
```python
test_cases = [
    (384, "small"),
    (768, "base"),
    (1024, "large"),
    (1280, "huge_plus"),
    (4096, "giant"),
]

for hidden_size, expected_variant in test_cases:
    # Create mock config with specific hidden_size
    mock_hparams = {"hidden_size": hidden_size, "num_heads": 12, "depth": 12}
    # ... instantiate converter with mock config ...
    assert converter.model_variant == expected_variant
```

**Dependencies**:
- TEST_CONV_002 passed

**Test Data**: Mock configurations (generated in test)

---

## Test Suite 1.3: Metadata Writing

### Test 1.3.1: GGUF Metadata Correctness

**Test ID**: `TEST_META_001`
**File**: `tests/test_dinov3_metadata.py::test_dinov3_metadata_written`

**Purpose**: Verify all DINOv3 metadata is written correctly to GGUF

**Input Specification**:
- Converter instance (from TEST_CONV_002)
- Temporary output path

**Expected Output**:
GGUF file with metadata:
- `clip.projector_type` = "dinov3"
- `clip.vision.rope_theta` = 100.0 (±1e-6)
- `clip.vision.rope_rescale_coords` = 2.0 (±1e-6)
- `clip.vision.num_storage_tokens` = 4
- `clip.vision.image_size` = 256
- `clip.vision.patch_size` = 16

**Success Criteria**:
```python
import gguf

# Run conversion
converter.write()

# Read GGUF metadata
reader = gguf.GGUFReader(output_path)
metadata = {field.name: field.parts[0] for field in reader.fields}

# Validate projector type
assert metadata["clip.projector_type"].decode() == "dinov3"

# Validate RoPE configuration
assert abs(metadata["clip.vision.rope_theta"] - 100.0) < 1e-6
assert abs(metadata["clip.vision.rope_rescale_coords"] - 2.0) < 1e-6

# Validate storage tokens
assert metadata["clip.vision.num_storage_tokens"] == 4

# Validate standard metadata
assert metadata["clip.vision.image_size"] == 256
assert metadata["clip.vision.patch_size"] == 16
```

**Dependencies**:
- TEST_CONV_002 passed
- All Phase 1.1 tests passed

**Test Data**:
- `tests/fixtures/dinov3/hf_checkpoint/`

---

### Test 1.3.2: FFN Activation by Variant

**Test ID**: `TEST_META_002`
**File**: `tests/test_dinov3_metadata.py::test_dinov3_ffn_activation_by_variant`

**Purpose**: Verify FFN activation type is set correctly based on variant

**Input Specification**:
Test cases for each variant:
- small/base/large → `use_gelu=True`, `use_silu=False`
- huge_plus/giant → `use_gelu=False`, `use_silu=True`

**Expected Output**:
GGUF metadata with correct activation flags

**Success Criteria**:
```python
test_cases = [
    ("small", True, False),   # GELU
    ("base", True, False),    # GELU
    ("large", True, False),   # GELU
    ("huge_plus", False, True),  # SwiGLU
    ("giant", False, True),   # SwiGLU
]

for variant, expect_gelu, expect_silu in test_cases:
    # Create GGUF with specific variant checkpoint
    # ...
    reader = gguf.GGUFReader(output_path)
    metadata = {field.name: field.parts[0] for field in reader.fields}

    assert metadata["clip.vision.use_gelu"] == expect_gelu
    assert metadata.get("clip.vision.use_silu", False) == expect_silu
```

**Dependencies**:
- TEST_META_001 passed
- Checkpoints for all variants (or mock configs)

**Test Data**:
- Multiple variant checkpoints OR mock configs

---

## Test Suite 1.4: Tensor Name Mapping

### Test 1.4.1: CLS Token Transformation

**Test ID**: `TEST_TENSOR_001`
**File**: `tests/test_dinov3_tensors.py::test_cls_token_mapping`

**Purpose**: Verify CLS token name and shape transformation

**Input Specification**:
- HF tensor name: `"cls_token"`
- HF tensor shape: `[1, 1, 768]`
- HF tensor data: `torch.randn(1, 1, 768)`

**Expected Output**:
- GGUF tensor name: `"v.class_embd"`
- GGUF tensor shape: `[768, 1]`
- Data correctly transposed

**Success Criteria**:
```python
import torch
from convert_hf_to_gguf import Dinov3VisionModel

# Input
name_hf = "cls_token"
data_hf = torch.randn(1, 1, 768)

# Transform
converter = create_test_converter()  # Helper function
results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

# Validate
assert len(results) == 1
name_gguf, data_gguf = results[0]

assert name_gguf == "v.class_embd"
assert data_gguf.shape == (768, 1)
assert torch.allclose(data_gguf, data_hf.squeeze(0).transpose(0, 1))
```

**Dependencies**:
- TEST_CONV_002 passed

**Test Data**: Generated in test (random tensors)

---

### Test 1.4.2: Storage Tokens Transformation

**Test ID**: `TEST_TENSOR_002`
**File**: `tests/test_dinov3_tensors.py::test_storage_tokens_mapping`

**Purpose**: Verify storage tokens name and shape transformation

**Input Specification**:
- HF tensor name: `"register_tokens"`
- HF tensor shape: `[1, 4, 768]`
- HF tensor data: `torch.randn(1, 4, 768)`

**Expected Output**:
- GGUF tensor name: `"v.storage_tokens"`
- GGUF tensor shape: `[768, 4]`
- Data correctly transposed

**Success Criteria**:
```python
# Input
name_hf = "register_tokens"
data_hf = torch.randn(1, 4, 768)

# Transform
results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

# Validate
assert len(results) == 1
name_gguf, data_gguf = results[0]

assert name_gguf == "v.storage_tokens"
assert data_gguf.shape == (768, 4)
assert torch.allclose(data_gguf, data_hf.squeeze(0).transpose(0, 1))
```

**Dependencies**:
- TEST_TENSOR_001 passed

**Test Data**: Generated in test

---

### Test 1.4.3: QKV Splitting

**Test ID**: `TEST_TENSOR_003`
**File**: `tests/test_dinov3_tensors.py::test_qkv_splitting`

**Purpose**: Verify fused QKV tensor is split into Q, K, V

**Input Specification**:
- HF tensor name: `"blocks.0.attn.qkv.weight"`
- HF tensor shape: `[2304, 768]` (3 * 768 = 2304)
- HF tensor data: `torch.randn(2304, 768)`

**Expected Output**:
Three separate tensors:
- `"v.blk.0.attn_q.weight"` shape `[768, 768]`
- `"v.blk.0.attn_k.weight"` shape `[768, 768]`
- `"v.blk.0.attn_v.weight"` shape `[768, 768]`

**Success Criteria**:
```python
# Input
name_hf = "blocks.0.attn.qkv.weight"
embed_dim = 768
data_hf = torch.randn(embed_dim * 3, embed_dim)

# Transform
results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

# Validate
assert len(results) == 3

# Q tensor
name_q, data_q = results[0]
assert "attn_q" in name_q
assert data_q.shape == (embed_dim, embed_dim)
assert torch.allclose(data_q, data_hf[:embed_dim])

# K tensor
name_k, data_k = results[1]
assert "attn_k" in name_k
assert data_k.shape == (embed_dim, embed_dim)
assert torch.allclose(data_k, data_hf[embed_dim:embed_dim*2])

# V tensor
name_v, data_v = results[2]
assert "attn_v" in name_v
assert data_v.shape == (embed_dim, embed_dim)
assert torch.allclose(data_v, data_hf[embed_dim*2:])
```

**Dependencies**:
- TEST_TENSOR_001 passed

**Test Data**: Generated in test

---

### Test 1.4.4: LayerScale Renaming

**Test ID**: `TEST_TENSOR_004`
**File**: `tests/test_dinov3_tensors.py::test_layerscale_mapping`

**Purpose**: Verify LayerScale gamma → weight renaming

**Input Specification**:
- HF tensor name: `"blocks.0.ls1.gamma"`
- HF tensor shape: `[768]`
- HF tensor data: `torch.ones(768) * 1e-5`

**Expected Output**:
- GGUF tensor name: `"v.blk.0.ls1.weight"`
- Shape unchanged: `[768]`
- Data unchanged

**Success Criteria**:
```python
# Input
name_hf = "blocks.0.ls1.gamma"
data_hf = torch.ones(768) * 1e-5

# Transform
results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

# Validate
assert len(results) == 1
name_gguf, data_gguf = results[0]

assert "ls1.weight" in name_gguf
assert "gamma" not in name_gguf
assert torch.allclose(data_gguf, data_hf)
```

**Dependencies**:
- TEST_TENSOR_001 passed

**Test Data**: Generated in test

---

### Test 1.4.5: Patch Embedding Mapping

**Test ID**: `TEST_TENSOR_005`
**File**: `tests/test_dinov3_tensors.py::test_patch_embed_mapping`

**Purpose**: Verify patch embedding Conv2D mapping

**Input Specification**:
- HF tensor name: `"patch_embed.proj.weight"`
- HF tensor shape: `[768, 3, 16, 16]` (out_channels, in_channels, kh, kw)
- HF tensor data: `torch.randn(768, 3, 16, 16)`

**Expected Output**:
- GGUF tensor name: `"v.patch_embd.weight"`
- Shape unchanged: `[768, 3, 16, 16]`

**Success Criteria**:
```python
# Input
name_hf = "patch_embed.proj.weight"
data_hf = torch.randn(768, 3, 16, 16)

# Transform
results = list(converter.modify_tensors(data_hf, name_hf, bid=None))

# Validate
assert len(results) == 1
name_gguf, data_gguf = results[0]

assert name_gguf == "v.patch_embd.weight"
assert data_gguf.shape == data_hf.shape
```

**Dependencies**:
- TEST_TENSOR_001 passed

**Test Data**: Generated in test

---

## Test Suite 1.5: Full Conversion Pipeline

### Test 1.5.1: Conversion Completes Successfully

**Test ID**: `TEST_FULL_001`
**File**: `tests/test_dinov3_conversion.py::test_full_conversion_runs`

**Purpose**: Verify end-to-end conversion completes without errors

**Input Specification**:
- HuggingFace checkpoint: `tests/fixtures/dinov3/hf_checkpoint/`
- Output path: `tests/fixtures/dinov3/dinov3_base_f32.gguf`
- Quantization: F32

**Expected Output**:
- Conversion completes with return code 0
- GGUF file created at specified path
- No errors in stderr

**Success Criteria**:
```python
import subprocess
from pathlib import Path

cmd = [
    "python", "convert_hf_to_gguf.py",
    "tests/fixtures/dinov3/hf_checkpoint/",
    "--outfile", "tests/fixtures/dinov3/dinov3_base_f32.gguf",
    "--outtype", "f32",
]

result = subprocess.run(cmd, capture_output=True, text=True)

assert result.returncode == 0, f"Conversion failed: {result.stderr}"
assert Path("tests/fixtures/dinov3/dinov3_base_f32.gguf").exists()
assert Path("tests/fixtures/dinov3/dinov3_base_f32.gguf").stat().st_size > 0
```

**Dependencies**:
- All Phase 1.1-1.4 tests passed
- HuggingFace checkpoint available

**Test Data**:
- `tests/fixtures/dinov3/hf_checkpoint/` (DINOv2-base full checkpoint)

---

### Test 1.5.2: GGUF File Structure Validation

**Test ID**: `TEST_FULL_002`
**File**: `tests/test_dinov3_conversion.py::test_gguf_file_structure`

**Purpose**: Verify GGUF file has expected structure and tensor count

**Input Specification**:
- GGUF file: `tests/fixtures/dinov3/dinov3_base_f32.gguf`

**Expected Output**:
- Metadata count: > 20 fields
- Tensor count: ~219 tensors for ViT-B/16
- Specific tensors present:
  - `v.class_embd`
  - `v.storage_tokens`
  - `v.patch_embd.weight`
  - `v.blk.0.attn_q.weight`
  - `v.blk.11.attn_v.bias`

**Tensor Count Calculation**:
```
ViT-B/16 (12 layers):
- Global: 3 tensors (patch_embd, class_embd, storage_tokens)
- Per layer: 18 tensors
  - Attention: q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b = 8
  - Norm: ln1_w, ln1_b, ln2_w, ln2_b = 4
  - FFN: up_w, up_b, down_w, down_b = 4
  - LayerScale: ls1_w, ls2_w = 2
- Total: 3 + 12*18 = 219 tensors
```

**Success Criteria**:
```python
import gguf

reader = gguf.GGUFReader("tests/fixtures/dinov3/dinov3_base_f32.gguf")

# Metadata count
assert len(reader.fields) > 20

# Tensor count
tensor_names = list(reader.tensors.keys())
assert len(tensor_names) >= 200, f"Expected ~219 tensors, got {len(tensor_names)}"
assert len(tensor_names) <= 250

# Specific tensors exist
required_tensors = [
    "v.class_embd",
    "v.storage_tokens",
    "v.patch_embd.weight",
    "v.blk.0.attn_q.weight",
    "v.blk.11.attn_v.bias",
]
for tensor_name in required_tensors:
    assert tensor_name in tensor_names, f"Missing tensor: {tensor_name}"

# Tensor shapes
tensors = {name: reader.tensors[name] for name in tensor_names}
assert tensors["v.class_embd"].shape == (768, 1)
assert tensors["v.storage_tokens"].shape == (768, 4)
assert tensors["v.patch_embd.weight"].shape == (768, 3, 16, 16)
assert tensors["v.blk.0.attn_q.weight"].shape == (768, 768)
```

**Dependencies**:
- TEST_FULL_001 passed

**Test Data**:
- GGUF file from TEST_FULL_001

---

### Test 1.5.3: No Missing Tensors

**Test ID**: `TEST_FULL_003`
**File**: `tests/test_dinov3_conversion.py::test_no_missing_tensors`

**Purpose**: Verify all important HF tensors are present in GGUF

**Input Specification**:
- HuggingFace model loaded from checkpoint
- GGUF file from conversion

**Expected Output**:
All critical HF tensors mapped to GGUF equivalents

**Success Criteria**:
```python
import torch
from transformers import AutoModel
import gguf

# Load HF model
hf_model = AutoModel.from_pretrained("tests/fixtures/dinov3/hf_checkpoint/")
hf_state_dict = hf_model.state_dict()

# Load GGUF
reader = gguf.GGUFReader("tests/fixtures/dinov3/dinov3_base_f32.gguf")
gguf_tensor_names = set(reader.tensors.keys())

# Critical tensors mapping
critical_mappings = {
    "cls_token": "v.class_embd",
    "register_tokens": "v.storage_tokens",
    "patch_embed.proj.weight": "v.patch_embd.weight",
    "blocks.0.norm1.weight": "v.blk.0.ln_1.weight",
    "blocks.0.attn.qkv.weight": ["v.blk.0.attn_q.weight",
                                  "v.blk.0.attn_k.weight",
                                  "v.blk.0.attn_v.weight"],
    "blocks.11.norm2.bias": "v.blk.11.ln_2.bias",
}

for hf_name, gguf_name in critical_mappings.items():
    if isinstance(gguf_name, list):
        # QKV split case
        for name in gguf_name:
            assert name in gguf_tensor_names, f"Missing split tensor: {name}"
    else:
        assert gguf_name in gguf_tensor_names, f"Missing tensor: {gguf_name} (from HF: {hf_name})"
```

**Dependencies**:
- TEST_FULL_002 passed

**Test Data**:
- HF checkpoint and GGUF file

---

# Phase 2: C++ Loading Tests

## Test Suite 2.1: Projector Type Registration

### Test 2.1.1: Enum Value Exists

**Test ID**: `TEST_CPP_ENUM_001`
**File**: `tests/test_dinov3_cpp_enum.cpp`

**Purpose**: Verify PROJECTOR_TYPE_DINOV3 enum value exists and compiles

**Input Specification**:
- C++ header: `tools/mtmd/clip-impl.h`

**Expected Output**:
- Code compiles without errors
- Enum value accessible
- String mapping correct

**Success Criteria**:
```cpp
#include "clip-impl.h"
#include <cassert>
#include <string>

void test_dinov3_projector_type_exists() {
    // Enum value exists
    projector_type type = PROJECTOR_TYPE_DINOV3;
    assert(type != PROJECTOR_TYPE_UNKNOWN);

    // String mapping exists
    std::string name = PROJECTOR_TYPE_NAMES[PROJECTOR_TYPE_DINOV3];
    assert(name == "dinov3");

    // Ordering correct (DINOV3 before UNKNOWN)
    assert(PROJECTOR_TYPE_DINOV3 < PROJECTOR_TYPE_UNKNOWN);
}

int main() {
    test_dinov3_projector_type_exists();
    return 0;
}
```

**Dependencies**:
- `tools/mtmd/clip-impl.h` modified

**Test Data**: None required

**Build Command**:
```bash
g++ -I tools/mtmd tests/test_dinov3_cpp_enum.cpp -o test_enum
./test_enum
```

---

## Test Suite 2.2: Model Structure Extension

### Test 2.2.1: Storage Tokens Field

**Test ID**: `TEST_CPP_STRUCT_001`
**File**: `tests/test_dinov3_cpp_struct.cpp`

**Purpose**: Verify clip_model struct has storage_tokens field

**Input Specification**:
- C++ header: `tools/mtmd/clip-model.h`

**Expected Output**:
- Code compiles
- Field accessible
- Can assign tensor pointer

**Success Criteria**:
```cpp
#include "clip-model.h"
#include <cassert>

void test_storage_tokens_field_exists() {
    clip_model model;

    // Field exists and initialized to nullptr
    assert(model.storage_tokens == nullptr);

    // Can assign tensor pointer
    ggml_tensor dummy_tensor;
    model.storage_tokens = &dummy_tensor;
    assert(model.storage_tokens == &dummy_tensor);
}

int main() {
    test_storage_tokens_field_exists();
    return 0;
}
```

**Dependencies**:
- `tools/mtmd/clip-model.h` modified

**Test Data**: None required

---

## Test Suite 2.3: GGUF Metadata Loading

### Test 2.3.1: Hyperparameter Loading

**Test ID**: `TEST_CPP_LOAD_001`
**File**: `tests/test_dinov3_cpp_loading.cpp`

**Purpose**: Verify GGUF metadata loads correctly into clip_ctx

**Input Specification**:
- GGUF file: `tests/fixtures/dinov3/dinov3_base_f32.gguf`

**Expected Output**:
- Model loads without errors
- Projector type detected correctly
- All hyperparameters set correctly

**Success Criteria**:
```cpp
#include "clip.h"
#include <cassert>
#include <cmath>

void test_load_dinov3_metadata() {
    // Load GGUF file
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1  // verbosity
    );
    assert(ctx != nullptr);

    // Projector type
    assert(ctx->proj_type() == PROJECTOR_TYPE_DINOV3);

    // Hyperparameters
    const auto & hparams = ctx->model.hparams;

    // Image dimensions
    assert(hparams.image_size == 256);
    assert(hparams.patch_size == 16);

    // RoPE configuration
    assert(std::abs(hparams.rope_theta - 100.0f) < 1e-5);

    // Model architecture
    assert(hparams.n_embd == 768);   // ViT-B
    assert(hparams.n_layer == 12);
    assert(hparams.n_head == 12);

    // FFN configuration
    assert(hparams.ffn_op == FFN_GELU);  // Base model uses GELU

    // No spatial merging
    assert(hparams.n_merge == 0);

    clip_free(ctx);
}

int main() {
    test_load_dinov3_metadata();
    return 0;
}
```

**Dependencies**:
- TEST_FULL_001 passed (GGUF file exists)
- C++ loading code implemented

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

**Build Command**:
```bash
cmake --build build --target test_dinov3_cpp_loading
./build/tests/test_dinov3_cpp_loading
```

---

### Test 2.3.2: Variant-Specific Settings

**Test ID**: `TEST_CPP_LOAD_002`
**File**: `tests/test_dinov3_cpp_loading.cpp`

**Purpose**: Verify FFN operation type is correct for different variants

**Input Specification**:
- GGUF files for different variants (if available):
  - `dinov3_base_f32.gguf` → FFN_GELU
  - `dinov3_huge_f32.gguf` → FFN_SILU

**Expected Output**:
- Base model: FFN_GELU
- Huge+ model: FFN_SILU

**Success Criteria**:
```cpp
void test_load_dinov3_huge_metadata() {
    // Test with huge+ model (should use SwiGLU)
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_huge_f32.gguf",
        1
    );
    assert(ctx != nullptr);

    const auto & hparams = ctx->model.hparams;
    assert(hparams.n_embd == 1280);  // ViT-H+
    assert(hparams.ffn_op == FFN_SILU);  // Huge+ uses SwiGLU

    clip_free(ctx);
}
```

**Dependencies**:
- TEST_CPP_LOAD_001 passed
- Huge+ variant GGUF file (optional)

**Test Data**:
- `tests/fixtures/dinov3/dinov3_huge_f32.gguf` (optional)

---

## Test Suite 2.4: Tensor Loading

### Test 2.4.1: Global Tensors Loaded

**Test ID**: `TEST_CPP_TENSOR_001`
**File**: `tests/test_dinov3_cpp_tensors.cpp`

**Purpose**: Verify global tensors (CLS, storage, patch_embd) load correctly

**Input Specification**:
- GGUF file: `tests/fixtures/dinov3/dinov3_base_f32.gguf`

**Expected Output**:
- All global tensors non-null
- Correct shapes

**Success Criteria**:
```cpp
#include "clip.h"
#include <cassert>

void test_global_tensors_loaded() {
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1
    );
    assert(ctx != nullptr);

    const auto & model = ctx->model;

    // CLS token
    assert(model.class_embedding != nullptr);
    assert(model.class_embedding->ne[0] == 768);  // embed_dim
    assert(model.class_embedding->ne[1] == 1);    // 1 token

    // Storage tokens
    assert(model.storage_tokens != nullptr);
    assert(model.storage_tokens->ne[0] == 768);  // embed_dim
    assert(model.storage_tokens->ne[1] == 4);    // 4 tokens

    // Patch embeddings
    assert(model.patch_embeddings != nullptr);
    assert(model.patch_embeddings->ne[0] == 16);  // kernel_h
    assert(model.patch_embeddings->ne[1] == 16);  // kernel_w
    assert(model.patch_embeddings->ne[2] == 3);   // in_channels (RGB)
    assert(model.patch_embeddings->ne[3] == 768); // out_channels

    // Position embeddings NOT loaded (DINOv3 uses RoPE)
    assert(model.position_embeddings == nullptr);

    clip_free(ctx);
}

int main() {
    test_global_tensors_loaded();
    return 0;
}
```

**Dependencies**:
- TEST_CPP_LOAD_001 passed

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

---

### Test 2.4.2: Layer Tensors Loaded

**Test ID**: `TEST_CPP_TENSOR_002`
**File**: `tests/test_dinov3_cpp_tensors.cpp`

**Purpose**: Verify all layer tensors load correctly

**Input Specification**:
- GGUF file with 12 layers

**Expected Output**:
- 12 layers loaded
- All layer tensors non-null and correct shapes

**Success Criteria**:
```cpp
void test_layer_tensors_loaded() {
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1
    );
    assert(ctx != nullptr);

    const auto & model = ctx->model;
    const int n_layer = 12;

    // All layers loaded
    assert(model.layers.size() == n_layer);

    // Test first layer
    const auto & layer0 = model.layers[0];

    // Attention tensors (Q, K, V separate)
    assert(layer0.q_w != nullptr);
    assert(layer0.q_b != nullptr);
    assert(layer0.k_w != nullptr);
    assert(layer0.k_b != nullptr);
    assert(layer0.v_w != nullptr);
    assert(layer0.v_b != nullptr);
    assert(layer0.o_w != nullptr);
    assert(layer0.o_b != nullptr);

    // Attention tensor shapes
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

    // LayerScale tensors (optional, may be null)
    // For base model, should exist
    assert(layer0.ls_1_w != nullptr);
    assert(layer0.ls_2_w != nullptr);

    // Test last layer
    const auto & layer11 = model.layers[11];
    assert(layer11.q_w != nullptr);
    assert(layer11.o_b != nullptr);

    clip_free(ctx);
}
```

**Dependencies**:
- TEST_CPP_TENSOR_001 passed

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

---

### Test 2.4.3: No Projector Tensors

**Test ID**: `TEST_CPP_TENSOR_003`
**File**: `tests/test_dinov3_cpp_tensors.cpp`

**Purpose**: Verify DINOv3 doesn't load projector tensors (standalone encoder)

**Input Specification**:
- GGUF file: `tests/fixtures/dinov3/dinov3_base_f32.gguf`

**Expected Output**:
- Projector tensors are nullptr

**Success Criteria**:
```cpp
void test_no_projector_tensors_loaded() {
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1
    );
    assert(ctx != nullptr);

    const auto & model = ctx->model;

    // Projector tensors should be nullptr (no projector)
    assert(model.mm_0_w == nullptr);
    assert(model.mm_0_b == nullptr);
    assert(model.mm_1_w == nullptr);
    assert(model.mm_1_b == nullptr);

    clip_free(ctx);
}
```

**Dependencies**:
- TEST_CPP_TENSOR_002 passed

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

---

# Phase 3: C++ Graph Building Tests

## Test Suite 3.1: Graph Builder Registration

### Test 3.1.1: Class Declaration Compiles

**Test ID**: `TEST_GRAPH_001`
**File**: `tests/test_dinov3_cpp_graph.cpp`

**Purpose**: Verify clip_graph_dinov3 class can be instantiated

**Input Specification**:
- Header: `tools/mtmd/models/models.h`

**Expected Output**:
- Code compiles
- Class instantiable

**Success Criteria**:
```cpp
#include "models.h"
#include <cassert>
#include <memory>

void test_graph_builder_declaration() {
    clip_ctx dummy_ctx;
    clip_image_f32 dummy_img;

    // Should compile and instantiate
    std::unique_ptr<clip_graph_dinov3> builder =
        std::make_unique<clip_graph_dinov3>(&dummy_ctx, dummy_img);

    assert(builder != nullptr);
}

int main() {
    test_graph_builder_declaration();
    return 0;
}
```

**Dependencies**:
- `tools/mtmd/models/models.h` modified
- `tools/mtmd/models/dinov3.cpp` exists

**Test Data**: None required

---

## Test Suite 3.2: Factory Pattern

### Test 3.2.1: Factory Creates DINOv3 Builder

**Test ID**: `TEST_FACTORY_001`
**File**: `tests/test_dinov3_cpp_factory.cpp`

**Purpose**: Verify factory creates clip_graph_dinov3 for DINOV3 projector type

**Input Specification**:
- Loaded model with PROJECTOR_TYPE_DINOV3
- Test image

**Expected Output**:
- Factory returns non-null builder
- Correct builder type instantiated

**Success Criteria**:
```cpp
#include "clip.h"
#include <cassert>

void test_factory_creates_dinov3_builder() {
    // Load DINOv3 model
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1
    );
    assert(ctx != nullptr);
    assert(ctx->proj_type() == PROJECTOR_TYPE_DINOV3);

    // Create dummy image
    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3, 0.5f);

    // Factory should create DINOv3 builder
    std::unique_ptr<clip_graph> builder = clip_graph_builder_factory(ctx, *img);

    assert(builder != nullptr);
    // Can't test type directly, but verify it doesn't throw

    clip_image_f32_free(img);
    clip_free(ctx);
}

int main() {
    test_factory_creates_dinov3_builder();
    return 0;
}
```

**Dependencies**:
- TEST_CPP_LOAD_001 passed
- Factory code implemented

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

---

## Test Suite 3.3: Graph Structure

### Test 3.3.1: Graph Builds Successfully

**Test ID**: `TEST_GRAPH_BUILD_001`
**File**: `tests/test_dinov3_cpp_graph_build.cpp`

**Purpose**: Verify graph building completes without errors

**Input Specification**:
- Loaded DINOv3 model
- Test image 256x256

**Expected Output**:
- Graph builds without errors
- Reasonable node count (100-300 nodes)

**Success Criteria**:
```cpp
#include "clip.h"
#include "models.h"
#include <cassert>

void test_graph_builds_successfully() {
    // Load model
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1
    );
    assert(ctx != nullptr);

    // Create test image (256x256)
    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3, 0.5f);  // Fill with 0.5

    // Build graph
    clip_graph_dinov3 builder(ctx, *img);
    ggml_cgraph * graph = builder.build();

    assert(graph != nullptr);
    assert(graph->n_nodes > 0);

    // Expect 100-300 nodes for ViT-B/16
    assert(graph->n_nodes >= 100);
    assert(graph->n_nodes <= 300);

    clip_image_f32_free(img);
    clip_free(ctx);
}

int main() {
    test_graph_builds_successfully();
    return 0;
}
```

**Dependencies**:
- TEST_CPP_LOAD_001 passed
- Graph building code implemented

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

---

### Test 3.3.2: Output Shape Validation

**Test ID**: `TEST_GRAPH_BUILD_002`
**File**: `tests/test_dinov3_cpp_graph_build.cpp`

**Purpose**: Verify graph output has correct shape

**Input Specification**:
- DINOv3 model
- 256x256 image

**Expected Output**:
- Output tensor shape: `[768, 261]`
  - 768 = embed_dim
  - 261 = 4 (storage) + 1 (cls) + 256 (patches from 16x16 grid)

**Success Criteria**:
```cpp
void test_graph_output_shape() {
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1
    );

    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3, 0.5f);

    clip_graph_dinov3 builder(ctx, *img);
    ggml_cgraph * graph = builder.build();

    // Get output node (last node)
    ggml_tensor * output = graph->nodes[graph->n_nodes - 1];

    // For 256x256 image:
    // - Patches: (256/16)^2 = 16*16 = 256
    // - Storage: 4
    // - CLS: 1
    // - Total: 261 tokens

    const int expected_tokens = 261;
    const int embed_dim = 768;

    assert(output->ne[0] == embed_dim);
    assert(output->ne[1] == expected_tokens);

    clip_image_f32_free(img);
    clip_free(ctx);
}
```

**Dependencies**:
- TEST_GRAPH_BUILD_001 passed

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

---

### Test 3.3.3: Multiple Resolutions

**Test ID**: `TEST_GRAPH_BUILD_003`
**File**: `tests/test_dinov3_cpp_graph_build.cpp`

**Purpose**: Verify graph handles different image sizes

**Input Specification**:
- DINOv3 model
- Images of sizes: 224, 256, 384, 512

**Expected Output**:
- Correct token counts:
  - 224x224: 4 + 1 + 196 = 201
  - 256x256: 4 + 1 + 256 = 261
  - 384x384: 4 + 1 + 576 = 581
  - 512x512: 4 + 1 + 1024 = 1029

**Success Criteria**:
```cpp
void test_graph_multiple_resolutions() {
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1
    );

    int test_sizes[] = {224, 256, 384, 512};
    int expected_tokens[] = {201, 261, 581, 1029};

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
```

**Dependencies**:
- TEST_GRAPH_BUILD_002 passed

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

---

# Phase 4: C++ Execution Tests

## Test Suite 4.1: Graph Execution

### Test 4.1.1: Execution Completes

**Test ID**: `TEST_EXEC_001`
**File**: `tests/test_dinov3_cpp_execution.cpp`

**Purpose**: Verify graph execution completes without errors

**Input Specification**:
- DINOv3 model
- 256x256 image filled with 0.5

**Expected Output**:
- Execution completes
- Output embeddings non-null
- No NaN or Inf values
- Values in reasonable range

**Success Criteria**:
```cpp
#include "clip.h"
#include <cassert>
#include <cmath>

void test_graph_executes_successfully() {
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1
    );

    clip_image_f32 * img = clip_image_f32_init();
    img->nx = 256;
    img->ny = 256;
    img->buf.resize(256 * 256 * 3, 0.5f);

    // Encode (builds and executes graph)
    float * embeddings = clip_image_encode(ctx, 1, img, true);

    assert(embeddings != nullptr);

    // Test dimensions
    const int n_tokens = 261;
    const int n_embd = 768;
    const int total_elements = n_tokens * n_embd;

    // Count NaN/Inf/Zero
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
    assert(zero_count < total_elements * 0.9);  // Not all zeros

    // Value range sanity check
    float min_val = embeddings[0];
    float max_val = embeddings[0];
    float sum = 0.0f;

    for (int i = 0; i < total_elements; i++) {
        if (embeddings[i] < min_val) min_val = embeddings[i];
        if (embeddings[i] > max_val) max_val = embeddings[i];
        sum += embeddings[i];
    }

    float mean = sum / total_elements;

    assert(min_val > -100.0f);  // Not extremely negative
    assert(max_val < 100.0f);   // Not extremely positive
    assert(std::abs(mean) < 10.0f);  // Mean roughly centered

    clip_image_f32_free(img);
    clip_free(ctx);
}

int main() {
    test_graph_executes_successfully();
    return 0;
}
```

**Dependencies**:
- TEST_GRAPH_BUILD_001 passed
- Execution code implemented

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

---

### Test 4.1.2: Deterministic Execution

**Test ID**: `TEST_EXEC_002`
**File**: `tests/test_dinov3_cpp_execution.cpp`

**Purpose**: Verify same input produces same output (determinism)

**Input Specification**:
- DINOv3 model
- Same image run twice

**Expected Output**:
- Identical outputs (no randomness)

**Success Criteria**:
```cpp
void test_deterministic_execution() {
    clip_ctx * ctx = clip_model_load(
        "tests/fixtures/dinov3/dinov3_base_f32.gguf",
        1
    );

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
```

**Dependencies**:
- TEST_EXEC_001 passed

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`

---

# Phase 5: End-to-End Validation Tests

## Test Suite 5.1: Reference Generation

### Test 5.1.1: HuggingFace Reference

**Test ID**: `TEST_REF_001`
**File**: `tests/generate_dinov3_reference.py`

**Purpose**: Generate reference embeddings from HuggingFace

**Input Specification**:
- Model: `facebook/dinov2-base`
- Image: `tests/fixtures/dinov3/test_images/dog.jpg`

**Expected Output**:
- Reference file: `tests/fixtures/dinov3/reference_outputs/base_dog_embeddings.npy`
- Shape: `[1, n_tokens, 768]`
- No NaN or Inf values

**Success Criteria**:
```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

def generate_reference():
    # Load model
    model_name = "facebook/dinov2-base"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, device_map="cpu")
    model.eval()

    # Load image
    image = Image.open("tests/fixtures/dinov3/test_images/dog.jpg")

    # Preprocess
    inputs = processor(images=image, return_tensors="pt")

    # Inference
    with torch.inference_mode():
        outputs = model(**inputs)

    # Extract embeddings
    embeddings = outputs.last_hidden_state.numpy()

    # Validate
    assert embeddings.ndim == 3
    assert embeddings.shape[0] == 1
    assert embeddings.shape[2] == 768
    assert not np.isnan(embeddings).any()
    assert not np.isinf(embeddings).any()

    # Save
    output_path = "tests/fixtures/dinov3/reference_outputs/base_dog_embeddings.npy"
    np.save(output_path, embeddings)

    print(f"✓ Reference generated: shape {embeddings.shape}")
    return embeddings

if __name__ == "__main__":
    generate_reference()
```

**Dependencies**:
- HuggingFace transformers installed
- Test image available

**Test Data**:
- `tests/fixtures/dinov3/test_images/dog.jpg`

---

## Test Suite 5.2: llama.cpp Output Generation

### Test 5.2.1: Generate Embeddings

**Test ID**: `TEST_CPP_OUT_001`
**File**: `tests/generate_dinov3_embeddings.cpp`

**Purpose**: Generate embeddings from llama.cpp for comparison

**Input Specification**:
- GGUF model: `tests/fixtures/dinov3/dinov3_base_f32.gguf`
- Image: `tests/fixtures/dinov3/test_images/dog.jpg`

**Expected Output**:
- Embeddings file: `tests/fixtures/dinov3/llamacpp_outputs/base_dog_embeddings.npy`
- Shape: `[n_tokens, 768]`
- No NaN or Inf values

**Success Criteria**:
```cpp
#include "clip.h"
#include <cstdio>
#include <vector>

// NPY file writer helper
void save_embeddings_npy(const char* filename, float* data, int n_tokens, int n_embd) {
    FILE* f = fopen(filename, "wb");
    // ... NPY header writing ...
    fwrite(data, sizeof(float), n_tokens * n_embd, f);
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
    assert(ctx != nullptr);

    // Load image
    clip_image_u8 * img_u8 = clip_image_u8_init();
    assert(clip_image_load_from_file(image_path, img_u8));

    // Preprocess
    clip_image_f32 * img_f32 = clip_image_preprocess(ctx, img_u8);

    // Encode
    float * embeddings = clip_image_encode(ctx, 1, img_f32, true);

    // Get dimensions
    int n_tokens = clip_n_output_tokens(ctx, img_f32);
    int n_embd = clip_n_embd(ctx);

    printf("Generated embeddings: %d tokens × %d dims\n", n_tokens, n_embd);

    // Save
    save_embeddings_npy(output_path, embeddings, n_tokens, n_embd);

    // Cleanup
    clip_image_u8_free(img_u8);
    clip_image_f32_free(img_f32);
    clip_free(ctx);

    return 0;
}
```

**Dependencies**:
- TEST_EXEC_001 passed

**Test Data**:
- `tests/fixtures/dinov3/dinov3_base_f32.gguf`
- `tests/fixtures/dinov3/test_images/dog.jpg`

---

## Test Suite 5.3: Numerical Validation

### Test 5.3.1: CLS Token Validation

**Test ID**: `TEST_VAL_001`
**File**: `tests/test_dinov3_validation.py::test_cls_token_match`

**Purpose**: Verify CLS token matches HuggingFace with high precision

**Input Specification**:
- HF reference: `tests/fixtures/dinov3/reference_outputs/base_dog_embeddings.npy`
- llama.cpp output: `tests/fixtures/dinov3/llamacpp_outputs/base_dog_embeddings.npy`

**Expected Output**:
- Cosine similarity > 0.9999
- MSE < 1e-6
- Max difference < 1e-4

**Success Criteria**:
```python
import numpy as np

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def test_cls_token_match():
    # Load embeddings
    ref_emb = np.load("tests/fixtures/dinov3/reference_outputs/base_dog_embeddings.npy")
    cpp_emb = np.load("tests/fixtures/dinov3/llamacpp_outputs/base_dog_embeddings.npy")

    # Extract CLS token
    # Token order in llama.cpp: [storage(4) | cls(1) | patches(...)]
    # Token order in HF: Need to verify! Likely [cls(1) | patches(...) | storage(4)]
    cls_ref = ref_emb[0, 0, :]  # First token in HF
    cls_cpp = cpp_emb[4, :]     # After 4 storage tokens

    # Compute metrics
    cos_sim = cosine_similarity(cls_ref, cls_cpp)
    mse = np.mean((cls_ref - cls_cpp) ** 2)
    max_diff = np.max(np.abs(cls_ref - cls_cpp))

    print(f"CLS Token Validation:")
    print(f"  Cosine similarity: {cos_sim:.8f}")
    print(f"  MSE: {mse:.2e}")
    print(f"  Max difference: {max_diff:.2e}")

    # Strict validation (F32)
    assert cos_sim > 0.9999, f"CLS cosine similarity too low: {cos_sim}"
    assert mse < 1e-6, f"CLS MSE too high: {mse}"
    assert max_diff < 1e-4, f"CLS max difference too high: {max_diff}"
```

**Dependencies**:
- TEST_REF_001 passed
- TEST_CPP_OUT_001 passed

**Test Data**:
- Reference and llama.cpp output files

---

### Test 5.3.2: Storage Tokens Validation

**Test ID**: `TEST_VAL_002`
**File**: `tests/test_dinov3_validation.py::test_storage_tokens_match`

**Purpose**: Verify storage tokens match HuggingFace

**Input Specification**:
- Same as TEST_VAL_001

**Expected Output**:
- All 4 storage tokens: cosine_sim > 0.9999

**Success Criteria**:
```python
def test_storage_tokens_match():
    ref_emb = np.load("tests/fixtures/dinov3/reference_outputs/base_dog_embeddings.npy")
    cpp_emb = np.load("tests/fixtures/dinov3/llamacpp_outputs/base_dog_embeddings.npy")

    # Extract storage tokens (need to verify HF order)
    storage_ref = ref_emb[0, -4:, :]  # Assuming last 4 tokens
    storage_cpp = cpp_emb[:4, :]      # First 4 tokens in llama.cpp

    for i in range(4):
        cos_sim = cosine_similarity(storage_ref[i], storage_cpp[i])
        print(f"  Storage token {i} similarity: {cos_sim:.8f}")
        assert cos_sim > 0.9999, f"Storage token {i} similarity too low: {cos_sim}"
```

**Dependencies**:
- TEST_VAL_001 passed

**Test Data**:
- Same as TEST_VAL_001

---

### Test 5.3.3: Patch Tokens Validation

**Test ID**: `TEST_VAL_003`
**File**: `tests/test_dinov3_validation.py::test_patch_tokens_match`

**Purpose**: Verify patch tokens match HuggingFace (sample)

**Input Specification**:
- Same as TEST_VAL_001

**Expected Output**:
- Average similarity > 0.9999
- Minimum similarity > 0.999

**Success Criteria**:
```python
def test_patch_tokens_match():
    ref_emb = np.load("tests/fixtures/dinov3/reference_outputs/base_dog_embeddings.npy")
    cpp_emb = np.load("tests/fixtures/dinov3/llamacpp_outputs/base_dog_embeddings.npy")

    # Extract patch tokens (after cls and storage)
    patches_ref = ref_emb[0, 1:-4, :]  # Assuming [cls | patches | storage]
    patches_cpp = cpp_emb[5:, :]       # After storage+cls

    # Check shape
    assert patches_ref.shape == patches_cpp.shape

    # Sample 20 random patches
    n_patches = patches_ref.shape[0]
    indices = np.random.choice(n_patches, min(20, n_patches), replace=False)

    similarities = []
    for idx in indices:
        cos_sim = cosine_similarity(patches_ref[idx], patches_cpp[idx])
        similarities.append(cos_sim)

    avg_sim = np.mean(similarities)
    min_sim = np.min(similarities)

    print(f"Patch Token Validation (n={len(indices)}):")
    print(f"  Average similarity: {avg_sim:.8f}")
    print(f"  Minimum similarity: {min_sim:.8f}")

    assert avg_sim > 0.9999, f"Average patch similarity too low: {avg_sim}"
    assert min_sim > 0.999, f"Minimum patch similarity too low: {min_sim}"
```

**Dependencies**:
- TEST_VAL_002 passed

**Test Data**:
- Same as TEST_VAL_001

---

### Test 5.3.4: Full Embedding Similarity

**Test ID**: `TEST_VAL_004`
**File**: `tests/test_dinov3_validation.py::test_full_embedding_match`

**Purpose**: Verify overall embedding similarity

**Input Specification**:
- Same as TEST_VAL_001

**Expected Output**:
- Global cosine similarity > 0.9999

**Success Criteria**:
```python
def test_full_embedding_match():
    ref_emb = np.load("tests/fixtures/dinov3/reference_outputs/base_dog_embeddings.npy")
    cpp_emb = np.load("tests/fixtures/dinov3/llamacpp_outputs/base_dog_embeddings.npy")

    # Flatten (after aligning token order)
    ref_flat = ref_emb[0].flatten()
    cpp_flat = cpp_emb.flatten()

    # Compute global metrics
    cos_sim = cosine_similarity(ref_flat, cpp_flat)
    mse = np.mean((ref_flat - cpp_flat) ** 2)

    print(f"Full Embedding Validation:")
    print(f"  Cosine similarity: {cos_sim:.8f}")
    print(f"  MSE: {mse:.2e}")

    assert cos_sim > 0.9999, f"Full embedding similarity too low: {cos_sim}"
```

**Dependencies**:
- TEST_VAL_003 passed

**Test Data**:
- Same as TEST_VAL_001

---

## Test Suite 5.4: Cross-Resolution Validation

### Test 5.4.1: Multi-Resolution Test

**Test ID**: `TEST_RES_001`
**File**: `tests/test_dinov3_cross_resolution.py::test_cross_resolution_validation`

**Purpose**: Verify DINOv3 works at multiple resolutions

**Input Specification**:
- Test images: 224x224, 256x256, 384x384, 512x512
- Model: DINOv2-base

**Expected Output**:
- Correct token counts for each resolution
- CLS similarity > 0.9999 at all resolutions

**Success Criteria**:
```python
import pytest
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
import subprocess

def test_cross_resolution_validation():
    model_name = "facebook/dinov2-base"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, device_map="cpu")
    model.eval()

    test_sizes = [224, 256, 384, 512]
    expected_tokens = [201, 261, 581, 1029]

    for size, expected_n_tokens in zip(test_sizes, expected_tokens):
        print(f"\nTesting resolution: {size}x{size}")

        # Load and resize image
        image = Image.open("tests/fixtures/dinov3/test_images/dog.jpg")
        image = image.resize((size, size))

        # HF inference
        inputs = processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
        ref_emb = outputs.last_hidden_state.numpy()

        # llama.cpp inference
        temp_img = f"temp_dog_{size}.jpg"
        image.save(temp_img)
        subprocess.run([
            "./build/bin/generate_dinov3_embeddings",
            "tests/fixtures/dinov3/dinov3_base_f32.gguf",
            temp_img,
            f"temp_embeddings_{size}.npy"
        ])

        cpp_emb = np.load(f"temp_embeddings_{size}.npy")

        # Validate token count
        assert ref_emb.shape[1] == expected_n_tokens
        assert cpp_emb.shape[0] == expected_n_tokens

        # Validate CLS token
        cls_ref = ref_emb[0, 0, :]
        cls_cpp = cpp_emb[4, :]

        cos_sim = cosine_similarity(cls_ref, cls_cpp)
        print(f"  CLS similarity: {cos_sim:.8f}")

        assert cos_sim > 0.9999, f"CLS similarity too low at {size}x{size}: {cos_sim}"
```

**Dependencies**:
- TEST_VAL_004 passed

**Test Data**:
- Test image (resized to multiple sizes)

---

# Phase 6: Regression Tests

## Test Suite 6.1: Existing Models

### Test 6.1.1: Qwen3VL Still Works

**Test ID**: `TEST_REG_001`
**File**: `tests/test_no_regression.sh`

**Purpose**: Verify DINOv3 changes didn't break Qwen3VL

**Input Specification**:
- Qwen3VL model and test image (if available)

**Expected Output**:
- Qwen3VL inference completes successfully

**Success Criteria**:
```bash
#!/bin/bash

# Test Qwen3VL (if available)
if [ -f "tests/fixtures/qwen3vl/qwen3vl_base.gguf" ]; then
    ./build/bin/llama-cli \
        -m tests/fixtures/qwen3vl/qwen3vl_base.gguf \
        --image tests/fixtures/qwen3vl/test_image.jpg \
        -p "Describe this image" \
        > /tmp/qwen3vl_output.txt

    if [ $? -eq 0 ]; then
        echo "✓ Qwen3VL: PASS"
    else
        echo "✗ Qwen3VL: FAIL"
        exit 1
    fi
else
    echo "⊘ Qwen3VL: SKIP (no test fixture)"
fi
```

**Dependencies**:
- All Phase 1-5 tests passed

**Test Data**:
- Qwen3VL GGUF file (optional)

---

### Test 6.1.2: CLIP Still Works

**Test ID**: `TEST_REG_002`
**File**: `tests/test_no_regression.sh`

**Purpose**: Verify CLIP vision encoder still works

**Input Specification**:
- CLIP model and test image (if available)

**Expected Output**:
- CLIP inference completes successfully

**Success Criteria**:
```bash
# Test CLIP (if available)
if [ -f "tests/fixtures/clip/clip_base.gguf" ]; then
    ./build/bin/llama-cli \
        -m tests/fixtures/clip/clip_base.gguf \
        --image tests/fixtures/clip/test_image.jpg \
        -p "A photo of" \
        > /tmp/clip_output.txt

    if [ $? -eq 0 ]; then
        echo "✓ CLIP: PASS"
    else
        echo "✗ CLIP: FAIL"
        exit 1
    fi
else
    echo "⊘ CLIP: SKIP (no test fixture)"
fi
```

**Dependencies**:
- TEST_REG_001 passed

**Test Data**:
- CLIP GGUF file (optional)

---

# Test Execution Order

## Phase 1: Python (Bottom-Up)
1. TEST_CONST_001 → TEST_CONST_003 (Constants)
2. TEST_CONV_001 → TEST_CONV_003 (Converter)
3. TEST_META_001 → TEST_META_002 (Metadata)
4. TEST_TENSOR_001 → TEST_TENSOR_005 (Tensors)
5. TEST_FULL_001 → TEST_FULL_003 (Full conversion)

## Phase 2: C++ Loading
6. TEST_CPP_ENUM_001 (Enum)
7. TEST_CPP_STRUCT_001 (Struct)
8. TEST_CPP_LOAD_001 → TEST_CPP_LOAD_002 (Loading)
9. TEST_CPP_TENSOR_001 → TEST_CPP_TENSOR_003 (Tensor loading)

## Phase 3: C++ Graph
10. TEST_GRAPH_001 (Declaration)
11. TEST_FACTORY_001 (Factory)
12. TEST_GRAPH_BUILD_001 → TEST_GRAPH_BUILD_003 (Graph building)

## Phase 4: C++ Execution
13. TEST_EXEC_001 → TEST_EXEC_002 (Execution)

## Phase 5: Validation
14. TEST_REF_001 (HF reference)
15. TEST_CPP_OUT_001 (llama.cpp output)
16. TEST_VAL_001 → TEST_VAL_004 (Numerical validation)
17. TEST_RES_001 (Cross-resolution)

## Phase 6: Regression
18. TEST_REG_001 → TEST_REG_002 (Existing models)

---

# Summary Statistics

**Total Test Cases**: 36 tests across 6 phases

**Test Breakdown**:
- Phase 1 (Python): 13 tests
- Phase 2 (C++ Loading): 7 tests
- Phase 3 (C++ Graph): 5 tests
- Phase 4 (C++ Execution): 2 tests
- Phase 5 (Validation): 7 tests
- Phase 6 (Regression): 2 tests

**Validation Thresholds**:
- Cosine Similarity: > 0.9999
- MSE: < 1e-6
- Max Difference: < 1e-4

**Test Coverage**:
- ✓ Constants and metadata
- ✓ Converter logic
- ✓ Tensor transformations
- ✓ Model loading
- ✓ Graph building
- ✓ Execution
- ✓ Numerical accuracy
- ✓ Multiple resolutions
- ✓ Regression protection

---

# Implementation Checklist

Before running tests:

## Python Layer
- [ ] Add `VisionProjectorType.DINOV3` to `gguf-py/gguf/constants.py`
- [ ] Add metadata keys to `Keys.ClipVision`
- [ ] Add helper methods to `gguf_writer.py`
- [ ] Implement `Dinov3VisionModel` in `convert_hf_to_gguf.py`
- [ ] Download DINOv2-base checkpoint to `tests/fixtures/dinov3/hf_checkpoint/`

## C++ Layer
- [ ] Add `PROJECTOR_TYPE_DINOV3` to `tools/mtmd/clip-impl.h`
- [ ] Add `storage_tokens` field to `tools/mtmd/clip-model.h`
- [ ] Create `tools/mtmd/models/dinov3.cpp`
- [ ] Register `clip_graph_dinov3` in `tools/mtmd/models/models.h`
- [ ] Update factory in `tools/mtmd/clip.cpp`
- [ ] Add hyperparameter setup in `tools/mtmd/clip.cpp`
- [ ] Add tensor loading in `tools/mtmd/clip.cpp`

## Build System
- [ ] Add `dinov3.cpp` to CMakeLists.txt
- [ ] Build test executables
- [ ] Compile without errors

## Test Infrastructure
- [ ] Download test images
- [ ] Generate HF reference outputs
- [ ] Set up pytest environment
- [ ] Set up CTest configuration

---

# Test Failure Debugging Guide

This section provides guidance on diagnosing and fixing common test failures.

## General Debugging Strategy

When a test fails:
1. **Identify the phase**: Which phase (1-6) did the test fail in?
2. **Check dependencies**: Did all prerequisite tests pass?
3. **Isolate the issue**: Is it Python or C++? Conversion or execution?
4. **Examine outputs**: What do the error messages say?
5. **Compare with reference**: How does output differ from expected?

---

## Common Failure Patterns

### Pattern 1: Python Constants Test Fails (TEST_CONST_001-003)

**Symptom**:
```python
AttributeError: module 'gguf.constants' has no attribute 'VisionProjectorType'
```

**Cause**:
- Forgot to add `DINOV3` to `VisionProjectorType` enum
- Typo in constant name

**Debug Steps**:
1. Check `gguf-py/gguf/constants.py`
2. Verify `DINOV3 = "dinov3"` line exists (around line 3370)
3. Check spelling and case-sensitivity

**Fix**:
```python
# In gguf-py/gguf/constants.py
class VisionProjectorType:
    # ... existing ...
    QWEN3VL = "qwen3vl"
    DINOV3 = "dinov3"  # Add this line
```

---

### Pattern 2: Converter Not Registered (TEST_CONV_001)

**Symptom**:
```python
KeyError: 'Dinov2Model'
```

**Cause**:
- `@ModelBase.register("Dinov2Model")` decorator missing or incorrect
- Class name doesn't match HuggingFace model class

**Debug Steps**:
1. Check `convert_hf_to_gguf.py` for `@ModelBase.register` decorator
2. Verify model class name matches HuggingFace config: `Dinov2Model`
3. Ensure class is defined before it's used

**Fix**:
```python
@ModelBase.register("Dinov2Model")  # Must match HF model class
class Dinov3VisionModel(MmprojModel):
    # ... implementation ...
```

---

### Pattern 3: Tensor Shape Mismatch (TEST_TENSOR_002-004)

**Symptom**:
```python
AssertionError: Tensor shape mismatch: expected [768, 4], got [4, 768]
```

**Cause**:
- Forgot to transpose CLS/storage tokens
- Incorrect QKV split dimensions
- Wrong axis in transpose operation

**Debug Steps**:
1. Print actual tensor shape before transformation
2. Check transpose axes: `transpose(0, 1)` means swap first two dimensions
3. Verify GGML expects `[embed_dim, num_tokens]` format

**Fix**:
```python
# CLS token: [1, 1, 768] → [768, 1]
if "cls_token" in name:
    # Wrong: data_torch.transpose(0, 1)  # Still has batch dimension!
    # Right:
    return [(self.map_tensor_name(name), data_torch.squeeze(0).transpose(0, 1))]
```

---

### Pattern 4: C++ Compilation Errors (BUILD phase)

**Symptom**:
```
error: 'clip_graph_dinov3' was not declared in this scope
```

**Cause**:
- Forgot to add `dinov3.cpp` to CMakeLists.txt
- Header not included
- Class not forward-declared

**Debug Steps**:
1. Check CMakeLists.txt for `tools/mtmd/models/dinov3.cpp` entry
2. Verify `#include "models/models.h"` in implementation
3. Check forward declaration in header files

**Fix**:
```cmake
# In CMakeLists.txt
set(MTMD_SOURCES
    tools/mtmd/clip.cpp
    tools/mtmd/models/clip.cpp
    tools/mtmd/models/qwen3vl.cpp
    tools/mtmd/models/dinov3.cpp  # Add this line
    # ...
)
```

---

### Pattern 5: Tensor Loading Fails (TEST_CPP_TENSOR_001-003)

**Symptom**:
```
Error: tensor 'v.storage_tokens' not found
```

**Cause**:
- Tensor name mismatch between Python converter and C++ loader
- Missing tensor in GGUF file (conversion failed silently)
- Wrong tensor name constant

**Debug Steps**:
1. List tensors in GGUF file:
   ```bash
   python -c "import gguf; r = gguf.GGUFReader('dinov3_base_f32.gguf'); print([t.name for t in r.tensors])"
   ```
2. Check if `v.storage_tokens` exists in output
3. Verify `TN_STORAGE_TOKENS` constant matches actual name
4. Check Python `map_tensor_name()` method

**Fix**:
```cpp
// In tools/mtmd/clip.cpp - tensor loading
// Make sure tensor name matches GGUF file exactly
model.storage_tokens = get_tensor(ggml_get_name(TN_STORAGE_TOKENS));  // Wrong
model.storage_tokens = get_tensor("v.storage_tokens");  // Right (if that's the actual name)
```

---

### Pattern 6: Graph Build Fails (TEST_GRAPH_BUILD_001-003)

**Symptom**:
```
Assertion failed: model.storage_tokens != nullptr
```

**Cause**:
- Tensor not loaded properly
- Null pointer not checked before use
- Wrong factory selector (created wrong graph builder)

**Debug Steps**:
1. Check factory logic in `clip_graph_builder_factory()`
2. Verify projector_type == PROJECTOR_TYPE_DINOV3
3. Add null checks before using tensors
4. Check tensor loading succeeded

**Fix**:
```cpp
// In tools/mtmd/models/dinov3.cpp - build() method
ggml_cgraph * clip_graph_dinov3::build() {
    // Add assertion at start
    GGML_ASSERT(model.storage_tokens != nullptr);
    GGML_ASSERT(model.class_embedding != nullptr);
    GGML_ASSERT(model.patch_embeddings != nullptr);

    // ... rest of implementation ...
}
```

---

### Pattern 7: Execution Produces NaN (TEST_EXEC_001)

**Symptom**:
```
AssertionError: nan_count = 12345 (expected 0)
```

**Cause**:
- Division by zero (e.g., in LayerScale)
- Incorrect RoPE implementation (negative frequencies)
- Uninitialized tensors
- Numeric overflow in accumulation

**Debug Steps**:
1. Enable GGML debug logging: `GGML_DEBUG=1`
2. Check LayerScale weights: should be ~1.0, not 0.0
3. Verify RoPE theta: should be 100.0 (positive)
4. Test with simple input (all 0.5) to isolate numerical issues
5. Check intermediate tensor values (add printfs)

**Fix**:
```cpp
// Common issue: LayerScale applied incorrectly
// Wrong: cur = ggml_mul(ctx0, cur, layer.ls_1_w);  // Broadcast might fail
// Right:
cur = ggml_scale(ctx0, cur, layer.ls_1_w);  // Or explicit broadcast
```

---

### Pattern 8: Numerical Validation Fails (TEST_VAL_001-004)

**Symptom**:
```
AssertionError: CLS cosine similarity too low: 0.8523 (expected > 0.9999)
```

**Cause**:
- Token order mismatch (llama.cpp vs HuggingFace)
- Wrong token extracted (comparing different tokens)
- Incorrect position encoding
- LayerScale not applied or applied wrong

**Debug Steps**:
1. **First, verify token order**:
   - Print first 5 values of CLS token from both implementations
   - Check if storage tokens match (try all 4)
   - HF might have different order: [cls | patches | storage] or [storage | cls | patches]

2. **Inspect token ordering**:
   ```python
   # Add this to validation test
   print("HF token order check:")
   print(f"  First token (likely CLS): {ref_emb[0, 0, :5]}")
   print(f"  Last 4 tokens (likely storage): {ref_emb[0, -4:, :5]}")

   print("llama.cpp token order:")
   print(f"  First 4 tokens (storage): {cpp_emb[:4, :5]}")
   print(f"  Token 5 (CLS): {cpp_emb[4, :5]}")
   ```

3. **Check numerical precision**:
   - F16 quantization: expect cosine_sim > 0.999
   - F32: expect cosine_sim > 0.9999
   - Verify GGUF uses F32 (not quantized)

4. **Validate position encoding**:
   - RoPE theta should be 100.0 (not 10000.0)
   - 2D rescale factor should be 2.0
   - Position grid should cover full image

**Fix for Token Order**:
```python
# In tests/test_dinov3_validation.py

# Option 1: HF has [cls | patches | storage] order
cls_ref = ref_emb[0, 0, :]      # First token
storage_ref = ref_emb[0, -4:, :]  # Last 4 tokens
patches_ref = ref_emb[0, 1:-4, :]  # Middle tokens

# llama.cpp has [storage | cls | patches] order
storage_cpp = cpp_emb[:4, :]     # First 4 tokens
cls_cpp = cpp_emb[4, :]          # Token 5
patches_cpp = cpp_emb[5:, :]     # Rest

# Compare matching tokens
cos_sim = cosine_similarity(cls_ref, cls_cpp)
```

**Fix for RoPE**:
```cpp
// In tools/mtmd/models/dinov3.cpp
// Check theta parameter
const float rope_theta = hparams.rope_theta;  // Should be 100.0
GGML_ASSERT(rope_theta == 100.0f);  // Add assertion to catch wrong value

// Apply RoPE with correct parameters
Qcur = ggml_rope_custom(ctx0, Qcur, positions,
                        d_head / 2,           // n_dims (half of head_dim)
                        GGML_ROPE_TYPE_VISION,  // type
                        0,                    // n_ctx (unused)
                        rope_theta,           // freq_base (100.0!)
                        1.0f,                 // freq_scale
                        ...);
```

---

### Pattern 9: Cross-Resolution Test Fails (TEST_RES_001)

**Symptom**:
```
AssertionError: Token count mismatch at 384: got 579, expected 581
```

**Cause**:
- Image preprocessing crops/pads incorrectly
- Patch calculation off by one
- RoPE position grid doesn't resize properly

**Debug Steps**:
1. Calculate expected patches: `(384 / 16)^2 = 576`
2. Add special tokens: `4 (storage) + 1 (cls) + 576 (patches) = 581`
3. Check actual patch count: `print(n_patches)`
4. Verify image size after preprocessing

**Fix**:
```cpp
// In tools/mtmd/clip.cpp - preprocessing
// Ensure image is not cropped at certain resolutions
// DINOv3 should use full image, not center crop (unlike CLIP)

if (projector_type == PROJECTOR_TYPE_DINOV3) {
    // Use full image (no center crop)
    // Just resize to multiple of patch_size
    int target_size = (img->nx / patch_size) * patch_size;
    // ... resize ...
}
```

---

### Pattern 10: Regression Test Fails (TEST_REG_001-002)

**Symptom**:
```
✗ Qwen3VL: FAIL (segmentation fault)
```

**Cause**:
- Modified shared code incorrectly
- Added assertion that fails for non-DINOv3 models
- Memory corruption affecting other models

**Debug Steps**:
1. Run Qwen3VL test in debugger: `gdb ./build/bin/llama-cli`
2. Check backtrace: `bt`
3. Look for DINOv3-specific code in the stack
4. Review all changes to shared files (`clip.cpp`, `clip-impl.h`)

**Fix**:
```cpp
// In tools/mtmd/clip.cpp - shared code
// Wrong: Assumes all models have storage tokens
GGML_ASSERT(model.storage_tokens != nullptr);  // Breaks non-DINOv3!

// Right: Check projector type first
if (projector_type == PROJECTOR_TYPE_DINOV3) {
    GGML_ASSERT(model.storage_tokens != nullptr);
}
```

---

## Debugging Tools

### 1. Inspecting GGUF Files

```python
# List all tensors in GGUF file
import gguf

reader = gguf.GGUFReader("dinov3_base_f32.gguf")
print(f"Tensors: {len(reader.tensors)}")
for t in reader.tensors:
    print(f"  {t.name}: {t.shape} ({t.tensor_type})")

# Check metadata
for key in reader.fields.keys():
    value = reader.fields[key]
    print(f"{key} = {value}")
```

### 2. Comparing Tensors

```python
# Compare tensors between HF and GGUF
import torch
import numpy as np

hf_model = AutoModel.from_pretrained("facebook/dinov2-base")
gguf_tensors = {}  # Load from GGUF

for name, param in hf_model.named_parameters():
    if "cls_token" in name:
        hf_value = param.detach().numpy()
        print(f"HF {name}: {hf_value.shape}")
        print(f"  First 5: {hf_value.flatten()[:5]}")
```

### 3. GGML Debug Logging

```bash
# Enable GGML debug output
export GGML_DEBUG=1
./build/bin/llama-vision-test dinov3_base_f32.gguf test.jpg

# This will print every GGML operation and tensor shape
```

### 4. Valgrind for Memory Issues

```bash
# Check for memory leaks or corruption
valgrind --leak-check=full \
         --track-origins=yes \
         ./build/bin/llama-vision-test dinov3_base_f32.gguf test.jpg
```

---

## Quick Diagnosis Flowchart

```
Test Failed?
│
├─ Python tests (1.x.x)?
│  ├─ Constants → Check gguf/constants.py
│  ├─ Converter → Check @ModelBase.register
│  └─ Tensors → Check transpose/split logic
│
├─ C++ compile error?
│  ├─ Undefined reference → Check CMakeLists.txt
│  ├─ Header not found → Check #include statements
│  └─ Type mismatch → Check forward declarations
│
├─ C++ loading (2.x.x)?
│  ├─ Enum → Check clip-impl.h
│  ├─ Struct → Check clip-model.h
│  └─ Tensors → Check tensor names match GGUF
│
├─ C++ graph (3.x.x)?
│  ├─ Factory → Check switch case in clip.cpp
│  └─ Build → Check assertions, null pointers
│
├─ Execution (4.x.x)?
│  ├─ NaN → Check LayerScale, RoPE, division by zero
│  ├─ Segfault → Check null pointers, out of bounds
│  └─ Inf → Check numeric overflow
│
├─ Validation (5.x.x)?
│  ├─ Low similarity → Check token order
│  ├─ Shape mismatch → Check preprocessing
│  └─ Wrong values → Check RoPE theta, position encoding
│
└─ Regression (6.x.x)?
   └─ Other models broken → Check shared code changes
```

---

## Getting Help

If you're stuck after trying these debugging steps:

1. **Check test logs**: Look for specific error messages
2. **Isolate the issue**: Create minimal reproduction
3. **Compare with working model**: Look at Qwen3VL implementation
4. **Add instrumentation**: Print intermediate values
5. **Ask for help**: Provide full error message and steps to reproduce

**Common mistakes to avoid**:
- Not reading the full error message
- Fixing symptoms instead of root cause
- Making multiple changes at once (can't tell what fixed it)
- Not checking that tests actually run (skipped due to missing fixtures)

---

**End of Test Specification Document**
