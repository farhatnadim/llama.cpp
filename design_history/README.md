# DINOv3 Implementation - Design History

This directory contains all design documents, planning materials, and specifications for the DINOv3 vision encoder implementation in llama.cpp.

## Documents

### 1. `dinov3_test_specification.md` (NEW)
**Comprehensive test specification document**

Complete specifications for all 36 tests across 6 phases:
- **Phase 1**: Python Layer (13 tests) - Constants, converter, metadata, tensors, full conversion
- **Phase 2**: C++ Loading (7 tests) - Enum, struct, loading, tensor loading
- **Phase 3**: C++ Graph (5 tests) - Declaration, factory, graph building
- **Phase 4**: C++ Execution (2 tests) - Execution, determinism
- **Phase 5**: Validation (7 tests) - HF reference, numerical validation, cross-resolution
- **Phase 6**: Regression (2 tests) - Existing models still work

Each test includes:
- Test ID and purpose
- Input/output specifications
- Success criteria with exact thresholds
- Dependencies
- Test data requirements
- Complete code examples

**Validation Thresholds**:
- Cosine similarity: > 0.9999
- MSE: < 1e-6
- Max difference: < 1e-4

---

### 2. `dinov3_tdd_test_plan.md`
**High-level TDD test plan**

Original 6-phase TDD approach with 18 major test cases. Provides:
- Test infrastructure setup (Python packages, test fixtures)
- Phase-by-phase breakdown
- Test case summaries
- Success criteria overview
- CI/CD pipeline suggestions

This document is the conceptual overview; `dinov3_test_specification.md` provides the detailed specifications.

---

### 3. `dinov3_plan_explanation.md`
**Implementation plan with Qwen3VL comparisons**

Step-by-step implementation guide comparing DINOv3 to the Qwen3VL implementation:

**5 Implementation Phases**:
1. **C++ Vision Encoder** (~260 lines across 5 files)
   - Create `tools/mtmd/models/dinov3.cpp` (~200 lines)
   - Update headers and model structures
   - Modify `clip.cpp` for loading (~50 lines in 3 locations)

2. **Python Conversion** (~150 lines)
   - Implement `Dinov3VisionModel` class in `convert_hf_to_gguf.py`
   - Handle tensor transformations (QKV splitting, LayerScale, etc.)

3. **GGUF Metadata** (~30 lines across 3 files)
   - Add constants to `gguf-py/gguf/constants.py`
   - Add helper methods to `gguf_writer.py`
   - Define tensor mappings

4. **Build System**
   - Update CMakeLists.txt

5. **Testing & Validation**
   - Generate HF references
   - Run numerical validation

**Key DINOv3 Features**:
- 4 storage tokens (register tokens)
- 2D RoPE (theta=100.0, rescale=2.0)
- LayerScale per-layer scaling
- FFN: GELU (S/B/L) or SwiGLU (H+/7B)
- No learned position embeddings
- Standalone encoder (no projector)

**Information Flow Diagram**: Shows complete workflow from HF checkpoint → GGUF → C++ loading → runtime inference → validation.

---

### 4. `qwen3vl_implementation_study.md`
**Generic workflow guide**

Study guide for implementing any vision encoder in llama.cpp, based on Qwen3VL analysis:

**5-Phase Generic Workflow**:
1. Python Conversion (HF → GGUF)
2. GGUF Metadata Definition
3. C++ Model Infrastructure
4. Model Loading
5. Build System Integration

**Key Patterns Documented**:
- Dual Conv2D for Conv3D splitting
- Dynamic position embeddings (bilinear interpolation)
- M-RoPE position calculation
- Deepstack feature extraction

**Testing Checklist**: Quick checklist for each phase

**Common Pitfalls**:
- Tensor name mismatches
- Shape transformations
- Position encoding issues
- Normalization types
- Token ordering

---

## Implementation Status

### ✅ Complete
- Planning and architecture design
- Test specifications
- Implementation roadmap
- Code patterns identified

### ⏳ In Progress
- None (ready to start)

### ❌ Not Started
- Python conversion code
- C++ vision encoder code
- Test infrastructure setup
- Validation scripts

---

## Quick Start

To begin implementation following the TDD approach:

### 1. Set Up Test Infrastructure
```bash
# Install Python dependencies
pip install torch transformers pillow numpy pytest gguf

# Download test fixtures
mkdir -p tests/fixtures/dinov3/{hf_checkpoint,test_images,reference_outputs,llamacpp_outputs}

# Download DINOv2-base model
python -c "
from transformers import AutoModel, AutoImageProcessor
model = AutoModel.from_pretrained('facebook/dinov2-base')
processor = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
model.save_pretrained('tests/fixtures/dinov3/hf_checkpoint/')
processor.save_pretrained('tests/fixtures/dinov3/hf_checkpoint/')
"

# Download test image
wget https://github.com/pytorch/hub/raw/master/images/dog.jpg \
  -O tests/fixtures/dinov3/test_images/dog.jpg
```

### 2. Follow TDD Approach

**Phase 1: Python Layer**
1. Write failing test: `tests/test_dinov3_constants.py::test_dinov3_projector_type_exists`
2. Implement: Add `DINOV3` to `gguf-py/gguf/constants.py`
3. Run test until it passes
4. Repeat for all Phase 1 tests

**Phase 2: C++ Loading**
1. Write failing test: `tests/test_dinov3_cpp_enum.cpp`
2. Implement: Add enum to `tools/mtmd/clip-impl.h`
3. Compile and run test
4. Repeat for all Phase 2 tests

Continue through all 6 phases.

### 3. Key Files to Modify

Refer to `dinov3_plan_explanation.md` for exact line numbers and code examples:

**Python** (3 files):
- `gguf-py/gguf/constants.py` (~10 lines)
- `gguf-py/gguf/gguf_writer.py` (~10 lines)
- `convert_hf_to_gguf.py` (~150 lines)

**C++** (5 files):
- `tools/mtmd/clip-impl.h` (~5 lines)
- `tools/mtmd/clip-model.h` (~1 line)
- `tools/mtmd/models/models.h` (~4 lines)
- `tools/mtmd/models/dinov3.cpp` (~200 lines, NEW FILE)
- `tools/mtmd/clip.cpp` (~50 lines in 3 locations)

**Build**:
- `CMakeLists.txt` (add dinov3.cpp to sources)

---

## Document Usage

### For Implementation
1. Start with `dinov3_test_specification.md` - use as reference for writing tests
2. Consult `dinov3_plan_explanation.md` - for implementation details and code examples
3. Reference `qwen3vl_implementation_study.md` - for patterns and common pitfalls

### For Understanding
1. Read `dinov3_tdd_test_plan.md` first - get the high-level overview
2. Review `qwen3vl_implementation_study.md` - understand llama.cpp vision encoder patterns
3. Study `dinov3_plan_explanation.md` - see DINOv3-specific details
4. Use `dinov3_test_specification.md` - for exact test requirements

---

## Success Criteria

Implementation is complete when:

✅ All 36 tests pass
✅ Cosine similarity > 0.9999 vs HuggingFace
✅ Works at multiple resolutions (224, 256, 384, 512)
✅ Existing models (Qwen3VL, CLIP) still work
✅ No memory leaks
✅ Code follows llama.cpp conventions

---

## Contributing

When updating these documents:

1. **Keep test specs in sync**: If changing implementation, update `dinov3_test_specification.md`
2. **Document patterns**: Add new patterns to `qwen3vl_implementation_study.md`
3. **Update status**: Mark progress in this README

---

## Questions?

For questions about:
- **Test specifications**: See `dinov3_test_specification.md`
- **Implementation approach**: See `dinov3_plan_explanation.md`
- **llama.cpp patterns**: See `qwen3vl_implementation_study.md`
- **Overall plan**: See `dinov3_tdd_test_plan.md`

---

**Last Updated**: 2025-12-18
**Status**: Ready for implementation
**Next Step**: Set up test infrastructure (Phase 1.1)
