# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

llama.cpp is a C/C++ library for efficient Large Language Model (LLM) inference with minimal dependencies. The project enables running language models on diverse hardware (CPU, CUDA, Metal, Vulkan, etc.) with state-of-the-art performance.

**Key characteristics:**
- ~200k+ lines of C/C++ code across 1000+ files
- Core dependency: ggml tensor library (in `ggml/` subdirectory)
- Plain C/C++ implementation optimized for minimal setup
- Supports 100+ model architectures across text and multimodal domains
- MIT licensed

## Build System

**IMPORTANT:** The Makefile is deprecated. Always use CMake.

### Basic CPU Build
```bash
cmake -B build
cmake --build build --config Release -j $(nproc)
```

Built binaries are placed in `build/bin/`.

### Common Build Options
- CUDA backend: `-DGGML_CUDA=ON`
- Metal backend (macOS): `-DGGML_METAL=ON`
- Vulkan backend: `-DGGML_VULKAN=ON`
- Debug build: `-DCMAKE_BUILD_TYPE=Debug`
- Static build: `-DBUILD_SHARED_LIBS=OFF`

Build time: ~10 minutes on 4-core with ccache, ~25 minutes without.

## Testing

### Run All Tests
```bash
ctest --test-dir build --output-on-failure -j $(nproc)
```

Expected: 38 tests, 2-3 may fail if network unavailable (they download models). Test time: ~30 seconds.

### Server Tests
```bash
# Build server first
cmake --build build --target llama-server

# Run server tests
cd tools/server/tests
source ../../../.venv/bin/activate
./tests.sh
```

## Code Quality

### C++ Formatting
**ALWAYS format before committing:**
```bash
git clang-format
```

Configuration in `.clang-format`:
- 4-space indentation
- 120 column limit
- Pointer/reference alignment: `void * ptr`, `int & ref` (middle)

### Python
**ALWAYS use the virtual environment:**
```bash
source .venv/bin/activate
```

Configuration: `.flake8`, `pyrightconfig.json`

### Pre-commit Hooks
```bash
pre-commit run --all-files
```

## Architecture Overview

### Directory Structure
- `src/` - Core llama library implementation
  - `llama.cpp` - Main library (~8000 lines)
  - `llama-*.cpp` - Modular components (batch, context, grammar, sampling, vocab, etc.)
  - `models/*.cpp` - Per-architecture model implementations (100+ models)
- `include/llama.h` - Public C API (~2000 lines)
- `ggml/` - Core tensor library (vendored)
- `common/` - Shared utilities for examples and tools
- `tools/` - Executables (cli, server, quantize, perplexity, bench, etc.)
- `examples/` - 30+ example applications
- `tests/` - Test suite with CTest integration
- `scripts/` - CI and automation scripts
- `docs/` - Build guides and documentation

### Key Components

**Core Library (`src/`):**
- Model loading and architecture definitions (`llama-model.cpp`, `llama-arch.cpp`)
- Inference context management (`llama-context.cpp`)
- KV cache (`llama-kv-cache.cpp`)
- Tokenization and vocabulary (`llama-vocab.cpp`)
- Sampling strategies (`llama-sampling.cpp`)
- GGUF file I/O (`llama-io.cpp`, `llama-model-loader.cpp`)
- Per-model architecture implementations in `models/` subdirectory

**Common Utilities (`common/`):**
- Argument parsing (`arg.h`)
- Chat template parsing (`chat.h`, `chat-parser.h`)
- JSON schema to grammar conversion (`json-schema-to-grammar.h`)
- Sampling utilities (`sampling.h`)
- Console I/O (`console.h`)
- HTTP/download utilities (`http.h`, `download.h`)

**Primary Tools (`tools/`):**
- `llama-cli` - Interactive inference tool
- `llama-server` - OpenAI-compatible HTTP server
- `llama-quantize` - Model quantization
- `llama-perplexity` - Model quality evaluation
- `llama-bench` - Performance benchmarking
- `llama-imatrix` - Importance matrix generation
- `llama-cvector-generator` - Control vector generation

### Model Architecture System

Models are defined in two places:
1. Python conversion scripts (`convert_hf_to_gguf.py`, `gguf-py/gguf/constants.py`)
2. C++ implementation (`src/llama-arch.{h,cpp}`, `src/models/*.cpp`)

Each model architecture requires:
- Enum in `src/llama-arch.h`
- Tensor mapping in `src/llama-arch.cpp`
- Graph building implementation in `src/models/<arch>.cpp`

## Common Development Tasks

### Building the Project
```bash
cmake -B build
cmake --build build --config Release -j $(nproc)
```

### Running Tests
```bash
# All tests
ctest --test-dir build --output-on-failure -j $(nproc)

# Single test
./build/bin/test-tokenizer-0

# Server tests
cd tools/server/tests && source ../../../.venv/bin/activate && ./tests.sh
```

### Running Tools
```bash
# Interactive chat
./build/bin/llama-cli -m model.gguf -cnv

# Start server
./build/bin/llama-server -m model.gguf --port 8080

# Benchmark
./build/bin/llama-bench -m model.gguf

# Measure perplexity
./build/bin/llama-perplexity -m model.gguf -f dataset.txt
```

### Converting Models
```bash
# Convert from Hugging Face
python convert_hf_to_gguf.py path/to/hf/model

# Quantize
./build/bin/llama-quantize model-f16.gguf model-q4_0.gguf Q4_0
```

### Running CI Locally
```bash
mkdir tmp
bash ./ci/run.sh ./tmp/results ./tmp/mnt
```

## Important Conventions

### Naming
- Use `snake_case` for functions, variables, types
- Optimize for longest common prefix (e.g., `number_small`, `number_big` not `small_number`, `big_number`)
- Enum values: UPPER_CASE with enum name prefix (e.g., `LLAMA_VOCAB_TYPE_BPE`)
- Pattern: `<class>_<method>` where method is `<action>_<noun>`

### Code Style
- Avoid third-party dependencies
- Cross-platform compatibility is essential
- Avoid fancy STL, use basic `for` loops, minimize templates
- Use sized types in public API (`int32_t`, not `int`)
- Declare structs: `struct foo {}` (not `typedef struct`)
- Tensors are row-major: dim 0 = columns, 1 = rows, 2 = matrices
- Matrix multiplication: `C = ggml_mul_mat(ctx, A, B)` means C^T = AB^T

### File Organization
- C/C++ files: lowercase with dashes (e.g., `llama-vocab.cpp`)
- Headers use `.h` extension
- Python files: lowercase with underscores

### Git Workflow
- Never commit build artifacts (`build/`, `*.o`, `*.gguf`)
- Create feature branches from `master`
- Main branch for PRs: `master`

## Model Support

The codebase supports 100+ model architectures including:
- Text models: LLaMA, Mistral, Mixtral, Gemma, Qwen, Phi, GPT-2, Falcon, Mamba, and many more
- Multimodal models: LLaVA, MiniCPM, Qwen2-VL, etc.

See `src/models/` for individual implementations. When adding new model support, follow the guide in `docs/development/HOWTO-add-model.md`.

## Backend Support

Multiple compute backends can be built simultaneously:
- CPU (AVX/AVX2/AVX512, NEON, RVV optimizations)
- CUDA (NVIDIA GPUs)
- Metal (Apple Silicon)
- Vulkan (cross-platform GPU)
- HIP (AMD GPUs)
- SYCL (Intel GPUs)
- CANN (Ascend NPUs)
- MUSA (Moore Threads GPUs)

Use `--device` flag to select backend at runtime. Use `--list-devices` to see available devices.

## Key Files

- `include/llama.h` - Public C API
- `src/llama.cpp` - Main library implementation
- `src/llama-arch.{h,cpp}` - Model architecture definitions
- `gguf-py/gguf/constants.py` - GGUF format definitions
- `convert_hf_to_gguf.py` - Model conversion script
- `CMakeLists.txt` - Build configuration
- `.clang-format` - C++ formatting rules
- `CONTRIBUTING.md` - Detailed contribution guidelines

## Performance Notes

- Use ccache for faster recompilation: `apt install ccache` or `brew install ccache`
- Parallel builds significantly reduce build time: use `-j $(nproc)`
- For CPU inference, consider BLAS acceleration (OpenBLAS, Accelerate, oneMKL)
- GPU backends (CUDA, Metal) dramatically improve performance for large models
- Use quantization for memory-constrained environments

## Python Environment

The repository includes a `.venv` virtual environment with dependencies for:
- Server unit tests (pytest, aiohttp)
- Model conversion (torch, transformers, gguf package)
- Linting and type checking (flake8, pyright)

Always activate before Python operations:
```bash
source .venv/bin/activate
```
