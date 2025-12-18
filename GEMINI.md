# Gemini Code Assistant Context

This document provides a comprehensive overview of the `llama.cpp` project, its architecture, and development conventions to assist Gemini in understanding and contributing to the project.

## Project Overview

`llama.cpp` is a C/C++ project for performing inference with Large Language Models (LLMs). Its main goal is to enable LLM inference with minimal setup and state-of-the-art performance on a wide range of hardware, both locally and in the cloud.

### Key Features:

*   **High Performance:** Optimized for various architectures, including Apple Silicon (ARM NEON, Accelerate, and Metal), x86 (AVX, AVX2, AVX512), and RISC-V.
*   **Quantization:** Supports various integer quantization levels (1.5-bit to 8-bit) for faster inference and reduced memory usage.
*   **GPU Acceleration:** Supports multiple GPU backends, including:
    *   NVIDIA GPUs (CUDA)
    *   AMD GPUs (HIP)
    *   Apple Silicon (Metal)
    *   Intel GPUs (SYCL)
    *   Vulkan
    *   Ascend NPUs (CANN)
    *   Adreno GPUs (OpenCL)
*   **Cross-Platform:** Can be built on Linux, macOS, and Windows.
*   **Tools:** Includes a variety of tools for interacting with LLMs, such as a command-line interface (`llama-cli`), an OpenAI-compatible HTTP server (`llama-server`), and benchmarking tools.

### Architecture

The project is structured as follows:

*   `src/`: Contains the core C/C++ source code for the `llama` library.
    *   `llama.cpp`: Implements the public API of the library.
    *   `llama-model.cpp`, `llama-context.cpp`, `llama-sampling.cpp`: Core components for model loading, context management, and sampling.
*   `ggml/`: Contains the `ggml` tensor library, which is a dependency of `llama.cpp`.
*   `common/`: Contains common utility code used by the examples and tools.
*   `tools/`: Contains various command-line tools.
    *   `cli/`: Source for `llama-cli`.
    *   `server/`: Source for `llama-server`.
*   `examples/`: Contains example code demonstrating how to use the `llama` library.
*   `docs/`: Contains documentation, including build instructions and backend-specific information.
*   `CMakeLists.txt`: The main CMake build script.

## Building and Running

### Building the Project

The project is built using CMake. The following commands build the project in release mode:

```bash
cmake -B build
cmake --build build --config Release
```

To enable specific backends, use the following CMake flags:

*   **CUDA:** `-DGGML_CUDA=ON`
*   **Metal:** Enabled by default on macOS.
*   **Vulkan:** `-DGGML_VULKAN=ON`
*   **SYCL:** `-DGGML_SYCL=ON`
*   **HIP:** `-DGGML_HIP=ON`
*   **CANN:** `-DGGML_CANN=ON`
*   **OpenCL:** `-DGGML_OPENCL=ON`

### Running the Tools

The built binaries are located in the `build/bin` directory.

#### `llama-cli`

The `llama-cli` tool can be used to run inference with a model.

**Example:**

```bash
./build/bin/llama-cli -m models/7B/ggml-model-q4_0.gguf -p "Hello, my name is"
```

#### `llama-server`

The `llama-server` tool starts an OpenAI-compatible HTTP server.

**Example:**

```bash
./build/bin/llama-server -m models/7B/ggml-model-q4_0.gguf
```

## Development Conventions

*   **Code Style:** The project follows a consistent C/C++ code style. Refer to the existing code for guidance.
*   **CMake:** The project uses CMake for building and managing dependencies. Changes to the build process should be made in the `CMakeLists.txt` files.
*   **Backends:** New features and optimizations should be implemented in a way that is compatible with the existing backend architecture.
*   **Testing:** The project has a `tests` directory, but it is not clear how to run the tests.
*   **Contributions:** The `CONTRIBUTING.md` file provides guidelines for contributing to the project.
