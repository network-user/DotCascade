# DotCascade

<p>
  <img src="https://img.shields.io/badge/Runtime-C%2B%2B17-00599C?style=flat" alt="Runtime: C++17" />
  <img src="https://img.shields.io/badge/Platform-macOS_arm64_%7C_Windows_x64_%7C_Linux_x64_%7C_WebAssembly-555555?style=flat" alt="Platforms: macOS arm64, Windows x64, Linux x64 and WebAssembly" />
  <img src="https://img.shields.io/badge/Category-local_speech_stack-6b7280?style=flat" alt="Category: local speech stack" />
  <!-- loc:start --><img src="https://img.shields.io/badge/lines_of_code-214614-lightgrey?style=flat" alt="214614 lines of code" /><!-- loc:end -->
</p>

<img src="docs/cover.svg" width="720" alt="DotCascade, speech tools and a C API" />

English · [日本語](README.ja.md)

DotCascade combines the `speech.cpp` engine with a local Python voice assistant. The C++ core exposes the `speech` CLI and `libspeech` C API for synthesis, recognition, and audio processing.

## What it contains

- **CLI**: `speech` provides commands for synthesis, recognition, audio analysis, dialogue, and model management.
- **Models**: the catalog fetches model files by name, with each `speech` model and its codec in one GGUF file.
- **Server**: `speech serve` exposes OpenAI-compatible audio endpoints, Realtime transcription, and a browser page.
- **Integrations**: `libspeech` exposes a C API, while `speech worker` serves JSON Lines requests to programs.
- **Local app**: `app/server.py` hosts a voice-assistant page on loopback and forwards speech requests to `speech serve`.
- **Browser**: the WebAssembly build runs Silero VAD in web pages.

<img src="docs/readme/inside.svg" width="720" alt="DotCascade capability map" />

## Run

Build from source with CMake 3.20 or later and the `ggml` submodule:

```sh
git clone --recurse-submodules https://github.com/network-user/DotCascade.git
cd DotCascade
cmake -B build
cmake --build build --config Release -j
```

The build produces the `speech` executable and `libspeech`. [docs/install.md](docs/install.md) lists platform requirements and other build options.

## Commands

| Task | Command |
|---|---|
| Open the built-in page | `speech serve --open` |
| Synthesize speech | `speech tts qwen3-tts-0.6b --voice ryan -o hello.wav "Hello."` |
| Transcribe a file | `speech asr qwen3-asr-0.6b hello.wav` |
| List or fetch models | `speech models`, `speech pull MODEL` |
| Start the local app's speech server | `speech serve --port 8091` |
| Start the local app | `python app/server.py` |
| Run a JSON Lines worker | `speech worker MODEL` |

The local app listens on `127.0.0.1:8765` and expects its speech server at `127.0.0.1:8091`.

## Stack

<p>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17" />
  <img src="https://img.shields.io/badge/CMake-064F8C?style=for-the-badge&logo=cmake&logoColor=white" alt="CMake" />
  <img src="https://img.shields.io/badge/ggml-555555?style=for-the-badge" alt="ggml" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
</p>

## Checks

Run `python3 checks/run.py <family> --devices cpu,gpu` after supplying the model weights and reference dumps, which are not stored in the repository.

## Architecture

The C++ library handles model inference through the public C API. The CLI, server, and worker use the same API.

```text
DotCascade/
├── app/                  Python voice-assistant UI and API
├── include/speech.h      public C API
├── src/
│   ├── api/
│   ├── common/
│   ├── engines/
│   └── families/
├── tools/
│   ├── catalog/
│   ├── cli/
│   ├── common/
│   ├── server/
│   └── worker/
├── wasm/                 browser modules and page
├── checks/               model checks against reference dumps
├── docs/                 user docs and architecture decisions
├── skills/               repository workflows
└── ggml/                 git submodule
```

- Each `speech` model is stored in one GGUF file that includes its codec.
- The model library does not access the network; the CLI catalog downloads model files.
- Each model family declares the options its engine accepts, and the API validates requests against that declaration.
- The server handles one request at a time per loaded model.
- The WebAssembly build includes Silero VAD by default.

## License

The `speech.cpp` code is distributed under the MIT License ([LICENSE](LICENSE)). Model weights have separate terms listed in [docs/models.md](docs/models.md#licenses).