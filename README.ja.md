# DotCascade

<p>
  <img src="https://img.shields.io/badge/Runtime-C%2B%2B17-00599C?style=flat" alt="Runtime: C++17" />
  <img src="https://img.shields.io/badge/Platform-macOS_arm64_%7C_Windows_x64_%7C_Linux_x64_%7C_WebAssembly-555555?style=flat" alt="Platforms: macOS arm64, Windows x64, Linux x64 and WebAssembly" />
  <img src="https://img.shields.io/badge/Category-local_speech_stack-6b7280?style=flat" alt="Category: local speech stack" />
  <!-- loc:start --><img src="https://img.shields.io/badge/lines_of_code-214614-lightgrey?style=flat" alt="214614 lines of code" /><!-- loc:end -->
</p>

<img src="docs/cover.svg" width="720" alt="DotCascade、音声ツールと C API" />

[English](README.md) · 日本語

DotCascade は `speech.cpp` エンジンとローカルの Python 音声アシスタントを組み合わせます。C++ コアは `speech` CLI と `libspeech` C API を提供し、音声合成、認識、音声処理を実行します。

## 含まれる機能

- **CLI**: `speech` は音声合成、認識、音声分析、対話、モデル管理のコマンドを提供します。
- **モデル**: モデルカタログは名前を指定して、codec を含む `speech` モデルの GGUF ファイルを取得します。
- **サーバー**: `speech serve` は OpenAI 互換の音声エンドポイント、Realtime 文字起こし、ブラウザページを提供します。
- **連携**: `libspeech` は C API を提供し、`speech worker` は JSON Lines のリクエストをプログラムに渡します。
- **ローカルアプリ**: `app/server.py` はループバック上で音声アシスタントのページを提供し、音声リクエストを `speech serve` に転送します。
- **ブラウザ**: WebAssembly ビルドは Web ページで Silero VAD を実行します。

<img src="docs/readme/inside.svg" width="720" alt="DotCascade の機能マップ" />

## 実行

CMake 3.20 以降と `ggml` サブモジュールを使ってソースからビルドします:

```sh
git clone --recurse-submodules https://github.com/network-user/DotCascade.git
cd DotCascade
cmake -B build
cmake --build build --config Release -j
```

ビルドすると `speech` 実行ファイルと `libspeech` が作成されます。[docs/install.md](docs/install.md) に各プラットフォームの要件と追加のビルド方法があります。

## コマンド

| 用途 | コマンド |
|---|---|
| ブラウザページを開く | `speech serve --open` |
| 音声を合成する | `speech tts qwen3-tts-0.6b --voice ryan -o hello.wav "Hello."` |
| 音声ファイルを文字起こしする | `speech asr qwen3-asr-0.6b hello.wav` |
| モデルを一覧・取得する | `speech models`、`speech pull MODEL` |
| ローカルアプリ用サーバーを起動する | `speech serve --port 8091` |
| ローカルアプリを起動する | `python app/server.py` |
| JSON Lines worker を実行する | `speech worker MODEL` |

ローカルアプリは `127.0.0.1:8765` で待ち受け、`127.0.0.1:8091` の音声サーバーを使います。

## 技術スタック

<p>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17" />
  <img src="https://img.shields.io/badge/CMake-064F8C?style=for-the-badge&logo=cmake&logoColor=white" alt="CMake" />
  <img src="https://img.shields.io/badge/ggml-555555?style=for-the-badge" alt="ggml" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
</p>

## チェック

`python3 checks/run.py <family> --devices cpu,gpu` はモデルの各段階を参照ダンプと比較しますが、モデルの重みと参照ダンプはリポジトリに含まれません。

## アーキテクチャ

C++ ライブラリが公開 C API を通じてモデルを実行します。CLI、サーバー、worker は同じ API を使います。

```text
DotCascade/
├── app/                  Python 音声アシスタントの UI と API
├── include/speech.h      公開 C API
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
├── wasm/                 ブラウザ用モジュールとページ
├── checks/               参照ダンプとのモデル検証
├── docs/                 ユーザー向け文書と設計記録
├── skills/               リポジトリの作業手順
└── ggml/                 Git submodule
```

- `speech` の各モデルは codec を含む1つの GGUF ファイルに保存されます。
- モデルライブラリはネットワークにアクセスせず、CLI のカタログがモデルを取得します。
- 各モデルファミリーは対応するオプションを宣言し、API はその宣言に基づいてリクエストを検証します。
- サーバーはロードしたモデルごとに一度に1件のリクエストを処理します。
- WebAssembly ビルドには既定で Silero VAD が含まれます。

## ライセンス

`speech.cpp` のコードは MIT ライセンスです([LICENSE](LICENSE))。モデルの重みには個別の条件があり、[docs/models.md](docs/models.md#licenses) に記載されています。