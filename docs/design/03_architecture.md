# 03_architecture — seimon

> 記入ガイド: 常に最新のシステム構成・依存ルール・セキュリティ境界・設計判断（ADR メモ）を保つ正本。

## 1. 技術スタック・前提

* **プリセット**: `python-uv`
* **言語 / ランタイム**: Python 3.11+（`uv` 0.8.0+ 管理、`src` レイアウト）
* **リンター / フォーマッター**: `ruff format --check .` / `ruff check .`（`uv run --group reifu-verify` 経由）
* **デスクトップ GUI**: Python 標準ライブラリ `tkinter`（WebView 不使用）
* **補助 CLI**: Python 標準ライブラリ `argparse`
* **音声録音 / 再生**: `sounddevice` + `numpy` + Python 標準 `wave`（通常依存）
* **ML 学習 / 評価（optional extra: `[project.optional-dependencies].train` / `slow`）**: `torch`, `transformers`, `peft`, `datasets`, `accelerate`, `soundfile`（ローカル RTX 3090 での LoRA 学習・推論時のみ導入。通常起動・録音・Colab エクスポート・軽量テストでは不要）
* **データストア / 外部連携**: ローカルファイルのみ（JSON / CSV / WAV / ipynb）。Google Drive 連携はローカル出力物をユーザーが `MyDrive/` へ配置する方式とし、外部ネットワーク API・認証トークンを持たない。
* **テストフレームワーク**: `pytest`（`reifu-verify` グループ。重い実機テストは `@pytest.mark.slow` に分離）

## 2. コンポーネント分割と依存方向

共通アーキテクチャ規約（`docs/design/04_architecture_rules.md`）の「言語標準レイアウト × 3 層（Presentation → Core ← Infra）と機能ごとの縦割り」に従う。配置ルールは同規約「D. Python」を採用する。

```text
Presentation（cli/, gui/, __main__.py）
      │
      ▼
Core（features/*/model.py, features/*/service.py）  ←──  Infra（features/*/repository.py）
```

### 機能縦割り（`src/seimon/features/`）一覧

| 機能 (`features/<name>/`) | Presentation (`cli/`, `gui/`) | Core (`model.py`, `service.py`) | Infra (`repository.py`) |
| :---- | :---- | :---- | :---- |
| **`script`** | 台本インポート・プロジェクト作成/一覧 UI・`init`/`status` コマンド | 台本パーサ（`.txt`/`.csv`/`.jsonl`）・テキスト正規化・`Project`/`Utterance` モデル・進捗集計 | 台本ファイル読み込み・`project.json` の原子的読み書き |
| **`recording`** | 録音開始/停止・再生・個別録り直し・スキップ UI・`record` コマンド | 録音セッション状態機械・リテイク更新・WAV メタデータ（16kHz/1ch/16bit/0.2〜30s）検証 | `sounddevice` + `numpy` での録音/再生・`wave` による一時ファイル経由の原子的 WAV 保存・削除 |
| **`export`** | エクスポート先選択・実行 UI・`export` コマンド | `train`/`validation` 決定論的分割・`metadata.csv` 生成・`train_config.json` / `train_colab.ipynb`（nbformat v4 JSON）生成 | `whisper_lora/` ディレクトリ作成・WAV コピー・CSV/JSON/ipynb 書き出し |
| **`training`** | ローカル学習設定・実行・ログ表示 UI・`train` コマンド | `TrainConfig` バリデーション・データセット件数/パス計画・LoRA 設定組み立て（`torch` 等非依存） | `torch`/`transformers`/`peft`/`datasets` による Whisper LoRA 学習・アダプタ保存・マージ済み HF モデル保存 |
| **`conversion`** | GGUF 自動変換チェックボックス・既存モデル変換ボタン・`convert` コマンド | HF Config→GGUF メタデータ/`GgmlHParams` 変換・GGUF/GGML テンソル名マッピング・FP16 対象判定・tokenizer.json 抽出 | 純 Python + `numpy` による `.safetensors` 読み込み・Slaney mel filterbank 生成・原子的 GGUF v3 (`.gguf`) / GGML (`.bin`) 書き出し（`pytorch_model.bin` 時のみ `torch` 遅延 import） |
| **`ju_import`** | 「ju から取り込む」「ju データから新規作成」と確認のダイアログ・`import-ju` コマンド | `ju_manifest.jsonl` の行ごとの検証・`source_id` によるマージの計画（追加・文言の更新・飛ばす）・新しい `id` の採番 | 入力フォルダの境界検査つきの manifest・WAV の読み込み・音声のコピーと `project.json` の 1 回の原子的な書き込み（`updated_at` の確認、失敗時の後片付け） |
| **`evaluation`** | 評価実行・CER 比較表表示 UI・`eval` コマンド | 文字起こしテキスト正規化（空白/句読点オプション）・レーベンシュタイン距離による CER 算出・比較集計 | HF Whisper パイプラインによる文字起こし推論・`eval_report.json` 保存 |

### 共通基盤（`src/seimon/shared/`）

2 つ以上の機能が共有する純粋な基盤のみを配置し、業務ロジックは置かない。なお、`path_guard.py` と `manifest_io.py` はファイルシステム操作を含む Infra 向け基盤であるため、Core 層（`features/*/service.py`, `features/*/model.py`）からの import を禁止する。

* `errors.py`: ドメイン例外階層（終了コード 1, 3, 4, 5 に対応）
* `path_guard.py`: ルートディレクトリ境界検証（`resolve()` 後の containment チェック、シンボリックリンク／ジャンクション脱出（`is_link_or_junction` / `reject_links_under` / `resolve_guarded_child` による途中リンク拒否を含む）・`..`・NUL バイト拒否、Infra 層専用）
* `clock.py`: `Clock` プロトコルとシステム実装（テスト時は偽時計 `FakeClock` を注入し実時間を待たない）
* `manifest_io.py`: UTF-8（BOM なし）・LF 統一の JSON 原子的読み書きヘルパー（Infra 層専用）

### Presentation 層（`src/seimon/gui/` と `src/seimon/cli/`）の責務

* `gui/`: `tkinter` ウィンドウ・ウィジェット・イベントハンドラのみ。録音・再生・学習・評価などのブロッキング処理はバックグラウンドスレッド（`threading.Thread`）で実行し、進捗・完了通知は `root.after(...)` 経由で UI スレッドへ返す。業務ロジックやファイル直接操作は書かず、Core と Infra を DI で繋いだコントローラ経由で呼び出す。
* `cli/`: `argparse` のサブコマンド定義と標準出力整形、終了コード変換のみ。

### 依存方向テスト（`tests/test_architecture.py`）

`docs/design/04_architecture_rules.md` §5 D に基づき、標準ライブラリの `ast` を用いて以下を強制検査する（`@pytest.mark.slow` は付けない）：

1. **Core 検査対象**: `src/seimon/features/*/service.py`, `src/seimon/features/*/model.py`（および `core/**/*.py` がある場合はそれも対象）。検査対象合計 0 件で失敗させる。
2. **Core 禁止 import**: `os`, `sys`, `subprocess`, `pathlib`, `shutil`, `io`, `socket`, `http`, `urllib`, `sqlite3`, `requests`, `httpx`, `argparse`, `click`, `typer`, `importlib`, `tkinter`, `sounddevice`, `numpy`, `wave`, `torch`, `transformers`, `peft`, `datasets`, `accelerate` と各サブモジュール、およびプロジェクト内の `cli`, `gui`, 各機能の `repository.py`, `seimon.shared.path_guard`, `seimon.shared.manifest_io`。組み込み関数 `print(...)`, `open(...)`, `__import__(...)` の直接呼び出しも禁止。
3. **Presentation 検査対象**: `src/seimon/cli/**/*.py`, `src/seimon/gui/**/*.py`。
4. **Presentation 禁止 import**: `sqlite3`, `subprocess`, `torch`, `transformers`, `peft`, `datasets`, `accelerate`, `sounddevice` と各サブモジュール（必ず Infra を通す）。

## 3. ディレクトリ構成

```text
seimon/
├── CORE.md                      # 全エージェント共通の行動規範
├── CLAUDE.md                    # Claude Code の入口
├── AGENTS.md                    # Codex CLI の入口
├── GEMINI.md                    # Gemini CLI の入口
├── .reifu.jsonc                 # reifu 設定
├── pyproject.toml               # uv パッケージ定義（Phase 1 で作成）
├── uv.lock                      # ロックファイル（Phase 1 で作成）
├── docs/
│   ├── agents/
│   │   └── agy.md               # Antigravity の入口ソース
│   ├── design/
│   │   ├── 01_project_overview.md
│   │   ├── 02_data_modeling.md
│   │   ├── 03_architecture.md
│   │   └── 04_architecture_rules.md  # 共通規約（変更禁止）
│   ├── prompts/
│   └── specs/
│       ├── README.md
│       ├── 001_initial_mvp.md
│       └── 002_ju_import.md
├── prompts/
│   ├── README.md
│   ├── phase0.md
│   ├── add_feature.md
│   ├── review.md
│   ├── spec_review.md
│   └── phases/
├── src/
│   └── seimon/
│       ├── __init__.py
│       ├── __main__.py          # 【1層目・入口】DI 組み立て・CLI/GUI 起動
│       ├── cli/                 # 【1層目】argparse サブコマンド定義
│       ├── gui/                 # 【1層目】tkinter デスクトップ GUI
│       ├── features/
│       │   ├── script/          # 台本取り込み・project.json 管理
│       │   ├── recording/       # 録音・再生・個別録り直し・WAV 検証
│       │   ├── export/          # whisper_lora/ 出力・Colab ipynb 生成
│       │   ├── training/        # ローカル Whisper LoRA 学習・マージ
│       │   ├── conversion/      # HF Whisper → GGUF (.gguf) / GGML (.bin) 変換
│       │   ├── evaluation/      # 文字起こし・CER 計算・比較評価
│       │   └── ju_import/       # ju の書き出しフォルダの取り込み・マージ
│       └── shared/              # errors, path_guard, clock, manifest_io
└── tests/
    ├── test_architecture.py     # AST による依存方向検査（必須・軽量）
    └── ...                      # 単体・結合・セキュリティテスト（実機用は @pytest.mark.slow）
```

## 4. セキュリティ境界・環境差異

* **ファイル操作境界**:
  * プロジェクト内の音声読み書き・削除・エクスポート出力・モデル保存はすべて `shared/path_guard.py` 経由でベースディレクトリ配下であることを検証する。
  * 読み込み専用ユーザー指定ファイル（入力台本・外部参照 JSON）も、存在チェック・UTF-8 検証・サイズ上限チェック（例: 台本 10MB 上限）を通して読み込む。
  * シンボリックリンクによるルート外脱出および `..` による親ディレクトリ参照を拒否する。
  * ju の書き出しフォルダ（`import-ju`）は読み込み専用の入力として扱い、manifest は `resolve_guarded_child`、音声は `file_name == "audio/<id>.wav"` の完全一致と `WavRepository.read_wav` の境界検査を通して読む。プロジェクトへの書き込みは `write_wav_atomic`（書き先が存在しないことを先に確認。`os.replace` で既存を置き換えるため）と `write_json_atomic` 1 回に限る。
  * GUI のコントローラはメモリ上の `Project` を保存するため、`project.json` を変える処理（ju の取り込みなど）は、GUI ではディスクから読み直した内容に対して行い、反映後にコントローラの `Project` を置き換える。GUI で開いているプロジェクトへの CLI からの並行書き込みは保護しない（利用者が開き直す）。
  * `train_colab.ipynb` 生成時は `drive_root` 等をバリデーションのうえ `json.dumps()` で埋め込み、生文字列補間によるコードインジェクションを防止する。
* **OS / Colab 環境差異**:
  * Windows のパス区切り `\` が `metadata.csv` や `project.json` に混入しないよう、相対パス記録は必ず `.as_posix()` で `/` に統一する。
  * 生成するすべてのテキスト・CSV・JSON・`.ipynb` は UTF-8（BOM なし）・LF（`\n`）で書き出す。
  * `sounddevice` は PortAudio 未導入環境（CI / ヘッドレス等）での import 時クラッシュを防ぐため、`features/recording/repository.py` の `SoundDeviceAudioDevice` メソッド内で遅延 import し、`OSError` / `ImportError` を `AudioDeviceError`（終了コード `4`）へ変換する。
  * GUI のヘッドレス環境（CI やディスプレイなし環境）でもインポート時にクラッシュしないよう、GUI フレームワーク `tkinter` の起動とウィンドウ生成は実行時のみに行い、ロジックテストはモック可能にする。
* **機密保護**:
  * Hugging Face トークンや Google Drive 認証情報を設定ファイル・コード・ログに保存しない。

## 5. テスト戦略

1. **単体テスト（軽量・`-m "not slow"`）**:
   * Core 層（台本パース、状態遷移、リテイク回数管理、WAV ヘッダ検証、決定論的 split、`metadata.csv` / `train_colab.ipynb` 構造生成、CER レーベンシュタイン計算、`TrainConfig` バリデーション）を実ファイル・実デバイス・ML モデルなしでテストする。
   * 偽時計 `FakeClock` を注入し、`time.sleep` や実時間待機を一切行わない。
2. **結合 / セキュリティテスト（軽量・`-m "not slow"`）**:
   * `tmp_path` + フェイク音声デバイス（`FakeAudioDevice`）を用いて `init → record → retake → export` の一連フローと原子的ファイル置換（録音失敗時に旧 WAV が壊れないこと）を検証する。
   * パストラバーサル・シンボリックリンク脱出・NUL バイト・不正 WAV・破損台本の拒否をテストする。
   * `training` / `evaluation` は Fake Trainer / Fake Transcriber を注入した結合テスト（GUI/CLI 経由のフロー・終了コード・レポート生成）を軽量テストで担保する。
   * GUI はコントローラ/Presenter 層または仮想コールバックでボタン操作〜状態更新を検証し、ヘッドレス環境でも落ちないテスト設計にする。
3. **実機スローテスト（`@pytest.mark.slow`）**:
   * `--extra slow` 環境にて実際の `transformers` / `peft` を用いた極小モデルでの LoRA 学習・マージ・推論スモークテストを行う。
4. **依存方向・品質検査（`reifu hook verify`）**:
   * `tests/test_architecture.py`、`ruff format --check .`、`ruff check .`、`pytest -m "not slow"` を全フェーズ完了条件とする。

## 6. 設計判断・ハマりどころメモ（ADR）

* `2026-12-06`: **デスクトップ UI に Python 標準 `tkinter` を採用** — ユーザー要望「Python でグラフィカルなやつ、Web ビューまではいらない」に合わせ、追加バイナリやブラウザランタイム不要で軽量・高速に起動できる `tkinter` を採用。Core 層から完全分離し将来他 UI へ差し替え可能な構成とする。
* `2026-12-06`: **ML 依存（`torch`/`transformers`/`peft`/`datasets`/`accelerate`）を optional extra（`train` / `slow`）に分離** — 録音専用 PC での軽量導入を可能にし、`reifu-verify` の隔離実行テストを数秒以内に保つため。Infra 層でのみ遅延/限定 import する。
* `2026-12-06`: **エクスポート構造に `whisper_lora/dataset/metadata.csv` + `dataset/audio/001.wav` を採用** — ユーザー指定レイアウトに準拠しつつ、`datasets.load_dataset("audiofolder", data_dir="dataset")` と互換を持たせ、Google Drive `MyDrive/whisper_lora/` へそのままアップロードして `train_colab.ipynb` で学習可能にした。
* `2026-12-06`: **音声仕様を 16kHz / モノラル / 16-bit PCM WAV・0.2〜30.0 秒に固定** — Whisper の入力仕様と 30 秒コンテキスト窓に一致させ、学習時のリサンプリング誤差・切り詰め事故を防ぐため。
* `2026-12-06`: **ローカル学習のデータ読み込みで `datasets` の音声自動デコード（`torchcodec`）を回避** — `datasets>=4` の `Audio` デコードは `torchcodec` とシステム FFmpeg に依存し Windows 等の標準 `uv sync --extra train` 環境で失敗するため、検証済み 16kHz/mono/16-bit PCM WAV を `Dataset.from_list` + 標準 `wave` / `numpy` で直接 float32 波形へデコードする。
* `2026-12-06`: **CER 評価を純粋 Python レーベンシュタイン距離 + NFKC 正規化で実装し、`outputs/dataset/` 未生成時は `project.json` から決定論分割へフォールバック** — Core 層の外部 ML 依存ゼロを維持しつつ、空 `reference` でのゼロ除算回避と `export`/`train` との split 一貫性を保証する。推論バックエンド（`torch` / `transformers` / `soundfile`）は `features/evaluation/repository.py` 内で遅延 import とし、未導入時は終了コード `5` を返す。
* `2026-12-07`: **HF Whisper → GGUF v3 (`.gguf`, Hex / `transcribe.cpp` 用) および GGML (`.bin`, `whisper.cpp` 用) 変換を純 Python + `numpy` で実装** — Hex 等の `transcribe.cpp` バックエンドが要求する `general.architecture="whisper"`・`stt.whisper.*`・`stt.frontend.*`・`tokenizer.ggml.*`・`enc.*`/`dec.*` レイアウトの GGUF v3 書き出し（32 バイトアラインメント・バルク KV 末尾配置・2 パス streaming 書き出し）を外部 `gguf` / `torch` / `transformers` なしで実装し、`whisper.cpp` 向け GGML `.bin` 出力も `--format ggml` で維持した（`pytorch_model.bin` フォールバック時のみ `torch` を遅延 import）。
