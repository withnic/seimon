# Phase 1: プロジェクト初期化・共通基盤・台本取り込み（`init` / `status`）

## 1. 参照ドキュメント
実装前に必ず以下を読み込むこと:
* `CORE.md`
* `docs/design/01_project_overview.md`
* `docs/design/02_data_modeling.md`
* `docs/design/03_architecture.md`
* `docs/design/04_architecture_rules.md`
* `docs/specs/001_initial_mvp.md`

## 2. 前フェーズからの引き継ぎ
* Phase 0 で全体設計書と初回仕様書が確定済み（`pyproject.toml` はまだ存在しない）。
* 本フェーズでは **uv パッケージの初期セットアップ**、**AST 依存方向テスト**、**共通基盤**、**台本取り込み＆プロジェクト管理（`features/script/` + `cli/`）** を実装する。

## 3. 今回の実装タスク

### 3.1 初期セットアップ（同一作業単位で実施）
`CORE.md` Development commands および `prompts/phase0.md` 補足に従い、以下を順番に実施する:
1. 対象ディレクトリと祖先の `[tool.uv.workspace]`・`members`・`exclude` を確認し、共有ワークスペースのルートまたはメンバーならそこで止める。独立していて `pyproject.toml` がなければ `uv init --package --no-workspace --author-from none .` を実行する（既に存在する場合は再初期化せず不足分のみ追記する）。
2. `pyproject.toml` に以下を整える:
   * `requires-python = ">=3.11"`
   * `[project.optional-dependencies]` に `train`（`torch`, `transformers`, `peft`, `datasets`, `accelerate`, `soundfile`）および `slow`（同上相当、実機テスト用）を定義する（通常依存や `reifu-verify` グループには入れない）。
   * `[tool.pytest.ini_options]` に `markers = ["slow: 実モデル・GPU・ネットワーク・長時間のテスト"]` を登録する。
   * `[tool.ruff]` の基本設定を置く（検査を緩める設定は禁止）。
3. `uv add --project . --no-sync --group reifu-verify ruff pytest` で軽量ツールを `reifu-verify` グループに登録する。
4. `src/seimon/__main__.py` を作成し、`cli` を呼び出す薄い入口にする。
5. `tests/test_architecture.py` を作成する（後述 §3.2）。
6. `uv lock --project .` でロックファイルを作成し、`uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify python -m seimon --help` で起動を確認する。

### 3.2 依存方向検査テスト（`tests/test_architecture.py`）
`docs/design/04_architecture_rules.md` §5 D および `docs/design/03_architecture.md` §2 に準拠し、標準ライブラリの `ast` のみで以下を検査する（`@pytest.mark.slow` は付けない）:
* プロジェクトルートは `Path(__file__).resolve().parents[1]`、パッケージルートは `src/seimon/`。パッケージルート不在、または Core と CLI/GUI 検査対象の合計が 0 件なら失敗させる。
* Core 検査対象: `src/seimon/features/*/service.py`, `src/seimon/features/*/model.py`（および `core/**/*.py`）。
* Core 禁止 import: `os`, `sys`, `subprocess`, `pathlib`, `shutil`, `io`, `socket`, `http`, `urllib`, `sqlite3`, `requests`, `httpx`, `argparse`, `click`, `typer`, `importlib`, `tkinter`, `sounddevice`, `numpy`, `wave`, `torch`, `transformers`, `peft`, `datasets`, `accelerate` と各サブモジュール、およびプロジェクト内の `cli`, `gui`, 各機能の `repository.py`, `seimon.shared.path_guard`, `seimon.shared.manifest_io`。
* Core 禁止組み込み呼び出し: `print(...)`, `open(...)`, `__import__(...)`。
* Presentation 検査対象: `src/seimon/cli/**/*.py`, `src/seimon/gui/**/*.py`。
* Presentation 禁止 import: `sqlite3`, `subprocess`, `torch`, `transformers`, `peft`, `datasets`, `accelerate`, `sounddevice` と各サブモジュール。
* `as` 別名・相対 import を解決して検査し、違反時はルート相対パス・行番号・禁止対象を報告する。

### 3.3 共通基盤（`src/seimon/shared/`）
2 つ以上の機能で使う基盤のみ配置する（業務ロジックは置かない）:
* `errors.py`: `SeimonError`（基底、`exit_code` 属性）、`ValidationError`（終了コード `1`）、`SecurityBoundaryError`（終了コード `3`）、`AudioDeviceError`（終了コード `4`）、`TrainingRuntimeError`（終了コード `5`）。
* `path_guard.py`: NUL バイト拒否、`..` 拒否、`resolve()` によるルートディレクトリ内 containment 検証（シンボリックリンク脱出拒否）、安全なファイル名サニタイズ。
* `clock.py`: `Clock` プロトコル（`now_iso() -> str` 等）と `SystemClock` 実装（実時間待機なし・テストで `FakeClock` に差し替え可能）。
* `manifest_io.py`: UTF-8（BOM なし）・LF（`\n`）統一の JSON 原子的読み書き（一時ファイルへ書き込んでから `os.replace`）。

### 3.4 台本取り込み・プロジェクト管理（`src/seimon/features/script/`）
* `model.py`: `AudioSpec`（16000 Hz / 1 ch / 2 bytes）、`UtteranceStatus`（`pending` / `recorded` / `skipped`）、`Utterance`、`Project`、`ProjectStatusSummary`（総数・録音済み・未録音・スキップ数・合計秒数）。
* `service.py`:
  * `.txt`（空行と `#` 開始行スキップ）、`.csv`（`text` または `transcription` 列必須）、`.jsonl`（`text` または `transcription` キー必須）のパース。
  * 制御文字除去・前後空白正規化・長さ検証（1〜500 文字）・0 件台本拒否・ゼロ埋め連番 ID 採番（`001`, `002`, ...、1000 件以上は桁数揃え）。
  * `Project` 生成と `ProjectStatusSummary` 算出。
* `repository.py`: UTF-8（BOM あり入力は先頭 BOM 除去可、非 UTF-8 拒否）での台本読み込み（サイズ上限 10MB）、`project.json` の原子的読み書き（`audio/` ディレクトリ作成含む）。`init` 時に既存の `project.json` がある場合は上書きせず `ValidationError` で拒否し、`project.json` 読み込み時は `version == 1`・ID 重複・不正 `status`・`audio_relpath` の `path_guard` 境界検証を行う。

### 3.5 CLI エントリ（`src/seimon/cli/` & `src/seimon/__main__.py`）
* `argparse` で `init <project_dir> --script <path> [--name <project_name>] [--language ja]` と `status <project_dir>` を実装する。
* 例外をキャッチして `SeimonError.exit_code` に変換して終了する。

## 4. テスト要件（単体・結合・セキュリティ）
実時間を待たない（`FakeClock` 注入、`time.sleep` 不使用）。`-v` を付けず高速に回る軽量テストを作成する:
* `tests/test_architecture.py`: AST 依存検査（違反検出の自己テストを含めてもよい）。
* `tests/test_path_guard.py`: パストラバーサル（`..`）、シンボリックリンク脱出、NUL バイト、ルート外書き込みの拒否を検証。
* `tests/test_script_service.py`: `.txt`/`.csv`/`.jsonl` パース、BOM 付き入力、制御文字除去、500 文字超・0 件台本・必須列欠落エラー、ID 桁数、進捗集計を検証。
* `tests/test_cli_init_status.py`: `tmp_path` を使った `init` → `status` 結合テスト、生成された `project.json` が UTF-8（BOM なし）・LF であること、既存 `project.json` 上書き拒否、破損/不正バージョンの `project.json` 拒否、エラー終了コード（1, 3）を検証。

## 5. 完了条件
1. 実装中は変更したモジュールの軽量テスト（例: `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow" tests/test_<target>.py`）で確認し、仕上げの完了ゲートとして **`reifu hook verify`**（`ruff format --check .`, `ruff check .`, `pytest -m "not slow"`, 機密・個人情報検査を一括実行）を 1 回通してエラー 0 であること。
2. 3 段階エスカレーション修復ループ（各 Level 最大 3 回・計 9 回上限）。同一エラー 3 回連続または同一出力で打ち切り、最終行に `FAIL_REASON: <試した方針> | <失敗の直接原因>` を出力する。全 3 段階で未解決の場合は `BLOCKED_REPORT.md` を作成して終了する。
3. テスト改ざん禁止（アサーション緩和・削除・スキップ禁止、`test_architecture.py` の検査緩和禁止）。
4. 不要な一時ファイルや検証用ゴミを残さず、**`git commit` は実行しない**こと。

## 6. 完了時の出力
完了後、以下を簡潔に報告すること:
* 変更・新規作成したファイル一覧
* 実行したコマンドとテスト結果
* 次フェーズ（`02_recording_core_and_audio.md`）への引き継ぎ事項
