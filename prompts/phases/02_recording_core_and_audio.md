# Phase 2: WAV 録音・再生・個別録り直し・セッション管理（`features/recording`, `record`）

## 1. 参照ドキュメント
実装前に必ず以下を読み込むこと:
* `CORE.md`
* `docs/design/01_project_overview.md`
* `docs/design/02_data_modeling.md`
* `docs/design/03_architecture.md`
* `docs/design/04_architecture_rules.md`
* `docs/specs/001_initial_mvp.md`

## 2. 前フェーズからの引き継ぎ
* Phase 1 で `pyproject.toml`, `uv.lock`, `tests/test_architecture.py`, `src/seimon/shared/*`, `src/seimon/features/script/*`, `src/seimon/cli/` が構築済み。
* `project.json`（`version: 1`）から `Project` / `Utterance` を読み書きでき、`ScriptRepository.save_project` が用意済み。
* `project_from_dict` は `audio_spec` が標準仕様（`16000` Hz / `1` ch / `2` bytes）と一致するかを厳密検証する前提。

## 3. 今回の実装タスク

### 3.1 音声録音・再生依存の追加
* `uv add --project . --no-sync sounddevice numpy` で通常依存に `sounddevice` と `numpy` を追加し、`uv lock --project .` でロックを更新する。
* 注意: テスト実行環境にはマイク／スピーカー実機がない前提とし、テストは Fake デバイス経由で完結させること。

### 3.2 録音 Core・Infra（`src/seimon/features/recording/`）
`04_architecture_rules.md` の 3 層（Core に `sounddevice` / `numpy` / `wave` / `pathlib` を import しない）を厳守する:
* `model.py`:
  * `AudioBuffer`（サンプルレート・チャンネル数・サンプル幅・PCM バイト列 `bytes` または `tuple[int, ...]` など純粋 Python データ構造）
  * `WavMetadata`（`sample_rate`, `channels`, `sample_width_bytes`, `frame_count`, `duration_sec`）
  * `RecordingOutcome` / `SessionAction`（録音・再生・録り直し・スキップ・終了）
* `service.py`:
  * WAV メタデータ・音声長バリデーション（`16000` Hz, `1` ch, `2` bytes/sample, `0.2 <= duration_sec <= 30.0`）。違反時は `ValidationError` を送出。
  * 録音確定処理: 初回録音は `status = "recorded"`、`retake_count` は `0` 維持。既に `recorded` の発話を録り直す場合は `retake_count += 1`、`audio_relpath = f"audio/{utterance_id}.wav"`（POSIX 相対パス）、`duration_sec`, `recorded_at`（`Clock.now_iso()`）を更新。
  * スキップ処理（`status = "skipped"`）および録音破棄処理（`status = "pending"`, `audio_relpath = null`, `duration_sec = null`, `recorded_at = null`）。
  * セッション開始位置解決: `--id <id>` 指定時は該当発話のみ対象、`--from <id>` 指定時はその ID 以降、省略時は最初の未録音（`pending`）発話から再開する。
* `repository.py`:
  * `AudioDevice` プロトコル（録音開始/停止またはブロッキング録音、再生、デバイス確認）と `SoundDeviceAudioDevice` 実装（PortAudio 未導入環境での import 時クラッシュを防ぐため `sounddevice` はメソッド内で遅延 import し、`OSError` / `ImportError` や実録音・再生失敗時は `AudioDeviceError` 終了コード `4` を送出）。
  * 標準 `wave` モジュールを用いた 16kHz / 1ch / 16-bit PCM WAV の書き出し・読み込み・ヘッダ検証。
  * **原子的置換**: 録り直し時は `path_guard` でプロジェクト内 `audio/` 配下であることを検証した上で、同一ディレクトリの一時ファイル（例: `003.wav.tmp`）へ書き出してフラッシュ後に `os.replace` で差し替え、録音キャンセルやデバイスエラー時に既存の良質 WAV を壊さないこと。

### 3.3 CLI 対話録音コマンド（`src/seimon/cli/`）
* `seimon record <project_dir> [--id <utterance_id>] [--from <utterance_id>]` を追加する。
* 対話操作フロー: セリフ表示 → Enter 等で録音開始/停止 → 再生確認（`p`）・確定次へ（`n`/Enter）・録り直し（`r`）・スキップ（`s`）・中断終了（`q`）。
* テストしやすいよう `AudioDevice`, `Clock`, 入出力ハンドラを DI できるように実装する。

## 4. テスト要件（単体・結合・セキュリティ）
実時間を待たない（`FakeAudioDevice` + `FakeClock` を注入、`time.sleep` 不使用）:
* `tests/test_recording_service.py`: WAV 仕様検証（16kHz/1ch/16bit、0.2 秒未満・30.0 秒超拒否）、初回録音 vs 個別録り直し（`retake_count` 増加）、スキップ→後から録音、録音破棄、セッション開始位置解決（`--id` / `--from` / 中断再開）。
* `tests/test_recording_repository.py`: 正常 WAV 書き出し＆ヘッダ読み取り、不正 WAV（8kHz やステレオ等）の拒否、録り直し中にデバイスエラーが起きても旧 WAV ファイルが破壊されないことの検証、`path_guard` による `../` やシンボリックリンク脱出の拒否。
* `tests/test_cli_record.py`: `FakeAudioDevice` + モック対話入力で `init → record（録音・再生・個別録り直し・スキップ・中断再開）→ status` を通し、終了コードと `project.json` 更新を検証。

## 5. 完了条件
1. 実装中は変更したモジュールの軽量テスト（例: `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow" tests/test_<target>.py`）で確認し、仕上げの完了ゲートとして **`reifu hook verify`**（`ruff format --check .`, `ruff check .`, `pytest -m "not slow"`, 機密・個人情報検査を一括実行）を 1 回通してエラー 0 であること。
2. 3 段階エスカレーション修復ループ（各 Level 最大 3 回・計 9 回上限）。同一エラー 3 回連続または同一出力で打ち切り、最終行に `FAIL_REASON: <試した方針> | <失敗の直接原因>` を出力する。全 3 段階で未解決の場合は `BLOCKED_REPORT.md` を作成して終了する。
3. テスト改ざん禁止（アサーション緩和・削除・スキップ禁止、`test_architecture.py` の検査緩和禁止）。
4. 不要な一時ファイルや検証用ゴミを残さず、**`git commit` は実行しない**こと。

## 6. 完了時の出力
完了後、以下を簡潔に報告すること:
* 変更・新規作成したファイル一覧
* 実行したコマンドとテスト結果
* 次フェーズ（`03_colab_export.md`）への引き継ぎ事項
