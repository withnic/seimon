# Phase 5: ローカル GPU 向け Whisper LoRA 学習・マージ保存（`features/training`, `train`）

## 1. 参照ドキュメント
実装前に必ず以下を読み込むこと:
* `CORE.md`
* `docs/design/01_project_overview.md`
* `docs/design/02_data_modeling.md`
* `docs/design/03_architecture.md`
* `docs/design/04_architecture_rules.md`
* `docs/specs/001_initial_mvp.md`

## 2. 前フェーズからの引き継ぎ
* Phase 1〜4 で台本管理・WAV 録音・`whisper_lora/` エクスポート・`tkinter` GUI が完成している。
* `pyproject.toml` に `[project.optional-dependencies].train` / `slow` が定義済み（`reifu-verify` の軽量実行環境には ML ライブラリが入っていない）。

## 3. 今回の実装タスク

### 3.1 学習 Core・Infra（`src/seimon/features/training/`）
`04_architecture_rules.md` に従い、Core（`model.py`, `service.py`）から `torch` / `transformers` / `peft` / `datasets` / `accelerate` を一切 import しないこと:
* `model.py`:
  * `LoraSettings`, `TrainingHyperparams`, `TrainConfig`（`02_data_modeling.md` §2.3 と一致、既定値: `base_model="openai/whisper-large-v3-turbo"`, `language="ja"`, `bf16=True`, `gradient_checkpointing=True`, `r=16`, `lora_alpha=32`）
  * `TrainingPlan`（入力データセットディレクトリ、件数、アダプタ出力先 `outputs/lora_adapter`、マージ済みモデル出力先 `outputs/merged_model`）
  * `TrainingResult`（最終ロス、学習ステップ数、アダプタ保存先、マージ済みモデル保存先）
* `service.py`:
  * `TrainConfig` の厳密な境界バリデーション（`learning_rate > 0`, `num_train_epochs >= 1`, `per_device_train_batch_size >= 1`, `gradient_accumulation_steps >= 1`, `lora.r >= 1`, `lora.lora_alpha >= 1`, `0.0 <= lora.lora_dropout < 1.0`, `0.0 < eval_ratio < 0.5`, 空でない `base_model` / `target_modules`）。
  * `TrainingPlan` 組み立て（`project.json` とエクスポート済みまたはプロジェクト内の学習用データセットを `path_guard` 経由のパス計画として検証）。
* `repository.py`:
  * `TrainerBackend` プロトコル（`run(plan, progress_cb=None) -> TrainingResult`）
  * `HuggingFaceWhisperLoRATrainer` 実装:
    * 関数内遅延 import で `torch`, `transformers`, `peft`, `datasets` を読み込む。未導入時は `TrainingRuntimeError`（終了コード `5`）で `uv sync --extra train` 等の案内付きメッセージを送出する。
    * `WhisperForConditionalGeneration` + `WhisperProcessor` 読み込み、`prepare_model_for_kbit_training` 相当や `get_peft_model(model, LoraConfig(...))` 適用、データセット前処理（16kHz 音声 → `input_features`、テキスト → `labels`）、`Seq2SeqTrainer` 実行。
    * 学習後、LoRA アダプタを `outputs/lora_adapter/` へ保存し、`merge_and_unload()` でマージ済み Hugging Face モデル（`processor` 含む）を `outputs/merged_model/` へ保存する。
  * `train_config.json` 読み込み（UTF-8 JSON パース、プロジェクト内検証）。

### 3.2 CLI と GUI の接続（`src/seimon/cli/`, `src/seimon/gui/`）
* CLI: `seimon train <project_dir> [--dataset-dir ...] [--config <train_config.json>] [--base-model ...] [--epochs ...] [--lr ...]`（内部で必要なら `export` 相当の学習用データセットを自動準備するか、指定 `dataset_dir` を使用する）。
* GUI: `GuiController.run_training(...)` と `app.py` の「ローカル学習」ボタン・設定欄・進捗ログ表示をワーカースレッド + `root.after` で接続する。

## 4. テスト要件（単体・結合・セキュリティ）
実機 GPU なし・ML ライブラリなしの `reifu-verify` 環境で軽量テストがすべて通ること:
* `tests/test_training_service.py`: `TrainConfig` の正常系・境界外値（負の学習率、0 エポック、不正 `eval_ratio` 等）のバリデーション、出力先パス計画検証。
* `tests/test_training_flow.py`: `FakeTrainerBackend` を注入した CLI `train` と `GuiController.run_training` の結合テスト、および ML 依存未導入時の終了コード `5`（`TrainingRuntimeError`）の検証。
* `tests/test_training_slow.py`: `@pytest.mark.slow` を付け、ファイル先頭では `torch` 等を import せずテスト関数内で遅延 import する極小ダミーモデル学習スモークテスト（通常実行 `-m "not slow"` では高速スキップ・収集エラーなしを確認）。

## 5. 完了条件
1. 以下のコマンドがすべてエラー 0 で通過すること:
   * `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff format --check .`
   * `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff check .`
   * `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow"`
   * `reifu hook verify`
2. 3 段階エスカレーション修復ループ（各 Level 最大 3 回・計 9 回上限）。同一エラー 3 回連続または同一出力で打ち切り、最終行に `FAIL_REASON: <試した方針> | <失敗の直接原因>` を出力する。全 3 段階で未解決の場合は `BLOCKED_REPORT.md` を作成して終了する。
3. テスト改ざん禁止（アサーション緩和・削除・スキップ禁止、`test_architecture.py` の検査緩和禁止）。
4. 不要な一時ファイルや検証用ゴミを残さず、**`git commit` は実行しない**こと。

## 6. 完了時の出力
完了後、以下を簡潔に報告すること:
* 変更・新規作成したファイル一覧
* 実行したコマンドとテスト結果
* 次フェーズ（`06_evaluation_and_integration.md`）への引き継ぎ事項
