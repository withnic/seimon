# Phase 6: 文字起こし・CER 評価（`features/evaluation`, `eval`）と全体統合確認

## 1. 参照ドキュメント
実装前に必ず以下を読み込むこと:
* `CORE.md`
* `docs/design/01_project_overview.md`
* `docs/design/02_data_modeling.md`
* `docs/design/03_architecture.md`
* `docs/design/04_architecture_rules.md`
* `docs/specs/001_initial_mvp.md`

## 2. 前フェーズからの引き継ぎ
* Phase 1〜5 で台本管理・WAV 録音・`whisper_lora/` エクスポート・`tkinter` GUI・ローカル Whisper LoRA 学習（`outputs/merged_model/`）が完成している。

## 3. 今回の実装タスク

### 3.1 評価 Core・Infra（`src/seimon/features/evaluation/`）
`04_architecture_rules.md` に従い、Core に外部 ML ライブラリ・ファイル I/O を置かない:
* `model.py`:
  * `EvalSample`（`utterance_id`, `audio_relpath`, `reference`, `hypothesis`, `cer`, `base_hypothesis=None`, `base_cer=None`）
  * `ModelEvalSummary`（`model_id`, `sample_count`, `mean_cer`, `corpus_cer`）
  * `EvalReport`（`version=1`, `created_at`, `language`, `target_summary`, `base_summary=None`, `cer_delta=None`, `samples`、`02_data_modeling.md` §2.4 スキーマ準拠）
* `service.py`:
  * 日本語向けテキスト正規化（NFKC 正規化・前後空白削除・オプションで句読点/空白除去）。
  * 純粋 Python のレーベンシュタイン編集距離による文字誤り率（CER）算出（`reference` が空文字の境界ケースを安全に処理し、ゼロ除算を起こさないこと）。
  * コーパス全体の CER（総編集距離 / 総正解文字数）およびサンプル平均 CER の算出、ベースモデル比較時の差分 `cer_delta = target_summary.corpus_cer - base_summary.corpus_cer`（負値が改善）の計算。評価対象 0 件時は `ValidationError` を送出。
* `repository.py`:
  * `TranscriberBackend` プロトコル（`transcribe_batch(model_path_or_id, audio_paths, language) -> list[str]`）
  * `HuggingFaceWhisperTranscriber` 実装（関数内遅延 import で `torch` / `transformers` / `soundfile` を使用。未導入時は `TrainingRuntimeError` 終了コード `5` を送出）。
  * `outputs/eval_report.json` の原子的保存（UTF-8 BOM なし・LF）。

### 3.2 CLI と GUI の接続（`src/seimon/cli/`, `src/seimon/gui/`）
* CLI: `seimon eval <project_dir> --model <merged_model_dir> [--compare-base <base_model>] [--dataset-dir ...] [--out <report_json>]`
  * `--dataset-dir` 省略時は `<project_dir>/outputs/dataset/metadata.csv` の `validation` split を優先使用し、未生成時は `project.json` から決定論的に分割して評価対象を解決する。
  * 標準出力にモデル別 CER サマリ、比較時の改善幅、サンプル別の代表例を見やすく整形表示する。
* GUI: `GuiController.run_evaluation(...)` と `app.py` の「評価（CER）」パネル（モデルパス指定、ベースモデル比較チェック/入力、評価実行ボタン、CER 結果＆サンプル比較表表示）をワーカースレッド + `root.after` で接続する。

### 3.3 全体統合・受け入れチェック
* `docs/specs/001_initial_mvp.md` のチェック項目と実際の実装・テストを突き合わせ、実装で確定した仕様や制約があれば `docs/design/` へ簡潔に反映し、`001_initial_mvp.md` の完了状況を更新する。

## 4. テスト要件（単体・結合・セキュリティ）
実時間を待たない・ML 依存なしの `reifu-verify` 環境で軽量テストがすべて通ること:
* `tests/test_evaluation_service.py`: 日本語正規化、完全一致（CER=0.0）、置換・挿入・削除のレーベンシュタイン距離＆CER、コーパス CER、ベースモデル比較差分、境界ケース。
* `tests/test_e2e_pipeline.py`: `FakeAudioDevice` + `FakeClock` + `FakeTrainerBackend` + `FakeTranscriberBackend` を用い、`init → record → retake → export → train → eval` の一気通貫 E2E フロー（CLI および `GuiController` 経由）を検証し、`outputs/eval_report.json`（`version: 1` スキーマ・`cer_delta` 符号）と `whisper_lora/` の整合性、評価対象 0 件・ML 依存未導入時のエラー終了コード（`1` / `5`）を確認する。
* `tests/test_evaluation_slow.py`: `@pytest.mark.slow` 付き実機推論スモークテスト（遅延 import 厳守）。

## 5. 完了条件
1. 実装中は変更したモジュールの軽量テスト（例: `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow" tests/test_<target>.py`）で確認し、仕上げの完了ゲートとして **`reifu hook verify`**（`ruff format --check .`, `ruff check .`, `pytest -m "not slow"`, 機密・個人情報検査を一括実行）を 1 回通してエラー 0 であること。
2. 3 段階エスカレーション修復ループ（各 Level 最大 3 回・計 9 回上限）。同一エラー 3 回連続または同一出力で打ち切り、最終行に `FAIL_REASON: <試した方針> | <失敗の直接原因>` を出力する。全 3 段階で未解決の場合は `BLOCKED_REPORT.md` を作成して終了する。
3. テスト改ざん禁止（アサーション緩和・削除・スキップ禁止、`test_architecture.py` の検査緩和禁止）。
4. 不要な一時ファイルや検証用ゴミを残さず、**`git commit` は実行しない**こと。

## 6. 完了時の出力
完了後、以下を簡潔に報告すること:
* 変更・新規作成したファイル一覧
* 実行したコマンドとテスト結果
* MVP 受け入れチェックリスト（`docs/specs/001_initial_mvp.md`）の達成状況
