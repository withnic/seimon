# Phase 3: `whisper_lora/` エクスポートと Google Colab ノートブック生成（`features/export`, `export`）

## 1. 参照ドキュメント
実装前に必ず以下を読み込むこと:
* `CORE.md`
* `docs/design/01_project_overview.md`
* `docs/design/02_data_modeling.md`
* `docs/design/03_architecture.md`
* `docs/design/04_architecture_rules.md`
* `docs/specs/001_initial_mvp.md`

## 2. 前フェーズからの引き継ぎ
* Phase 2 で `features/recording/` と `audio/<id>.wav` の保存・検証・録り直しが実装済み。
* `project.json` に `status == "recorded"` と `audio_relpath` が正しく記録されている。

## 3. 今回の実装タスク

### 3.1 エクスポート Core・Infra（`src/seimon/features/export/`）
`docs/design/02_data_modeling.md` §2.3 の構造に完全一致させること:
```text
<out_dir>/whisper_lora/
├── train_colab.ipynb
├── train_config.json
└── dataset/
    ├── metadata.csv
    └── audio/
        ├── 001.wav
        └── ...
```
* `model.py`:
  * `ExportOptions`（`base_model`, `language`, `eval_ratio`, `seed`, `drive_root` 等、デフォルトは `openai/whisper-large-v3-turbo`, `ja`, `0.1`, `42`, `/content/drive/MyDrive/whisper_lora`）
  * `ExportEntry`（`utterance_id`, `src_relpath`, `export_file_name` (`audio/<id>.wav`), `transcription`, `split` (`train` | `validation`)）
  * `ExportPlan`, `ExportResult`（出力ルート・件数内訳・生成ファイル一覧）
* `service.py`:
  * `Project` から `status == "recorded"` の発話のみを抽出し、件数が 2 件未満なら `ValidationError` を送出する。
  * `eval_ratio` 境界チェック（`0.0 < eval_ratio < 0.5`）。固定シード `seed` で決定論的にシャッフルし、`train` と `validation` がそれぞれ最低 1 件以上になるように分割する。
  * `metadata.csv` テキスト生成: ヘッダ `file_name,transcription,split`、`file_name` は必ず POSIX 相対パス `audio/<id>.wav`、LF 改行・標準 CSV エスケープ（書き起こし本文は改変しない）。
  * `train_config.json` 辞書生成（`02_data_modeling.md` §2.3 スキーマ準拠）。
  * `drive_root` バリデーション（`/` 始まりの非空 POSIX パス、制御文字・NUL バイト・`..` セグメント禁止）を実施し、ノートブック生成時は `json.dumps()` 経由で安全な文字列リテラルとして埋め込む（生文字列補間によるコードインジェクション防止）。
  * `train_colab.ipynb` 構造生成（`nbformat: 4`, `nbformat_minor: 5` の有効な JSON 辞書）。最低限以下のセルを含めること:
    1. Markdown セル: 概要と `MyDrive/whisper_lora` への配置手順
    2. Code セル: Google Drive マウント（`from google.colab import drive; drive.mount("/content/drive")`）と作業ディレクトリ移動（`drive_root`）
    3. Code セル: 必要ライブラリインストール（`transformers`, `peft`, `datasets`, `accelerate`, `soundfile`, `librosa`, `jiwer`）
    4. Code セル: `train_config.json` 読み込み＆`load_dataset("audiofolder", data_dir="dataset")` 相当のデータセット準備（`audiofolder` は `split` 列で自動分割せず全件を `"train"` として読み込むため、`split` 列で `train` / `validation` へフィルタする実装にすること）
    5. Code セル: Whisper LoRA（PEFT `LoraConfig` + `Seq2SeqTrainer`）学習実行（GPU 能力に応じ `bf16`/`fp16` 切り替え）
    6. Code セル: アダプタ保存、マージ済みモデルの `outputs/merged_model/` 保存、および 1 件推論テスト
* `repository.py`:
  * プロジェクト側の元 WAV（`path_guard` で境界チェック + `16kHz/1ch/16bit` 再検証）を検証する。欠損または破損していれば `ValidationError` / `SecurityBoundaryError` で中断する。
  * 出力先パスを `path_guard` で検証し、`whisper_lora/dataset/audio/<id>.wav` へコピー、`metadata.csv`, `train_config.json`, `train_colab.ipynb` を UTF-8（BOM なし）・LF で書き出す。再エクスポート時は `path_guard` 境界内で今回の出力対象外の古い `.wav` を `dataset/audio/` から除去して整合性を保つ。

### 3.2 CLI エントリ（`src/seimon/cli/`）
* `seimon export <project_dir> --out <out_dir> [--eval-ratio 0.1] [--seed 42] [--base-model openai/whisper-large-v3-turbo]` を追加する。

## 4. テスト要件（単体・結合・セキュリティ）
実時間を待たない・ML 依存不要:
* `tests/test_export_service.py`:
  * 同一 `seed` で再現性のある `train`/`validation` 分割、少件数（2〜3 件）でも両 split に最低 1 件保証。
  * 録音済み 2 件未満拒否、`eval_ratio` 境界外拒否。
  * `metadata.csv` の `file_name` が Windows 環境でも POSIX 形式 `audio/001.wav` になること、カンマや引用符を含む日本語テキストの CSV エスケープ。
  * `train_colab.ipynb` が有効な JSON であり、`nbformat == 4`、各セルに必要なコード/設定文字列（`/content/drive/MyDrive/whisper_lora`, `audiofolder`, `split` フィルタ、`LoraConfig`, `merge_and_unload` 等）が含まれること、および不正な `drive_root`（インジェクション入力・制御文字・`..`・非 `/` 始まり）が拒否されること。
* `tests/test_cli_export.py`:
  * `init → Fake 録音 → export` の結合テスト（出力ファイル一式、UTF-8 BOM なし・LF 検証、再エクスポート時の古い WAV 除去）。
  * 元 WAV 欠損時の失敗、不正 `audio_relpath`（`../outside.wav` 等）やシンボリックリンク脱出の拒否。

## 5. 完了条件
1. 実装中は変更したモジュールの軽量テスト（例: `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow" tests/test_<target>.py`）で確認し、仕上げの完了ゲートとして **`reifu hook verify`**（`ruff format --check .`, `ruff check .`, `pytest -m "not slow"`, 機密・個人情報検査を一括実行）を 1 回通してエラー 0 であること。
2. 3 段階エスカレーション修復ループ（各 Level 最大 3 回・計 9 回上限）。同一エラー 3 回連続または同一出力で打ち切り、最終行に `FAIL_REASON: <試した方針> | <失敗の直接原因>` を出力する。全 3 段階で未解決の場合は `BLOCKED_REPORT.md` を作成して終了する。
3. テスト改ざん禁止（アサーション緩和・削除・スキップ禁止、`test_architecture.py` の検査緩和禁止）。
4. 不要な一時ファイルや検証用ゴミを残さず、**`git commit` は実行しない**こと。

## 6. 完了時の出力
完了後、以下を簡潔に報告すること:
* 変更・新規作成したファイル一覧
* 実行したコマンドとテスト結果
* 次フェーズ（`04_desktop_gui.md`）への引き継ぎ事項
