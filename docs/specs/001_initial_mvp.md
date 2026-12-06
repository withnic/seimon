# 001_initial_mvp — seimon 初回 MVP 受け入れチェックリスト

参照正本:
* [01_project_overview.md](../design/01_project_overview.md)
* [02_data_modeling.md](../design/02_data_modeling.md)
* [03_architecture.md](../design/03_architecture.md)
* [04_architecture_rules.md](../design/04_architecture_rules.md)

---

## 1. 基盤・アーキテクチャ検査
- [x] `pyproject.toml`（独立 uv パッケージ `seimon`、`reifu-verify` グループ、`train` / `slow` extra、`slow` pytest マーカー）と `uv.lock` が整備されている
- [x] `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify python -m seimon --help` が正常終了する
- [x] `tests/test_architecture.py` が `04_architecture_rules.md` §5 D および `03_architecture.md` §2 の依存方向違反（Core からの `shared.path_guard` / `shared.manifest_io` 直接 import 禁止を含む）を AST で検出し、パスしている
- [x] 共通基盤（`shared/errors.py`, `shared/path_guard.py`, `shared/clock.py`, `shared/manifest_io.py`）が整備され、全出力ファイルが UTF-8（BOM なし）・LF 統一である

## 2. 台本取り込み・プロジェクト管理（`features/script`）
- [x] `.txt`（空行・`#` コメント行スキップ）、`.csv`（`text`/`transcription` 列）、`.jsonl`（`text`/`transcription` キー）を読み込み、連番 ID（`001`, `002`, ...）付きで `project.json` を生成できる
- [x] 制御文字除去・長さ検証（1〜500 文字）・空台本拒否が動作する
- [x] CLI コマンド `init` / `status` でプロジェクト作成および録音進捗（総数・録音済み・未録音・スキップ数）を確認できる
- [x] 既存 `project.json` への誤上書き、`project.json` 破損・不正バージョン、非 UTF-8・10MB 超・必須列欠落の台本が適切なエラー（終了コード `1` / `3`）で拒否される

## 3. WAV 録音・再生・個別録り直し（`features/recording`）
- [x] 16kHz / モノラル / 16-bit signed PCM WAV 仕様で録音・保存でき、0.2 秒未満または 30.0 秒超の音声や不正 WAV ヘッダをバリデーションで拒否できる
- [x] 選択した発話 ID（例: `003`）だけを指定して個別に録り直し（`retake_count += 1`）できる
- [x] 録り直し時は一時ファイルへ書き込んでから原子的置換を行い、録音キャンセル・デバイスエラー時に既存の良質 WAV を破壊しない
- [x] 録音済み音声の再生確認、スキップ設定、中断後の途中再開ができる

## 4. `whisper_lora/` エクスポート・Colab 連携（`features/export`）
- [x] 指定出力先配下に `whisper_lora/dataset/metadata.csv`, `whisper_lora/dataset/audio/<id>.wav`, `whisper_lora/train_config.json`, `whisper_lora/train_colab.ipynb` を生成できる
- [x] `metadata.csv` は `file_name,transcription,split` 形式で、`file_name` が POSIX 相対パス（`audio/001.wav`）であり、Hugging Face `audiofolder` 互換になっている
- [x] `train_colab.ipynb` が有効な nbformat v4 JSON であり、Google Drive マウント（`/content/drive/MyDrive/whisper_lora`）、依存インストール、`train_config.json` 読み込み、Whisper LoRA 学習、マージ済みモデル保存のセルを含んでいる
- [x] 録音済み発話が 2 件未満の場合など、train/validation 分割不能な入力、および `eval_ratio` 境界外・元 WAV 欠損/破損を明確なエラーで拒否する
- [x] `--drive-root` オプションを含む `drive_root` 不正入力（非 `/` 始まり・制御文字・`..`・NUL）を拒否し、`train_colab.ipynb` へ `json.dumps()` 経由で安全に埋め込める

## 5. デスクトップ GUI（`src/seimon/gui/`）
- [x] `python -m seimon`（または `seimon gui`）で WebView 不使用の `tkinter` デスクトップウィンドウが起動する
- [x] 台本ファイル選択・プロジェクト新規作成／既存プロジェクト読み込みができる
- [x] セリフ一覧（ID・テキスト・状態・長さ・リテイク回数）と選択中セリフの拡大表示・進捗サマリが表示される
- [x] ボタン操作で録音開始／停止、再生確認、選択発話の個別録り直し、スキップを実行でき、録音・再生・学習・評価中に UI がフリーズしない（ワーカースレッド + `root.after` 更新）
- [ ] GUI から `whisper_lora/` エクスポート、ローカル LoRA 学習、CER 評価を起動し、結果・ログを確認できる
- [x] 録音中の二重録音開始拒否、未録音発話の再生拒否、デバイスエラー時のエラー表示と状態復帰が動作する

## 6. ローカル Whisper LoRA 学習（`features/training`）
- [ ] `train_config.json` を検証し、デフォルト `openai/whisper-large-v3-turbo`・RTX 3090 向け設定（`bf16`/`fp16`, `gradient_checkpointing`）で LoRA パラメータを組み立てられる
- [ ] ローカル学習実行（`train`）により LoRA アダプタ保存およびマージ済み Hugging Face 形式モデル保存ができる（単体・結合テストは Fake Trainer で高速検証、実機スモークは `@pytest.mark.slow`）
- [ ] ML 依存未導入時や設定不正時に終了コード `5` / `1` と分かりやすい案内を返す

## 7. 文字起こし・CER 評価（`features/evaluation`）
- [ ] レーベンシュタイン距離に基づく CER（文字誤り率）計算とテキスト正規化が単体テストで検証されている
- [ ] 検証用分割データに対してマージ済みモデル（および比較用ベースモデル）で文字起こしと CER を算出し、`outputs/eval_report.json` に保存できる
- [ ] 空 `reference` でのゼロ除算回避、評価対象 0 件・ML 依存未導入時の終了コード `1` / `5` が検証されている

## 8. セキュリティ・品質基準
- [ ] パストラバーサル（`..`）・シンボリックリンク脱出・ルート外書き込み・NUL バイト入力がすべてテストで拒否される
- [ ] テストは実時間待機を行わず（`FakeClock` / モック利用）、`reifu hook verify`（`ruff format --check .` / `ruff check .` / `pytest -m "not slow"` / 機密・個人情報チェックを一括実行）がすべて成功する
