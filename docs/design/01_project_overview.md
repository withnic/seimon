# 01_project_overview — seimon

> 記入ガイド: 常に最新の全体像を保つ正本（`prompts/phase0.md` で初回作成し、機能追加時は `prompts/add_feature.md` で更新する）。

## 1. プロジェクト概要と目的

**seimon** は、個人の声質・話し方・独自語彙に合わせた Whisper 音声認識モデルの LoRA ファインチューニング用データセットを、ローカルのデスクトップ GUI（`tkinter`、WebView 不使用）で手軽に録音・個別録り直し・管理し、そのままローカル GPU（RTX 3090 等）または Google Colab（Google Drive `MyDrive/whisper_lora/` 経由）で学習・評価まで一気通貫で行える Python ツールである。

* **目的**: 台本の取り込みから 1 発話ずつの WAV 録音・聞き直し・部分録り直し・データセット出力・Whisper LoRA 学習・CER（文字誤り率）評価までを単一ツールで完結させる。
* **想定ユーザー / 利用環境**: Windows 11（ローカル RTX 3090 24GB 等の GPU 環境、または GPU なしの録音専用 PC + Google Colab 環境）、Python 3.11+（`uv` 管理）。
* **解決する課題**:
  1. Whisper ファインチューニング用の「音声＋書き起こし」ペア作成（台本分割・録音・再生確認・気に入らない発話だけの録り直し・16kHz モノラル PCM WAV 仕様統一）の手作業コスト。
  2. ローカル GPU（RTX 3090）学習と Google Colab（`MyDrive/whisper_lora/` 連携）学習の両方でそのまま使えるデータセット構造・学習設定・実行ノートブックの統一。
  3. 学習後のアダプタマージおよび、自分のテスト発話に対する精度向上（CER 改善）の定量確認。

## 2. 全体ワークフロー

1. **台本取り込み・プロジェクト初期化**: 台本ファイル（`.txt` / `.csv` / `.jsonl`）を読み込み、1 発話ずつ連番 ID（`001`, `002`, ...）を振ってプロジェクトディレクトリ（`project.json`）を作成する（GUI または `seimon init`）。
2. **デスクトップ GUI での録音・個別録り直し**: `tkinter` デスクトップ GUI 上でセリフ一覧・進捗を確認しながら、1 発話ずつ 16kHz / モノラル / 16-bit PCM WAV で録音し、再生確認・納得いかない発話だけの個別録り直し・スキップを行う（中断・再開に対応）。
3. **Colab / 学習用パッケージのエクスポート**: 録音済みデータセットを `whisper_lora/` 構造（`dataset/metadata.csv`, `dataset/audio/001.wav`, `train_config.json`, `train_colab.ipynb`）で出力する（GUI または `seimon export`）。
4. **Whisper LoRA 学習の実行（2 ルート選択）**:
   * **ルート A（ローカル GPU: RTX 3090 等）**: GUI または `seimon train` で Whisper LoRA（PEFT）ファインチューニングを実行し、アダプタをマージした Hugging Face 形式モデルを保存する。
   * **ルート B（Google Colab）**: 出力された `whisper_lora/` フォルダを Google Drive の `MyDrive/whisper_lora/` にアップロードし、同梱の `train_colab.ipynb` を Colab 上で実行して学習・マージ保存を行う。
5. **文字起こし・CER 評価**: 検証用データに対して文字起こし・CER（文字誤り率）を算出し、ベースモデルとファインチューニング後モデルの精度を比較する（GUI または `seimon eval`）。
6. **ju で集めた発話の取り込み**: 音声入力アプリ ju が書き出したフォルダ（`ju_manifest.jsonl` + `audio/*.wav`）を、ju の発話 ID で重複を見分けてプロジェクトに取り込む（GUI または `seimon import-ju`。`docs/specs/002_ju_import.md`）。

## 3. スコープ定義

| 区分 | 項目 | 内容・仕様 |
| :---- | :---- | :---- |
| **In-Scope** | 台本管理 | `.txt`（1 行 1 発話、`#` コメント・空行無視）、`.csv`、`.jsonl` の取り込みと発話単位 ID 採番（`001`〜）、進捗永続化（`project.json`） |
|  | デスクトップ GUI | Python 標準 `tkinter` による画面操作（台本読み込み、セリフ一覧・状態表示、録音開始/停止、再生確認、選択発話の個別録り直し、エクスポート、ローカル学習・評価の起動とログ表示） |
|  | 補助 CLI | `python -m seimon`（引数なしで GUI 起動、`gui` / `init` / `status` / `record` / `export` / `train` / `convert` / `eval` / `import-ju` サブコマンド） |
|  | ju の取り込み | 音声入力アプリ ju の書き出しフォルダ（`ju_manifest.jsonl` + `audio/<id>.wav`）を、ju の ID で重複を見分けて既存のプロジェクトへマージ、または新しいプロジェクトとして作成（確認してから反映。`docs/specs/002_ju_import.md`） |
|  | 録音・再生 | 16kHz / モノラル / 16-bit signed PCM WAV の録音・再生・原子的ファイル置換（`sounddevice` + 標準 `wave`） |
|  | Colab エクスポート | `whisper_lora/` 出力（`dataset/metadata.csv`, `dataset/audio/<id>.wav`, `train_config.json`, `train_colab.ipynb`） |
|  | ローカル学習 | Whisper（デフォルト `openai/whisper-large-v3-turbo`）の LoRA（PEFT）ファインチューニング（RTX 3090 24GB 向け `bf16`/`fp16` + gradient checkpointing）とマージ済み HF モデル保存 |
|  | GGUF / GGML 変換 | マージ済みまたは既存の Hugging Face Whisper モデル（`.safetensors` / `pytorch_model.bin`）から Hex / `transcribe.cpp` 用 GGUF 形式（`.gguf`, 既定）および `whisper.cpp` 用 GGML 形式（`.bin`）への変換（GUI / `seimon convert` / `seimon train --export-gguf` / `--export-ggml`） |
|  | 評価 | テスト分割に対する文字起こし・CER 算出、ベースモデルとの比較レポート（JSON + サマリ表示） |
|  | 対象環境 | Windows 11（メイン）、Python 3.11+（`uv` 管理）。エクスポートされる `whisper_lora/` とノートブックは Google Colab（Linux）互換 |
| **Out-of-Scope** | Web UI / WebView | ブラウザベース UI・Electron・ローカル HTTP サーバー |
|  | リアルタイム ASR | ストリーミング文字起こし・常駐マイク音声入力ツール化 |
|  | モデル変換（その他） | `faster-whisper`（CTranslate2）形式や `quantize` による 4/5/8bit 量子化（将来拡張） |
|  | Drive API 自動同期 | Google Drive API による自動アップロード（OAuth トークンや機密管理を避けるため、ローカル出力物をユーザーが `MyDrive/` へ配置する運用に限定） |
|  | フル FT / VAD 分割 | フルファインチューニング、話者分離、長尺音声の自動無音分割（VAD）切り出し |

## 4. 非機能要件・受け入れ基準

* **性能**:
  * 録音・再生・GUI 操作・データセット出力は重い ML 依存なし（軽量依存のみ）で高速に起動・動作する。
  * `torch` / `transformers` / `peft` / `datasets` / `accelerate` は optional extra（`train` / `slow`）に分離し、日常の単体・結合テスト（`pytest -m "not slow"`）は実機待機なしで数秒以内に完了する。
* **安全性・セキュリティ**:
  * プロジェクトルートおよび出力先ディレクトリ外へのパストラバーサル・シンボリックリンク脱出を拒否する。
  * Google Drive 等の認証情報・トークン・個人情報を一切生成・保持しない。
  * 破損 WAV・不正サンプルレート・Whisper 30 秒窓超過音声・不正テキストをバリデーションで拒否する。
* **配布・実行形態**:
  * `uv` 管理の独立 Python パッケージ（`src/seimon/`）。`uv run python -m seimon` で GUI 起動、またはサブコマンドで CLI 実行できる。
* **完了条件（受け入れ基準）**:
  - [x] 台本（`.txt` / `.csv` / `.jsonl`）からプロジェクトを初期化し、`project.json` に発話一覧を永続化できる
  - [x] デスクトップ GUI（`tkinter`）上でセリフを選択して 16kHz / モノラル / 16-bit PCM WAV で録音・再生・個別録り直し・スキップができ、再起動後に続きから再開できる
  - [x] `whisper_lora/`（`dataset/metadata.csv`, `dataset/audio/*.wav`, `train_config.json`, `train_colab.ipynb`）をエクスポートでき、`MyDrive/whisper_lora/` 前提の Colab ノートブックが正しい nbformat v4 JSON として出力される
  - [x] ローカル GPU 向け Whisper LoRA 学習（`train`）により LoRA 学習とマージ済み HF モデルの保存ができる（軽量テストはモックで、実機テストは `@pytest.mark.slow` で検証）
  - [x] マージ済み / 既存の HF Whisper モデルを GGUF（`.gguf`, Hex / `transcribe.cpp` 用）および GGML（`.bin`, `whisper.cpp` 用）へ変換できる（`convert` / `train --export-gguf` / GUI）
  - [x] 検証用データに対する文字起こしと CER 算出・ベースモデル比較レポート（`eval`）が動作する
  - [x] `docs/design/04_architecture_rules.md` §5 D に基づく `tests/test_architecture.py`、および `ruff format --check` / `ruff check` / `pytest -m "not slow"` がすべてパスする
