# 02_data_modeling — seimon

> 記入ガイド: 常に最新のデータ設計・ドメイン用語・永続化仕様を保つ正本。開発中に判明したドメインルールや制約もここへ追記して育てる。

## 1. ドメイン用語・ビジネスルール

| 用語 | 意味・制約 |
| :---- | :---- |
| **Project** | 1 つの台本と録音音声群・出力成果物を管理するローカル作業ディレクトリ。ルート直下の `project.json` を正本とする。 |
| **Utterance** | 1 発話単位のデータ。ゼロ埋め 3 桁以上連番の `id`（`001`, `002`, ...、1000 件以上は桁数揃え）、正規化済みテキスト `text`、状態 `status`、音声相対パス `audio_relpath`、音声長 `duration_sec`、録音日時 `recorded_at`、録り直し回数 `retake_count`、取り込み元 `source_id`（ju から取り込んだ発話は `"ju:<ju の id>"`、台本の発話は `None`。値があるときだけ `project.json` に書き、プロジェクトの中で重複させない）を持つ。 |
| **ScriptSource** | 入力台本ファイル（`.txt` / `.csv` / `.jsonl`）。UTF-8 必須。空行・`#` コメント行（`.txt` 時）を除外し、1 発話 1〜500 文字とする。 |
| **AudioSpec** | Whisper 学習・推論の標準 WAV 仕様。サンプリングレート `16000` Hz、チャンネル数 `1`（モノラル）、サンプル幅 `2` バイト（16-bit signed PCM WAV）。長さは `0.2` 秒以上 `30.0` 秒以下（Whisper の 30 秒窓制約）。 |
| **ExportBundle** | Google Colab / ローカル学習共通の自己完結データセット束（`whisper_lora/`）。`dataset/metadata.csv`, `dataset/audio/<id>.wav`, `train_config.json`, `train_colab.ipynb` で構成する。 |
| **TrainConfig** | Whisper LoRA 学習設定。ベースモデル名、言語（既定 `"ja"`）、LoRA パラメータ（`r`, `alpha`, `dropout`, `target_modules`）、学習率・エポック数・バッチサイズ・`eval_ratio`・乱数シード等を保持する。 |
| **EvalReport** | 検証用発話に対する文字起こしと CER（文字誤り率）の集計結果 JSON。学習後モデル単体およびベースモデル比較のメトリクスを含む。 |

## 2. エンティティ・永続化設計（ファイル / データベース）

データベース（SQLite 等）は使用せず、プロジェクトディレクトリ配下のローカルファイル（UTF-8 BOM なし・LF 改行）で完結させる。

### 2.1 プロジェクトディレクトリ構成

```text
<project_dir>/
├── project.json          # Project & Utterance 一覧マニフェスト
├── audio/
│   ├── 001.wav           # 16kHz / mono / 16-bit PCM WAV
│   └── 002.wav
└── outputs/              # ローカル学習・評価の出力先
    ├── dataset/          # ローカル学習・評価用に自動準備される dataset（metadata.csv + audio/）
    ├── checkpoints/      # Seq2SeqTrainer の学習チェックポイント一時保存先
    ├── lora_adapter/     # PEFT LoRA アダプタ重み
    ├── merged_model/     # アダプタをマージした Hugging Face 形式モデル
    ├── model.gguf        # Hex / transcribe.cpp 用 GGUF v3 形式モデル（f16/f32）
    ├── ggml-model.bin    # whisper.cpp 用 GGML 形式モデル（f16/f32）
    └── eval_report.json  # 評価結果レポート
```

### 2.2 `project.json` スキーマ（`version: 1`）

```json
{
  "version": 1,
  "project_name": "my_voice_dataset",
  "language": "ja",
  "created_at": "2026-12-06T16:30:00+09:00",
  "updated_at": "2026-12-06T16:45:00+09:00",
  "audio_spec": {
    "sample_rate": 16000,
    "channels": 1,
    "sample_width_bytes": 2
  },
  "utterances": [
    {
      "id": "001",
      "text": "おはようございます。今日の天気を確認します。",
      "status": "recorded",
      "audio_relpath": "audio/001.wav",
      "duration_sec": 2.84,
      "recorded_at": "2026-12-06T16:35:10+09:00",
      "retake_count": 1
    },
    {
      "id": "002",
      "text": "次のタスクに進んでください。",
      "status": "pending",
      "audio_relpath": null,
      "duration_sec": null,
      "recorded_at": null,
      "retake_count": 0
    },
    {
      "id": "003",
      "text": "ju で取り込んだ発話です。",
      "status": "recorded",
      "audio_relpath": "audio/003.wav",
      "duration_sec": 1.92,
      "recorded_at": "2026-12-14T03:20:00Z",
      "retake_count": 0,
      "source_id": "ju:rec-1765170000000-3"
    }
  ]
}
```

* `source_id` は値があるときだけ書く（台本の発話には項目がない）。項目のない既存の `project.json` はそのまま読め、`version` は `1` のまま。

### 2.3 エクスポート束 `whisper_lora/` の構造

ユーザーが Google Drive の `MyDrive/whisper_lora/` へアップロードするだけで Colab 上でそのまま学習できる構成として出力する。

```text
whisper_lora/
├── train_colab.ipynb     # nbformat v4 JSON（Drive マウント〜LoRA 学習〜マージ保存）
├── train_config.json     # 学習ハイパーパラメータ（ローカル / Colab 共通）
└── dataset/
    ├── metadata.csv      # Hugging Face audiofolder 互換（file_name,transcription,split）
    └── audio/
        ├── 001.wav
        ├── 002.wav
        └── ...
```

* **`dataset/metadata.csv`**:
  * ヘッダ: `file_name,transcription,split`（UTF-8・LF・最小限クオート）。
  * `file_name` は Hugging Face `datasets.load_dataset("audiofolder", data_dir="dataset")` がそのまま解決できるよう、`metadata.csv` からの POSIX 相対パス（例: `audio/001.wav`）を使用する（OS が Windows でも `/` 区切り固定）。なお、`audiofolder` ローダーは `metadata.csv` の `split` 列で自動分割せず全件を `"train"` split として読み込むため、学習・評価コード側で `split` 列によるフィルタ（`train` / `validation`）を行う。
  * `split` は `train` または `validation`（`eval_ratio` と固定シードにより決定論的に割り当て）。
* **`train_config.json`**:
  * `language` は Whisper の `WhisperProcessor` に渡すため、プロジェクトの `language`（例: `ja-JP`）の `[-_]` より前の部分を小文字にして出力する（例: `ja`）。
  * スキーマ例:

```json
{
  "version": 1,
  "base_model": "openai/whisper-large-v3-turbo",
  "language": "ja",
  "task": "transcribe",
  "lora": {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"]
  },
  "training": {
    "learning_rate": 1e-4,
    "num_train_epochs": 5,
    "per_device_train_batch_size": 4,
    "per_device_eval_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "warmup_steps": 20,
    "fp16": false,
    "bf16": true,
    "gradient_checkpointing": true,
    "eval_ratio": 0.1,
    "seed": 42
  },
  "colab": {
    "drive_root": "/content/drive/MyDrive/whisper_lora"
  }
}
```

* **`train_colab.ipynb`**:
  * `nbformat: 4`, `nbformat_minor: 5` の有効な Jupyter Notebook JSON。
  * セル構成: (1) 概要 Markdown、(2) Google Drive マウント＆パス確認（`/content/drive/MyDrive/whisper_lora`）、(3) 依存パッケージインストール（`transformers`, `peft`, `datasets`, `accelerate`, `soundfile`, `librosa`, `jiwer` 等）、(4) `train_config.json` と `dataset/metadata.csv` 読み込み（`audiofolder` 互換 + `split` 列フィルタ）、(5) Whisper LoRA 学習ループ（VRAM に応じて `bf16`/`fp16` 自動判定、`gradient_checkpointing_kwargs={"use_reentrant": False}` を指定）、(6) アダプタ保存およびマージ済みモデルの `outputs/merged_model/` 保存＋簡易推論確認。
  * `drive_root` 等の設定値はバリデーション後に `json.dumps()` 経由でコードセルへ安全に埋め込み、生文字列補間によるコードインジェクションを防止する。

### 2.4 `outputs/eval_report.json` スキーマ（`version: 1`）

```json
{
  "version": 1,
  "created_at": "2026-12-06T17:10:00+09:00",
  "language": "ja",
  "target_summary": {
    "model_id": "outputs/merged_model",
    "sample_count": 2,
    "mean_cer": 0.05,
    "corpus_cer": 0.045
  },
  "base_summary": {
    "model_id": "openai/whisper-large-v3-turbo",
    "sample_count": 2,
    "mean_cer": 0.15,
    "corpus_cer": 0.14
  },
  "cer_delta": -0.095,
  "samples": [
    {
      "utterance_id": "001",
      "audio_relpath": "audio/001.wav",
      "reference": "おはようございます。",
      "hypothesis": "おはようございます。",
      "cer": 0.0,
      "base_hypothesis": "おはようございます",
      "base_cer": 0.1
    }
  ]
}
```

* `base_summary`、`base_hypothesis`、`base_cer`、`cer_delta` はベースモデル比較を行わない場合 `null` とする。
* `cer_delta` は `target_summary.corpus_cer - base_summary.corpus_cer` とし、負値がベースモデルからの改善（CER 低下）を表す。

## 3. バリデーション・セキュリティ制約

* **許可される入力形式**:
  * 台本ファイル: `.txt`（1 行 1 発話、前後の空白除去、`#` 開始行と空行をスキップ）、`.csv`（`text` または `transcription` 列が必須）、`.jsonl`（各行 JSON オブジェクトの `text` または `transcription` 文字列が必須）。いずれも UTF-8（BOM あり入力は先頭 BOM を剥がして受け付け可、出力は常に BOM なし）とする。
  * 発話テキスト: 制御文字（`\r`, `\n`, `\t`, NUL 等）を除去・正規化した後、1〜500 文字であること。
  * 発話 `id`: `^[0-9]{3,}$`（ASCII 数字 3 桁以上）であること。
  * `language`: 制御文字・改行・行区切り文字（`Cc` / `Zl` / `Zp` / BOM）を含まず、`^[A-Za-z]{2,3}([-_][A-Za-z0-9]{1,8})?$`（最大 16 文字）に一致すること。
  * 録音 WAV: `16000` Hz / `1` ch / `16-bit` PCM、長さ `0.2 <= duration_sec <= 30.0`。
* **拒否する入力（パストラバーサル / コマンドインジェクション / 境界外値）**:
  * プロジェクトルート外または出力先ルート外を指す相対パス（`..`）・絶対パス混入・シンボリックリンクによるルート外脱出・NUL バイト `\0` を含むパス。
  * 発話数 0 件の台本、ID 重複、許可外拡張子の台本。
  * 既存 `project.json` があるディレクトリへの `init` 上書き実行（`ValidationError` 終了コード `1` で拒否）。
  * `project.json` 読み込み時は `version == 1`・`language` 形式・発話 `id` 形式・ID 重複・不正 `status`・`status` と付随フィールドの整合（`recorded` は `audio_relpath`/`duration_sec`/`recorded_at` 非 null 必須、`pending` はすべて null 必須）・`audio_relpath` の `path_guard` 境界検証を実施する（スキーマ・形式破損は終了コード `1`、パス境界違反は終了コード `3`）。
  * `source_id` は `ju:` + ju の ID（`^[A-Za-z0-9_-]{1,64}$`）の文字列で、プロジェクトの中で重複させない（違反は終了コード `1`）。録り直し・スキップ・破棄では変えない。
  * ju の取り込み（`import-ju`）: manifest `ju_manifest.jsonl` は入力フォルダ直下のリンクでないファイル・50 MB 以下・UTF-8。各行は `source == "ju"`・`id` の形式（Windows の予約名を除く）・`file_name == "audio/<id>.wav"` の完全一致・正規化後 1〜500 文字の `transcription`・タイムゾーンつきの `recorded_at` を満たし、音声は AudioSpec と 0.2〜30.0 秒（PCM の実長）を満たすこと。違反は **その行だけ** 拒否して理由を表示する。反映の直前に `project.json` を読み直して計画時の内容と比べ（`updated_at` は秒単位なので内容で比べる）、書き先の WAV がすでにあれば中止する。音声か `project.json` の書き込みに失敗したら、その回に書いた音声を消す。
  * `drive_root` は `/` 始まりの非空 POSIX パスとし、制御文字・NUL バイト・`..` セグメントを禁止する。
  * エクスポート時に録音済み発話が 2 件未満（`train` と `validation` を各 1 件以上確保できないためエラーとする）。
  * CSV 出力における数式インジェクション対策は不要（学習用書き起こし本文を改変すると正解ラベルが壊れるため、書き起こし本文は改変せず標準 CSV エスケープのみ行う）。ただし `file_name` には `audio/<id>.wav` 以外の文字列を許可しない。
  * 学習パラメータの境界外値（`learning_rate <= 0`, `num_train_epochs < 1`, `lora.r < 1`, `0.0 < eval_ratio < 0.5` の範囲外など）。
* **デフォルト値・NULL / 空値の扱い**:
  * 未録音の発話: `status = "pending"`, `audio_relpath = null`, `duration_sec = null`, `recorded_at = null`, `retake_count = 0`。
  * スキップされた発話: `status = "skipped"`（後から録音して `recorded` に復帰可能）。
  * `project_name` 省略時は台本ファイル名（拡張子なし）をサニタイズして採用し、サニタイズ後に空になった場合は `"seimon_project"` へフォールバックする。

## 4. 状態遷移・処理フロー

### 4.1 発話（`Utterance`）の状態遷移

| 状態 | トリガー / 条件 | 遷移後・期待される挙動 |
| :---- | :---- | :---- |
| `pending` | 録音完了＆WAV 仕様検証通過（`0.2s <= duration <= 30.0s`） | `recorded` に遷移。一時ファイルへ書き出し後に `audio/<id>.wav` へ原子的置換し、`audio_relpath`, `duration_sec`, `recorded_at` を更新。`retake_count` は `0` のまま。 |
| `pending` | スキップ操作 | `skipped` に遷移。エクスポート対象外。 |
| `recorded` | 個別録り直し完了＆WAV 仕様検証通過 | `recorded` のまま、`audio/<id>.wav` を一時ファイル経由で原子的に上書きし、`retake_count += 1`、`duration_sec`, `recorded_at` を更新。録音途中キャンセルや失敗時は旧 WAV を保持する。 |
| `recorded` | スキップ / 録音破棄操作 | スキップ（`skipped`）時は既存の音声ファイルを保持してエクスポート対象外とする。録音破棄（`pending` へ戻す）時は音声ファイルを削除し `audio_relpath = null`, `duration_sec = null`, `recorded_at = null` に戻す。 |
| `skipped` | 後から録音を実行＆検証通過 | `recorded` に遷移。 |

* **永続化順序と障害時の許容範囲**:
  * **録音確定 / 録り直し時**: 先に `audio/<id>.wav` を一時ファイル経由で原子的置換し、その後 `project.json` を原子的保存する。WAV 書き込み成功後に `project.json` 保存が失敗した場合、新しい WAV ファイルに対してメタデータが古い（または `pending` の）まま残るずれを許容する（`project.json` が存在しない WAV を参照する不整合を防ぐためであり、同一発話の再録音で修復可能）。
  * **録音破棄時**: 先に `project.json` を `pending`（音声フィールド `null`）として保存し、その後 `audio/<id>.wav` を削除する。削除失敗時は孤立 WAV が残るのみで、`project.json` が欠損 WAV を参照する不整合を防ぐ。
* **録音セッション対象決定**:
  * 引数なし（`--id` / `--from` 省略）の既定再開時は、`status == "pending"` の発話のみを順番に対象とし、途中の `recorded` / `skipped` 発話への意図しない上書きを防ぐ。
  * 個別録り直しは `--id <id>`、特定 ID 以降の全走査は `--from <id>` を明示指定する。

### 4.2 エクスポート・学習・評価のデータフロー

1. `Project` から `status == "recorded"` の発話のみを抽出し、元 WAV の実在・AudioSpec・境界内パスを再検証する。
2. 固定シード `seed` と `eval_ratio` で決定論的に `train` / `validation` に分割する（両 split に最低 1 件保証）。
3. 出力先ディレクトリへ `dataset/audio/<id>.wav` を原子的に書き出し、続いて `dataset/metadata.csv`・`train_config.json`・`train_colab.ipynb` を原子的に書き出す。再エクスポート時に既存 `<out_dir>/whisper_lora/` がある場合は、これらすべての書き出し完了後に `path_guard` 境界内で今回の出力対象外の古い `.wav` を `dataset/audio/` から削除して整合性を保つ（途中で失敗した場合は古い `.wav` を削除しない）。
4. ローカル学習（`training`）は `--dataset-dir` 省略時に `<project_dir>/outputs/dataset/` を既定として自動準備・利用し、`dataset/metadata.csv` と `train_config.json` を入力に LoRA 学習を行って `outputs/lora_adapter/` と `outputs/merged_model/` を出力する（`--export-gguf` または GUI チェックボックス有効時は `outputs/model.gguf`、`--export-ggml` 時は `outputs/ggml-model.bin` を生成）。
5. モデル変換（`conversion`）は既存の HF Whisper モデルディレクトリ（`.safetensors` / `pytorch_model.bin`, `config.json`, `tokenizer.json` or `vocab.json`）から GGUF v3（`.gguf`, 既定）または `whisper.cpp` 互換 GGML（`.bin`）を書き出す。
6. 評価（`evaluation`）は `--dataset-dir` 省略時に `<project_dir>/outputs/dataset/`（未生成時は `project.json` からの決定論的分割）の `validation` 分割に対して推論し、`outputs/eval_report.json` に CER とサンプルごとの比較結果を保存する。
   * `--out` 省略時は `<project_dir>/outputs/eval_report.json` へ保存し、明示指定された相対パスは `export --out` / `--dataset-dir` と同じくカレントディレクトリ基準で解決する（解決先がプロジェクト配下に入る場合は途中のシンボリックリンク／ジャンクションを拒否する）。
   * `--model` / `--compare-base` は (1) プロジェクト基準の既存ローカルパス → (2) カレントディレクトリ基準の既存ローカルパス → (3) Hugging Face Hub モデル ID の順で解決する。ただし絶対パス・ドライブ文字や区切り文字を含むパス・`outputs/` 等のローカルパス形式が存在しない場合は、Hub へ問い合わせず `ValidationError`（終了コード `1`）とする。

## 5. エラー方針・終了コード

Core 層は例外型（`shared/errors.py` に定義するドメイン例外）を送出し、Presentation 層（CLI / GUI）で終了コードやユーザー向けメッセージ・ダイアログへ変換する。

| コード | 種別 | 発生条件 |
| :---- | :---- | :---- |
| `0` | 正常終了 | コマンド / GUI 処理が正常に完了した |
| `1` | 一般エラー / バリデーション失敗 | 台本形式不正、発話 0 件、録音件数不足、WAV 仕様違反、学習設定値エラー |
| `2` | CLI 引数エラー | `argparse` による不正なフラグ・必須引数欠落 |
| `3` | セキュリティ / パス境界違反 | パストラバーサル、ルート外シンボリックリンク、NUL バイト混入 |
| `4` | 音声デバイス / I/O エラー | マイク未接続、再生デバイスエラー、`sounddevice` 録音/再生失敗 |
| `5` | 学習・評価ランタイムエラー | ML 依存（`torch`/`transformers`/`peft`）未導入、CUDA/メモリ不足、モデル読み込み失敗 |
