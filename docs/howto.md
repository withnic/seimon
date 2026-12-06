# seimon 使い方ガイド（How-to）

このガイドでは、**seimon** を使って台本から音声データセットを収録し、**Google Colab** または **ローカル GPU（RTX 3090 等）** で Whisper LoRA ファインチューニングと CER 評価を行う具体的な手順を解説します。

---

## 目次

1. [台本ファイルを準備する](#1-台本ファイルを準備する)
2. [ローカルで録音・個別録り直しする（GUI / CLI）](#2-ローカルで録音個別録り直しするgui--cli)
3. [Google Colab で学習させる（`MyDrive/whisper_lora/` 連携）](#3-google-colab-で学習させるmydrivewhisper_lora-連携)
4. [ローカル GPU（RTX 3090 等）で学習させる](#4-ローカル-gpurt-3090-等で学習させる)
5. [GGUF (`.gguf`) / GGML (`.bin`) 形式へ変換する](#5-gguf-gguf--ggml-bin-形式へ変換する)
6. [文字起こし・CER（文字誤り率）評価とベースモデル比較](#6-文字起こしcer文字誤り率評価とベースモデル比較)
7. [トラブルシューティング・終了コード一覧](#7-トラブルシューティング終了コード一覧)

---

## 1. 台本ファイルを準備する

入力台本は **UTF-8** で保存し、ファイルサイズは 10MB 以内、各発話は **1〜500 文字** にしてください（制御文字は自動で除去されます）。以下の 3 形式に対応しています。

### `.txt` 形式（一番手軽）
1 行につき 1 発話を書きます。空行と `#` から始まるコメント行は無視されます。

```text
# 挨拶パート
おはようございます。今日の予定を確認します。
音声認識の精度を上げるために、このセリフを録音しています。
```

### `.csv` 形式
`text` 列または `transcription` 列が必須です（他の列があっても無視されます）。

```csv
id,text,note
1,おはようございます。今日の予定を確認します。,通常トーン
2,"はい、承知しました。すぐに対応します。",丁寧
```

### `.jsonl` 形式
各行に `text` または `transcription` キーを持つ JSON オブジェクトを並べます。

```jsonl
{"text": "おはようございます。今日の予定を確認します。"}
{"transcription": "次のテストフレーズを読み上げます。"}
```

---

## 2. ローカルで録音・個別録り直しする（GUI / CLI）

### 事前セットアップ（初回のみ）

```sh
uv sync --project .
```

録音・再生はすべて **16,000 Hz / モノラル / 16-bit signed PCM WAV** で保存されます。1 発話あたりの長さは **0.2 秒以上 〜 30.0 秒以下**（Whisper の 30 秒窓仕様）である必要があります。

### 方法 A: デスクトップ GUI で録音する（推奨）

#### Windows（ダブルクリック起動）
リポジトリ直下の **[seimon.bat](../seimon.bat)** をダブルクリックします。
- 初回のみ `uv sync` による環境準備が自動実行され、準備完了後にコンソール画面を残さず GUI が開きます。
- `seimon.bat` のショートカットをデスクトップに置いておくとワンクリックで起動でき、プロジェクトフォルダを `seimon.bat` へドラッグ＆ドロップするとそのプロジェクトを直接開いて起動します。

#### コマンドで起動する場合

```sh
uv run --project . python -m seimon
```

既に作成済みのプロジェクトを直接開いて起動する場合：

```sh
uv run --project . python -m seimon gui ./my_project
```

#### GUI での操作手順
1. **マイク・出力デバイスの選択（必要に応じて）**: 画面上部の **「マイク」** / **「出力」** ドロップダウンから、録音に使うマイクと再生確認に使うスピーカー／ヘッドホンを選べます（既定はシステム標準。USB マイク等を後から繋いだ場合は **「更新」** ボタンで再読み込みできます）。
2. **新規プロジェクト作成**: ツールバーの **「台本から新規作成」** をクリックし、台本ファイル（`.txt` / `.csv` / `.jsonl`）と、保存先のプロジェクトディレクトリを選択します。
   * 選択したディレクトリに `project.json` と `audio/` フォルダが作成されます（既存の `project.json` がある場合は誤上書き防止のためエラーになります）。
3. **中断後の再開**: 2 回目以降は **「既存プロジェクトを開く」** からプロジェクトフォルダを選ぶだけで、前回の状態から続きを始められます。
4. **1 発話ずつ録音する**:
   * 左ペインの一覧から発話をクリックすると、右ペインに読み上げセリフが大きく表示されます。
   * **「録音開始」** をクリックしてマイクに向かって話し、話し終えたらボタン（表示が **「録音停止」** に変化）を押して確定します。
   * **「次の未録音」** を押すと、まだ録音していない次のセリフへ移動します。
   * **「スキップ」** を押すとそのセリフを `スキップ` 状態にできます（後から録音し直すことも可能です）。
5. **再生確認と個別録り直し**:
   * **「再生」** ボタンで録音した音声を確認できます。
   * 言い間違えた発話やノイズが入った発話だけやり直したい場合は、左の一覧からその発話（状態が `録音済`）を選び、再度 **「録音開始」→「録音停止」** を押します。
   * リテイク回数（`リテイク` 列）がカウントアップされ、WAV ファイルが安全に差し替えられます（録音途中でキャンセルやエラーが起きても、既存の良質な WAV ファイルは壊れません）。

### 方法 B: 補助 CLI で録音する

```sh
# 1. 台本からプロジェクト初期化
uv run --project . python -m seimon init ./my_project --script ./script.txt --name my_voice --language ja

# 2. 進捗確認
uv run --project . python -m seimon status ./my_project

# 3. 対話録音（未録音の発話から順に進む）
uv run --project . python -m seimon record ./my_project

# 4. 特定 ID だけ個別に録り直す（例: 003 番のみ）
uv run --project . python -m seimon record ./my_project --id 003

# 5. 指定 ID から再開する（例: 005 番から）
uv run --project . python -m seimon record ./my_project --from 005
```

`record` の対話プロンプトでは、以下のキーで操作します：
- `Enter`: 録音開始 → もう一度 `Enter` で録音停止・一時保存
- `p`: 録音した音声を再生確認
- `n`（または `Enter`）: 現在の録音を確定して次へ進む
- `r`: 同じ発話を録り直す
- `s`: スキップする
- `q`: 途中終了する（確定済みの発話はすべて `project.json` に保存されています）

---

## 3. Google Colab で学習させる（`MyDrive/whisper_lora/` 連携）

ローカルに強力な GPU がない場合や、クラウド上でまとめて学習したい場合は、`whisper_lora/` パッケージを書き出して Google Drive 経由で Colab を回します。

### Step 1: `whisper_lora/` をエクスポートする

> **注意**: train と validation に最低 1 件ずつ割り当てるため、**録音済み発話が 2 件以上** 必要です（実運用では数十〜数百発話以上を推奨）。

- **GUI の場合**: ツールバーの **「whisper_lora/ エクスポート」** をクリックし、出力先親ディレクトリを選択します。
- **CLI の場合**:

```sh
uv run --project . python -m seimon export ./my_project --out ./out
```

よく使うオプション：
- `--eval-ratio 0.1`: 検証分割の割合（`0.0 < eval_ratio < 0.5`、既定 `0.1`）
- `--seed 42`: train / validation 分割の乱数シード（既定 `42`）
- `--base-model openai/whisper-large-v3-turbo`: 学習対象モデル（既定 `openai/whisper-large-v3-turbo`）
- `--drive-root /content/drive/MyDrive/whisper_lora`: Colab ノートブック内の作業ディレクトリ（既定 `/content/drive/MyDrive/whisper_lora`）

出力されるフォルダ構成：

```text
<out_dir>/whisper_lora/
├── train_colab.ipynb     # Google Drive マウント〜LoRA 学習〜マージ保存用ノートブック
├── train_config.json     # 学習ハイパーパラメータ設定
└── dataset/
    ├── metadata.csv      # file_name,transcription,split（Hugging Face audiofolder 互換）
    └── audio/
        ├── 001.wav
        ├── 002.wav
        └── ...
```

### Step 2: Google Drive の `MyDrive/` にアップロードする

エクスポートされた `whisper_lora` フォルダごと、Google Drive のマイドライブ直下（`MyDrive/whisper_lora/`）にドラッグ＆ドロップでアップロードします。

（※ `--drive-root` を `/content/drive/MyDrive/custom/whisper_lora` のように変更した場合は、そのパスに配置してください）

### Step 3: Google Colab でノートブックを実行する

1. Google Drive 上の `MyDrive/whisper_lora/train_colab.ipynb` を右クリック → **「アプリで開く」→「Google Colaboratory」** を選びます。
2. メニューの **「ランタイム」→「ランタイムのタイプを変更」** から **GPU**（T4 / L4 / A100 等）を選択して保存します。
3. 上のセルから順番に実行します（Google Drive マウントの許可ポップアップが出たら承認してください）。
   * 依存ライブラリのインストール、`train_config.json` と `dataset/metadata.csv` の読み込み、`split` 列による `train` / `validation` 分割、LoRA 学習、アダプタのマージが順番に実行されます。
4. 完了すると、Google Drive 上の以下に出力が保存されます：
   * `MyDrive/whisper_lora/outputs/lora_adapter/`: PEFT LoRA アダプタ
   * `MyDrive/whisper_lora/outputs/merged_model/`: マージ済みの Hugging Face 形式 Whisper モデル

---

## 4. ローカル GPU（RTX 3090 等）で学習させる

ローカルに NVIDIA GPU（RTX 3090 24GB など）がある場合は、Google Colab を経由せずローカルで直接 LoRA 学習とマージを実行できます。

### Step 1: 学習・評価用の追加依存をインストールする

```sh
uv sync --project . --extra train
```

> **Windows + NVIDIA GPU での補足**: 標準の PyPI 版 `torch` で CUDA が有効にならない環境では、お使いの CUDA バージョンに合わせた PyTorch 公式インデックスを使って追加同期するか、`--extra train` の後に CUDA 対応の PyTorch ホイールを入れてください（例: `uv pip install` は使わず `uv sync` 構成を維持するか、`pyproject.toml` に CUDA 用 index を設定します）。

### Step 2: 学習を実行する

#### GUI から実行する場合
1. GUI 右下の **「学習」** タブを開きます。
2. 必要に応じて以下を設定します（空欄や既定値のままで動作します）：
   * **ベースモデル**: 既定 `openai/whisper-large-v3-turbo`
   * **エポック数**: 既定 `5`
   * **学習率**: 既定 `0.0001`（`1e-4`）
   * **データセット (任意)**: 未指定ならプロジェクト配下の `outputs/dataset/` を自動準備して使います（`export` 済みの `dataset/` を指定することも可能）
   * **設定 JSON (任意)**: `train_config.json` を使う場合に指定（プロジェクトディレクトリ配下のファイルのみ許可）
3. **「ローカル LoRA 学習」** をクリックします。実行中のログは **「実行ログ」** タブに流れます。

#### CLI から実行する場合

```sh
# 既定設定（openai/whisper-large-v3-turbo / RTX 3090 向け bf16 + gradient checkpointing）で学習
uv run --project . --extra train python -m seimon train ./my_project

# モデル・エポック・学習率を上書きして学習
uv run --project . --extra train python -m seimon train ./my_project \
  --base-model openai/whisper-small \
  --epochs 3 \
  --lr 5e-5

# 独自の train_config.json（プロジェクトディレクトリ配下）や既存 dataset を指定して学習
uv run --project . --extra train python -m seimon train ./my_project \
  --config ./my_project/train_config.json \
  --dataset-dir ./my_project/outputs/dataset
```

### Step 3: 学習結果の出力先

学習が成功すると、プロジェクト配下に以下が保存されます：
- `<project_dir>/outputs/lora_adapter/`: PEFT LoRA アダプタ重み
- `<project_dir>/outputs/merged_model/`: アダプタをベースモデルにマージした Hugging Face 形式モデル（`WhisperProcessor` 含む）
- `<project_dir>/outputs/model.gguf`: GGUF 変換有効時（GUI チェックボックス ON または `train --export-gguf`）に出力される Hex / `transcribe.cpp` 用モデル
- `<project_dir>/outputs/ggml-model.bin`: `train --export-ggml` 指定時に出力される `whisper.cpp` 用バイナリモデル

---

## 5. GGUF (`.gguf`) / GGML (`.bin`) 形式へ変換する

学習済みの Hugging Face 形式モデル（`merged_model/` や既存の `.safetensors` フォルダ）を、**Hex（`transcribe.cpp`）等で使える GGUF 形式（`.gguf`, 既定）** または `whisper.cpp` 用 GGML 形式（`.bin`）へ変換できます。`.safetensors` 形式のモデルは `--extra train` なしの軽量環境でも変換可能です。

### GUI から変換する場合
1. **「学習」** タブの **「学習後に GGUF (.gguf / Hex・transcribe.cpp 用) へ自動変換」** にチェックを入れた状態で学習を実行すると、学習完了後に自動で `outputs/model.gguf` が作成されます。
2. 既に学習済みのモデルフォルダを変換したい場合は、プロジェクトを開いていない状態でも **「既存モデルを GGUF / GGML に変換...」** ボタンからモデルフォルダと出力先ファイル（`.gguf` または `.bin`）を選択して変換できます。

### CLI から変換する場合

```sh
# 学習と同時に GGUF (.gguf) を出力する
uv run --project . --extra train python -m seimon train ./my_project --export-gguf

# プロジェクトの outputs/merged_model を outputs/model.gguf に変換
uv run --project . python -m seimon convert ./my_project

# 既存のモデルフォルダ単体を GGUF に変換
uv run --project . python -m seimon convert --model ./path/to/merged_model --out ./model.gguf --format gguf --dtype f16

# whisper.cpp 用 GGML (.bin) に変換する場合
uv run --project . python -m seimon convert --model ./path/to/merged_model --out ./ggml-model.bin --format ggml --dtype f16
```

---

## 6. 文字起こし・CER（文字誤り率）評価とベースモデル比較

学習したモデルが自分の発話に対してどれだけ精度向上したかを、`validation` 分割データで定量確認できます（`--extra train` が必要です）。

### GUI から評価する場合
1. GUI 右下の **「評価（CER）」** タブを開きます。
2. **「評価モデル」** に学習済みモデルを指定します（既定値 `outputs/merged_model` のままでローカル学習直後のモデルを評価できます）。
3. 学習前モデルと比べたい場合は **「ベースモデル比較:」** にチェックを入れ、比較元のモデル ID（例: `openai/whisper-large-v3-turbo`）を入力します。
4. **「CER 評価を実行」** をクリックします。結果サマリとサンプル別の比較結果が画面下部のテーブルと「実行ログ」に表示されます。

### CLI から評価する場合

```sh
# マージ済みモデル単体を評価
uv run --project . --extra train python -m seimon eval ./my_project \
  --model outputs/merged_model

# ベースモデルと比較して改善幅（cer_delta）を確認
uv run --project . --extra train python -m seimon eval ./my_project \
  --model outputs/merged_model \
  --compare-base openai/whisper-large-v3-turbo
```

### 評価レポート（`outputs/eval_report.json`）の見方

評価結果は `<project_dir>/outputs/eval_report.json`（`--out` で変更可）に保存されます：
- `target_summary.corpus_cer`: 評価対象モデルのコーパス全体の文字誤り率（小さいほど高精度、`0.0` が完全一致）
- `target_summary.mean_cer`: 発話ごとの CER の平均値
- `cer_delta`: `target_summary.corpus_cer - base_summary.corpus_cer`（**マイナス値であればベースモデルより誤り率が減少し改善**したことを意味します）
- `samples[]`: 発話 ID ごとの `reference`（正解台本）、`hypothesis`（学習後モデルの結果）、`base_hypothesis`（ベースモデルの結果）、それぞれの CER

---

## 7. トラブルシューティング・終了コード一覧

### 終了コード

| コード | 種別 | 主な原因と対処 |
| :---: | :--- | :--- |
| `0` | 正常終了 | 正常に完了 |
| `1` | バリデーション / 一般エラー | 台本が空・非 UTF-8・必須列欠落、既存 `project.json` への `init` 重複、録音済みが 2 件未満で `export`、WAV 長さが 0.2 秒未満または 30 秒超、パラメータ境界外 |
| `2` | CLI 引数エラー | サブコマンドやフラグの指定誤り（`--help` で確認） |
| `3` | セキュリティ / パス境界違反 | プロジェクト外を指す `..` やシンボリックリンク、NUL バイト混入、`--config` にプロジェクト外のファイルを指定 |
| `4` | 音声デバイス / I/O エラー | マイク／スピーカー未接続、PortAudio ドライバ未検出、音声デバイス利用中の競合 |
| `5` | 学習・評価ランタイムエラー | `--extra train`（`torch`, `transformers`, `peft`, `datasets` 等）が未インストール、VRAM 不足、モデル読み込み失敗 |

### よくある質問・対処

* **「ML dependencies are not installed...」というエラー（終了コード `5`）が出る**
  * 録音・エクスポート用の軽量環境で `train` または `eval` を実行した状態です。`uv sync --project . --extra train` を実行してから `--extra train` 付きで起動してください。
* **録音エラーが起きると前の音声ファイルが消えてしまいませんか？**
  * いいえ。録り直し時は一時ファイルへ書き込んで検証に成功してから原子的に差し替えるため、キャンセルや録音失敗が起きても既存の良質な WAV はそのまま残ります。
* **RTX 3090（VRAM 24GB）でも学習中にメモリ不足（OOM）になる**
  * 発話が 30 秒近いものが多い場合は `train_config.json` で `per_device_train_batch_size` を `2` や `1` に下げ、`gradient_accumulation_steps` を増やして実効バッチサイズを維持してください。軽量な検証には `openai/whisper-small` や `openai/whisper-medium` から試すのも有効です。
* **Colab の無料 GPU（T4 16GB）で `large-v3-turbo` がメモリ不足になる**
  * `export` 時に `--base-model openai/whisper-medium`（または `openai/whisper-small`）を指定するか、出力された `train_config.json` の `per_device_train_batch_size` を `2` 程度に下げてから `MyDrive/whisper_lora/` へアップロードしてください。
