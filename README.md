# seimon

個人の声・独自語彙に合わせて Whisper 音声認識モデルを LoRA ファインチューニングするためのローカル録音スタジオ＆学習・評価ツールです。
デスクトップ GUI（`tkinter`、WebView 不使用）または CLI で台本を 1 発話ずつ録音・個別録り直しし、**Google Colab（`MyDrive/whisper_lora/`）向けエクスポート** と **ローカル GPU（RTX 3090 等）での LoRA 学習・CER 評価** の両方に対応しています。

## 主な機能

- **台本取り込み**: `.txt` / `.csv` / `.jsonl`（UTF-8）を 1 発話ずつ自動分割して連番 ID（`001`, `002`, ...）を採番
- **デスクトップ GUI & 補助 CLI**: セリフ一覧・進捗表示、16kHz / モノラル / 16-bit PCM WAV の録音・再生・特定発話だけの個別録り直し・スキップ・中断再開
- **Google Colab 連携エクスポート**: `whisper_lora/` 構成（`dataset/metadata.csv`, `dataset/audio/001.wav`, `train_config.json`, `train_colab.ipynb`）をそのまま出力
- **ローカル GPU LoRA 学習**: `openai/whisper-large-v3-turbo` 等（RTX 3090 向け `bf16` + gradient checkpointing 既定）を PEFT LoRA で学習し、マージ済み Hugging Face モデルを保存
- **CER（文字誤り率）評価**: 検証用データに対する文字起こし・CER 算出、ベースモデルとの比較レポート（`outputs/eval_report.json`）出力

---

## クイックスタート

### 1. 前提環境

- Python **3.11** 以上
- [uv](https://docs.astral.sh/uv/) **0.8.0** 以上

### 2. セットアップ

録音・エクスポート・Google Colab 向けデータセット作成のみを行う場合（軽量）：

```sh
uv sync --project .
```

ローカル GPU（RTX 3090 等）で直接 LoRA 学習・CER 評価まで行う場合（ML 依存を追加）：

```sh
uv sync --project . --extra train
```

### 3. 台本ファイルを用意する（例: `script.txt`）

UTF-8 で 1 行 1 セリフのテキストファイルを作成します（空行と `#` 始まりはコメントとして無視されます）。

```text
# サンプル台本
おはようございます。本日の作業を開始します。
次の音声認識テストへ進んでください。
ありがとうございました。
```

### 4. GUI を起動して録音する

#### Windows（クリックだけで起動・おすすめ）

リポジトリ直下の **[seimon.bat](seimon.bat)** をダブルクリックするだけで起動します（初回のみ自動で環境セットアップが走り、以降は黒いコンソール画面なしで GUI が開きます）。

- デスクトップへショートカットを作っておけば、どの場所からでもワンクリックで起動できます。
- 既存のプロジェクトフォルダを `seimon.bat` にドラッグ＆ドロップすると、そのプロジェクトを開いた状態で起動します。

#### コマンドで起動する場合

```sh
uv run --project . python -m seimon
```

1. ツールバーの **「台本から新規作成」** をクリックし、`script.txt` とプロジェクト保存先フォルダを選択します。
2. 左の一覧からセリフを選び、**「録音開始」** → 話し終えたら **「録音停止」** → **「再生」** で音声を確認します。
3. 録り直したい場合は同じセリフを選んで再度 **「録音開始」** を押すだけで、その発話だけを安全に録り直せます。

### 5. 学習させる（2 通りから選択）

#### ルート A: Google Colab で学習する（ローカル GPU 不要）

1. GUI 上部の **「whisper_lora/ エクスポート」** をクリックして出力先フォルダを選びます。
2. 生成された `whisper_lora/` フォルダを、Google Drive の **`MyDrive/whisper_lora/`** にアップロードします。
3. Google Drive 上の `train_colab.ipynb` を Google Colab で開き、GPU ランタイムを選択してセルを上から実行します。

#### ルート B: ローカル GPU（RTX 3090 等）で学習・評価する

1. GUI の **「学習」** タブを開き、必要に応じてモデルやエポック数を調整して **「ローカル LoRA 学習」** をクリックします（進捗は「実行ログ」タブに表示されます）。
2. 学習完了後、**「評価（CER）」** タブで **「ベースモデル比較:」** にチェックを入れ **「CER 評価を実行」** を押すと、学習前後の精度比較を確認できます。

---

## 詳しい使い方（How-to ガイド）

台本の詳しい形式（CSV / JSONL）、CLI での録音・個別録り直し、`MyDrive/whisper_lora/` での Colab 実行手順、ローカル RTX 3090 での学習・CER 評価、トラブルシューティングは以下を参照してください。

👉 **[詳細ガイド: docs/howto.md](docs/howto.md)**

---

## CLI コマンド早見表

GUI だけでなく、すべての操作を CLI からも実行できます（例：`uv run --project . python -m seimon <subcommand>`）。

| コマンド | 用途 | 実行例 |
| :--- | :--- | :--- |
| `gui`（または引数なし） | デスクトップ GUI を起動 | `uv run --project . python -m seimon gui ./my_project` |
| `init` | 台本から新規プロジェクト作成 | `uv run --project . python -m seimon init ./my_project --script ./script.txt --language ja` |
| `status` | 録音進捗サマリを表示 | `uv run --project . python -m seimon status ./my_project` |
| `record` | 対話 CLI で録音・個別録り直し | `uv run --project . python -m seimon record ./my_project --id 003` |
| `export` | `whisper_lora/` 一式を出力 | `uv run --project . python -m seimon export ./my_project --out ./out` |
| `train` | ローカル GPU で LoRA 学習 | `uv run --project . --extra train python -m seimon train ./my_project` |
| `eval` | 検証分割で CER 評価・比較 | `uv run --project . --extra train python -m seimon eval ./my_project --model outputs/merged_model --compare-base openai/whisper-large-v3-turbo` |

---

## 開発・検証コマンド

```sh
# フォーマット・Lint・軽量テスト（ML モデルなしの高速テスト）
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff format --check .
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff check .
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow"

# 一括検証フック
reifu hook verify

# 実モデルを使うスローテスト（slow extra 環境）
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify --extra slow pytest -m slow
```
