# コードレビュー知見（`code_review.md`）

## エラー処理・境界契約
- Infra 層のディレクトリ作成・ファイル探索・原子的書き込み（`mkdir` / `exists` / `resolve` / `os.replace` 等） → 発生する `OSError` は `SeimonError`（`SecurityBoundaryError` 等）を潰さずに捕捉し、`ValidationError`（終了コード 1）等へ変換すること（未捕捉の `OSError` が CLI からトレースバックで落ちるのを防ぐため）。
- 標準ライブラリの入力パーサ（`csv.DictReader`, `json.loads` 等） → 巨大フィールド制限や NUL バイトによる `csv.Error`、深い入れ子の `RecursionError`、規格外定数 `NaN`/`Infinity`（`parse_constant`・`allow_nan=False`・`math.isfinite` で拒否）を含めてすべて捕捉し、`ValidationError` へ変換すること（CLI でトレースバック終了や規格外 JSON 伝播を防ぐため）。
- サイズ上限付きファイル読み込み → `stat().st_size` で事前検査してから全体を読むのではなく、`open(..., "rb")` で `上限 + 1` バイトだけ読んでサイズ判定し、TOCTOU による超過読み込みを防ぐこと。
- `project.json` の新規作成（`init` 等） → `exists()` 確認後に `os.replace` するのではなく、一時ファイル書き出し後に `os.link` を使い、`FileExistsError` 以外の `OSError`（Windows FAT/exFAT の `EINVAL` 等も含む）はすべて `open(..., "x")` 確保＋`os.replace` へフォールバックすること。
- `project.json` の読み込み検証 → `audio_spec` の既定値（16000 Hz / 1 ch / 2 bytes）一致、発話 `id` 形式（`^[0-9]{3,}$`）、および `status` と付随フィールド（`recorded` は必須非 null、`pending` は null 必須）の整合を検証し、後続フェーズのパス構築や集計の不整合を入口で防ぐこと。
- 対話録音セッションでのテイク検証失敗 → 録音直後の `ValidationError`（短すぎ・長すぎ等）はセッション全体を終了コード `1` で落とさず、そのテイクだけを破棄して同一発話のメニューへ戻すこと。
- WAV ファイルと `project.json` の更新順序 → 録音確定時は「WAV 原子的置換 → `project.json` 保存」、録音破棄時は「`project.json` で `pending` 確定 → WAV 削除」の順にし、`project.json` が欠損 WAV を指す不整合を防ぐこと。
- プロジェクト内サブディレクトリ（`audio/` 等）のパス検証 → `resolve()` がルート内であっても途中のシンボリックリンク／ジャンクションによる別ファイル上書きを防ぐため、親からターゲットまでの各コンポーネントでリンク／ジャンクションを拒否すること。
- 任意出力パス（`eval --out` 等）の相対パス解決 → 既存ファイルの有無や接頭辞でプロジェクト基準と CWD 基準を切り替えず、省略時のみ `<project_dir>/outputs/...`、明示指定の相対パスは一貫して CWD 基準に統一し、解決先がプロジェクト内に入る場合は途中のリンク／ジャンクション検査を適用すること。
- 録音ストリーム等のリソース解放 → 録音開始から停止までの入力待ち区間は `try/finally`（または例外時クリーンアップ）で `stop_recording()` を必ず呼び、中断時にデバイスストリームを開放し漏らさないこと。
- 非同期 GUI における録音開始・停止・終了クリーンアップの排他 → デバイスの `start_recording()` 完了前に `is_recording = True` を公開すると開く前の `stop_recording()` と競合してストリームがリークするため、デバイス起動中は `is_busy` で操作をロックし、起動成功後にのみ `is_recording = True` へ遷移させ、`cancel_recording_if_active()` も `is_busy` を尊重すること。
- GUI ウィンドウの終了処理（WM_DELETE_WINDOW） → `is_busy` の間は `root.destroy()` を即時実行せず、進行中の書き込み・エクスポート・録音起動が完了するまで `root.after(...)` で待機してから `cancel_recording_if_active()` と破棄を行うこと（daemon スレッドの途中打ち切りによる `project.json`・WAV・エクスポートの不整合やストリームリークを防ぐため）。
- `whisper_lora/` 再エクスポートの更新順序 → 「WAV 原子的書き出し → `metadata.csv`・設定・ノートブックの原子的書き出し → 対象外 WAV の削除」の順にし、書き込み失敗時に古い `metadata.csv` が削除済み WAV を参照する不整合を防ぐこと。
- 大量バイナリ（WAV 等）のエクスポート検証とコピー → 全件の事前ヘッダ検証で欠損・破損を早期拒否したうえで、コピー時は全件をメモリに溜め込まず 1 件ずつ「上限サイズ付き読み込み → 読んだバイト列をメモリ上で再検証 → 原子的書き出し」とし、メモリ増大と TOCTOU を防ぐこと。

## Core 層のテキスト処理・アーキテクチャ規約
- Core 層（`service.py` / `model.py`）での行分割 → `str.splitlines()` を使わず `\r\n` / `\r` 正規化後の `split("\n")` を使うこと（`splitlines()` は U+2028・U+0085 等でも行を分けてしまい JSONL/TXT の 1 発話が分断・破損するため）。また `io.StringIO` 回避のために Core へ `io` を import しないこと。
- Core 層での名前・識別子入力（`project_name`, `language` 等） → 前後空白の `strip()` だけでなく、制御文字・改行・行区切り文字（`Cc` / `Zl` / `Zp` / BOM）の拒否、形式制約（`language` 等）、上限長チェックを Core で実施すること。

## OS 差異・テスト
- Windows 環境でのルート外リンク脱出テスト → 権限不足で `os.symlink` が `OSError` になる場合はテストをスキップせず、ディレクトリジャンクション（`mklink /J`）等を使って本物のリンク経由の `SecurityBoundaryError` を検証すること。ファイル（manifest 等）へのリンクを確かめるテストでも、同じ名前のジャンクションをルート外のディレクトリに向けて代用する。

## ML・出力契約
- Whisper + PEFT LoRA + `gradient_checkpointing=True` の学習設定 → `Seq2SeqTrainingArguments` に `gradient_checkpointing_kwargs={"use_reentrant": False}`（またはエンコーダ入力の勾配有効化）を指定すること（既定の `use_reentrant=True` では凍結モデルの入力が勾配を持たず `trainer.train()` 開始時に失敗するため）。
- Whisper への `language` 受け渡し → プロジェクト側で `ja-JP` 等の地域付きコードを許容する場合でも、`WhisperProcessor` へ渡すエクスポート・学習設定では主言語コード（例: `ja`）へ正規化すること。
- Whisper 学習データローダの `datasets>=4` 音声デコード → `load_dataset("audiofolder")` + `Audio()` の自動デコードは `torchcodec` と FFmpeg を要求するため、ローカル学習では `Dataset.from_list` と標準 `wave` + `numpy` による 16kHz/mono/16-bit WAV 直接デコードを用いること（`uv sync --extra train` だけで完結させるため）。
- Whisper Seq2Seq Collator の先頭トークン除去 → `tokenizer.bos_token_id`（`<|endoftext|>`）ではなく `model.config.decoder_start_token_id`（`<|startoftranscript|>`）と `labels[:, 0]` を比較して取り除くこと（`bos_token_id` 判定では先頭が除去されず学習時のデコーダ入力で `<|startoftranscript|>` が二重になり推論とずれるため）。
- 評価モデル引数のローカルパス / Hub ID 判別 → 絶対パス・区切り文字・`outputs/` 等のローカルパス形式が存在しない場合に Hugging Face Hub ID としてネットワーク問い合わせへ流さず、推論前に `ValidationError`（終了コード 1）で学習実行やパス確認を案内すること。
