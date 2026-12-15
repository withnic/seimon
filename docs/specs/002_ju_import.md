# 002_ju_import — ju で集めた発話の取り込み仕様書

参照正本:
* `docs/design/01_project_overview.md`
* `docs/design/02_data_modeling.md`（Project・Utterance・AudioSpec、`project.json` のスキーマ）
* `docs/design/03_architecture.md`
* `docs/design/04_architecture_rules.md`
* ju 側の書き出し: ju リポジトリの `docs/specs/004_training_data_stock.md` §3.5

## 1. 背景・目的

音声入力アプリ ju は、日常の発話から選んだものを学習データとして書き出す（`ju-dataset-<YYYYMMDD>-<HHMMSS>Z/` に `metadata.csv`・`audio/<id>.wav`・`ju_manifest.jsonl`）。台本を読み上げた録音より、普段の話し方・よく使う語がそのまま入るので、本人向けの学習に効く。

本機能では、そのフォルダを seimon のプロジェクトに **取り込み**、台本で録音した発話と同じように書き出し・学習・評価に使えるようにする。ju では書き出しを何度も行い、直した文言を書き出し直すことがあるので、ju の発話 ID で重複を見分けて **マージ** する。

## 2. スコープ

### In-Scope

1. **既存のプロジェクトへの取り込み**: GUI の「ju から取り込む」と CLI の `seimon import-ju <project_dir> <ju_dataset_dir> [--apply]` で、ju の書き出しフォルダを開いているプロジェクトに取り込む。
2. **新しいプロジェクトの作成**: GUI の「ju データから新規作成」と `seimon import-ju <project_dir> <ju_dataset_dir> --new --name <name> [--language ja] --apply` で、空のフォルダに、取り込んだ発話だけのプロジェクトを作る。
3. **マージ**: 同じ ju の ID の発話がすでにあれば、文言が変わっていれば文言を更新し、同じなら飛ばす。新しい ID は末尾に足す。
4. **確認してから反映**: 取り込む前に、追加・更新・飛ばす・拒否の件数と拒否の理由を表示する。CLI は `--apply` を付けたときだけ書く（既定は表示だけ）。GUI は確認のダイアログで「取り込む」を押したときだけ書く。

### Out-of-Scope

* ju の `split` 列の採用（seimon の `eval_ratio` と乱数シードで分ける今の決め方をそのまま使う）。
* 取り込んだ発話の音声の差し替え（同じ ju の ID の 2 回目以降は文言だけを更新する）。
* ju 以外のデータセット（Hugging Face の audiofolder 一般）の取り込み。
* ju 側の変更。

## 3. 詳細仕様

### 3.1 データの変更

* `Utterance` に `source_id: str | None = None` を足す。ju から取り込んだ発話は `"ju:<ju の id>"`、台本の発話は `None`。
* `project.json` の `version` は `1` のまま。`source_id` は値があるときだけ書き、ないときは書かない。項目のない既存の `project.json` は `None` として読める。読み込みでは、`source_id` が文字列でない・`ju:` で始まらない・ju の ID の形式に合わない・プロジェクトの中で重複するときに `ValidationError` にする。
* 取り込んだ発話は `status: "recorded"`、`audio_relpath: "audio/<新しい id>.wav"`、`duration_sec` は WAV から求めた値、`recorded_at` は manifest の `recorded_at`、`retake_count: 0`。
* 新しい発話の `id` は、今の最大の番号 + 1 から順に振り、桁数は `max(3, 既存の id の最大の桁数)` でゼロ埋めする（番号が桁を超えたらそのまま長くなる。`validate_utterance_id` の「3 桁以上の数字」に合う）。

### 3.2 入力の読み込みと検証（Core の純粋関数 + Infra）

* 入力フォルダの中の `ju_manifest.jsonl` を正とする（`metadata.csv` は使わない）。ファイルがなければ「ju の書き出しフォルダではありません」で止める。
* 各行は JSON オブジェクトで、`source == "ju"`、`id` は `^[A-Za-z0-9_-]{1,64}$`、`file_name == "audio/<id>.wav"`、`transcription` は既存の `normalize_utterance_text` を通り 1〜500 文字、`recorded_at` は空でない文字列。合わない行は **その行だけ拒否** し、理由（行番号つき）を表示する。JSON として読めない行も同じ。manifest の中で同じ `id` が重なるときは、後の行を拒否する。
* 音声は入力フォルダを根にした `resolve_guarded_child` で解決し（`..`・絶対パス・シンボリックリンク・ジャンクションを拒否）、既存の `WavRepository.read_wav_metadata` で 16kHz・モノラル・16bit と、長さ 0.2〜30.0 秒を確かめる。合わない発話は拒否する。
* 空行は飛ばす。manifest の大きさは 50 MB まで（超えたら止める）。

### 3.3 マージの計画（Core の純粋関数）

* 入力: 今の `Project` と、検証を通った ju の発話の一覧。出力: `ImportPlan { add: [...], update: [(既存の id, 新しい文言)], skip: [...], reject: [(行番号, 理由)] }`。
* 同じ `source_id` の発話があれば、文言が違えば `update`（`status`・音声・`retake_count` は変えない）、同じなら `skip`。なければ `add`（`recorded_at` の古い順、同じなら ju の ID の順に新しい `id` を振る）。
* `add`・`update` がどちらも 0 件なら、反映しても何も書かない。

### 3.4 反映（Infra）

1. 書き込みの前に、`project.json` を読み直し、計画を作ったときの `updated_at` と違えば中止する（GUI で録音が並行して進んだ場合）。
2. `add` の音声を、プロジェクトの `audio/<新しい id>.wav` へ既存の `WavRepository.write_wav_atomic`（または同じ境界検査のコピー）で書く。既存のファイルがあれば中止する（上書きしない）。
3. すべての音声を書いたあとで、`project.json` を `write_json_atomic` で 1 回だけ書く（`updated_at` を今の時刻に）。音声の途中で失敗したら、その回に書いた音声を消してから止め、`project.json` は変えない。
4. 新規作成（`--new`）は、空のフォルダ（存在しないか中身がない）にだけ作る。発話が 1 件も足されないときは作らない。

### 3.5 GUI

* 画面上部に「ju から取り込む」「ju データから新規作成」を足す。フォルダを選ぶと計画を作り、件数と拒否の理由（最大 20 件、それ以上は件数）を確認のダイアログに出す。
* 取り込み後は発話の一覧と進捗を読み直す。取り込んだ発話は一覧で「ju」の印を出す。
* 処理は既存の GUI と同じく、重い I/O を UI のスレッドで長く止めない形で行う（既存の録音・学習の呼び出し方に合わせる）。

### 3.6 セキュリティ

* 入力フォルダの外のファイルを読まない（`resolve_guarded_child`）。プロジェクトの外に書かない。既存の音声・`project.json` を上書きしない（`project.json` は今の内容に足した結果で置き換える）。
* ju の文言は既存の正規化を通し、制御文字を含めない。

## 4. 受け入れ基準

### Core

- [ ] `source_id` を足しても既存の `project.json` を読み書きでき、値がないときは書かれないこと。不正な・重複した `source_id` が拒否されること
- [ ] manifest の各行の検証（`source`・`id`・`file_name`・文言・重複・壊れた JSON）で、その行だけが理由つきで拒否されること
- [ ] マージの計画（追加・文言の更新・飛ばす）と新しい `id` の振り方（桁数・並び）が正しいこと

### Infra / 結合

- [ ] 一時ディレクトリに作った ju の書き出しフォルダを取り込むと、`audio/` に WAV ができ、`project.json` に発話が足されること
- [ ] 同じフォルダを 2 回取り込むと何も変わらず、文言を直した書き出しを取り込むと文言だけが更新されること
- [ ] 形式の違う WAV・長さが範囲外の WAV・入力フォルダの外を指す `file_name`・シンボリックリンクが拒否されること
- [ ] 計画を作ったあとに `project.json` が変わったら反映を中止すること。音声の途中で失敗したら `project.json` が変わらないこと
- [ ] `--new` で空のフォルダにプロジェクトができ、空でないフォルダでは止まること。`--apply` なしでは何も書かれないこと

### 手動確認

- [ ] ju で書き出したフォルダを GUI から取り込み、書き出し（`whisper_lora/`）と学習に使えること
