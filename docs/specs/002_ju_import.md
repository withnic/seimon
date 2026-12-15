# 002_ju_import — ju で集めた発話の取り込み仕様書

参照正本:
* `docs/design/01_project_overview.md`
* `docs/design/02_data_modeling.md`（Project・Utterance・AudioSpec、`project.json` のスキーマ、終了コード）
* `docs/design/03_architecture.md`
* `docs/design/04_architecture_rules.md`
* ju 側の書き出し: ju リポジトリの `docs/specs/004_training_data_stock.md` §3.5

実装フェーズ: `prompts/phases/07_ju_import.md`（データ・Core・Infra・CLI）→ `prompts/phases/08_ju_import_gui.md`（GUI）。

## 1. 背景・目的

音声入力アプリ ju は、日常の発話から選んだものを学習データとして書き出す（`ju-dataset-<YYYYMMDD>-<HHMMSS>Z/` に `metadata.csv`・`audio/<id>.wav`・`ju_manifest.jsonl`）。台本を読み上げた録音より、普段の話し方・よく使う語がそのまま入るので、本人向けの学習に効く。

本機能では、そのフォルダを seimon のプロジェクトに **取り込み**、台本で録音した発話と同じように書き出し・学習・評価に使えるようにする。ju では書き出しを何度も行い、直した文言を書き出し直すことがあるので、ju の発話 ID で重複を見分けて **マージ** する。

## 2. スコープ

### In-Scope

1. **既存のプロジェクトへの取り込み**: GUI の「ju から取り込む」と CLI の `seimon import-ju <project_dir> <ju_dataset_dir> [--apply]` で、ju の書き出しフォルダを開いているプロジェクトに取り込む。
2. **新しいプロジェクトの作成**: GUI の「ju データから新規作成」と `seimon import-ju <project_dir> <ju_dataset_dir> --new --name <name> [--language ja] [--apply]` で、空のフォルダに、取り込んだ発話だけのプロジェクトを作る。
3. **マージ**: 同じ ju の ID の発話がすでにあれば、文言が変わっていれば文言を更新し、同じなら飛ばす。新しい ID は末尾に足す。
4. **確認してから反映**: 取り込む前に、追加・更新・飛ばす・拒否の件数と拒否の理由を表示する。CLI は `--apply` を付けたときだけ書く（既定は表示だけ）。GUI は確認のダイアログで「取り込む」を押したときだけ書く。

### Out-of-Scope

* ju の `split` 列・`duration_ms`・`raw_text` の採用（split は seimon の `eval_ratio` と乱数シードで分ける今の決め方をそのまま使い、長さは WAV から求める）。
* 取り込んだ発話の音声の差し替え（同じ ju の ID の 2 回目以降は文言だけを更新する。録音を破棄して `pending` に戻した発話も、取り込み直しで音声は戻さない）。
* ju 以外のデータセット（Hugging Face の audiofolder 一般）の取り込み。
* ju 側の変更。
* GUI でプロジェクトを開いたまま CLI の `import-ju` を実行した場合の保護（GUI はメモリ上の Project を保存するため、取り込んだ発話を上書きしうる。CLI で取り込むときは GUI を閉じるか、取り込み後にプロジェクトを開き直す。この注意を CLI の `--apply` 成功時の表示と README に書く）。

## 3. 詳細仕様

### 3.1 データの変更

* `Utterance` に `source_id: str | None = None` を足す。ju から取り込んだ発話は `"ju:<ju の id>"`、台本の発話は `None`。
* `project.json` の `version` は `1` のまま。`source_id` は値があるときだけ書き、ないときは書かない（既存のプロジェクトの `project.json` は取り込むまで内容が変わらない）。項目のない既存の `project.json` は `None` として読める。読み込みでは、`source_id` が `null` を含む文字列以外・`ju:` で始まらない・`ju:` の後ろが §3.2 の ju の ID の形式に合わない・プロジェクトの中で重複するときに `ValidationError`（終了コード `1`）にする。
* 録り直し・スキップ・録音の破棄（`pending` へ戻す）では `source_id` を変えない（取り込み直しで別の発話として二重に足されないため）。
* 取り込んだ発話は `status: "recorded"`、`audio_relpath: "audio/<新しい id>.wav"`、`duration_sec` は WAV から求めた値（`WavMetadata.duration_sec`）、`recorded_at` は manifest の `recorded_at` の文字列をそのまま、`retake_count: 0`。
* 新しい発話の `id` は、今の最大の番号 + 1 から順に振り、桁数は `max(3, 既存の id の最大の桁数)` でゼロ埋めする（番号が桁を超えたらそのまま長くなる。例: `999` の次は `1000`。`validate_utterance_id` の「3 桁以上の数字」に合う）。発話が 0 件のプロジェクト（`--new`）では `001` から振る。

### 3.2 入力の読み込みと検証（Core の純粋関数 + Infra）

* 入力フォルダの中の `ju_manifest.jsonl` を正とする（`metadata.csv` は使わない）。
* Infra は manifest を入力フォルダを根にした `resolve_guarded_child` で解決し（シンボリックリンク・ジャンクションは `SecurityBoundaryError`、終了コード `3`）、ファイルでなければ「ju の書き出しフォルダではありません」で止める（終了コード `1`）。大きさは読む前に確かめ、50 MB を超えたら止める（終了コード `1`）。UTF-8 で読み（先頭の BOM は剥がす）、UTF-8 として読めなければ止める（終了コード `1`）。
* Core の `parse_manifest_lines` は行を LF / CRLF / CR で分け（既存の `_split_lines` と同じ。U+2028 では分けない）、空白だけの行は飛ばす。各行は JSON オブジェクトで（`NaN` 等の非標準の定数は拒否）、次をすべて満たすこと。合わない行は **その行だけ拒否** し、理由（1 始まりの行番号つき）を返す。JSON として読めない行も同じ。
  * `source == "ju"`
  * `id` は `^[A-Za-z0-9_-]{1,64}$`（ASCII のみ）で、Windows の予約名（`CON`・`PRN`・`AUX`・`NUL`・`COM1`〜`COM9`・`LPT1`〜`LPT9`。大文字小文字を区別しない）でない
  * `file_name == "audio/<id>.wav"`（完全一致。これ以外のパスは読まない）
  * `transcription` は文字列で、既存の `normalize_utterance_text` を通り 1〜500 文字（以後は正規化後の文言を使う）
  * `recorded_at` はタイムゾーンつきの ISO 8601 / RFC 3339 の日時（`datetime.fromisoformat` で読め、`tzinfo` がある。末尾の `Z` を含む）
* manifest の中で同じ `id` が重なるときは、後の行を拒否する（重複の判定は大文字小文字を区別する。ju の ID は区別して振られる）。
* 音声は既存の `WavRepository.read_wav(<入力フォルダ>, "audio/<id>.wav", AudioSpec())` で読む。これは入力フォルダの `audio/` の下にあること・途中のシンボリックリンク／ジャンクションがないことを確かめ、ヘッダー（16kHz・モノラル・16bit・非圧縮）と PCM の実際の長さ（0.2〜30.0 秒）を検証する。失敗した発話（`SeimonError` 全般。境界違反も含む）は理由つきで拒否し、取り込み全体は止めない。計画の段階で PCM まで読むので、ヘッダーだけ正しく中身が欠けた WAV も反映の前に拒否される。

### 3.3 マージの計画（Core の純粋関数）

* 入力: 今の `Project` と、検証を通った ju の発話の一覧。出力: `ImportPlan { add: [...], update: [(既存の id, 新しい文言)], skip: [...], reject: [(行番号, 理由)] }`。
* 同じ `source_id` の発話があれば、正規化後の文言が違えば `update`（`status`・音声・`duration_sec`・`recorded_at`・`retake_count` は変えない）、同じなら `skip`。なければ `add`（`recorded_at` を日時として比べた古い順、同じなら ju の ID の文字列順に新しい `id` を振る。文字列のまま比べない）。
* `add`・`update` がどちらも 0 件なら、反映しても何も書かない（終了コード `0`。`project.json` の `updated_at` も変えない）。

### 3.4 反映（Infra）

1. 書き込みの前に `project.json` を読み直し、計画を作ったときの `Project` と内容が違えば（dataclass として等しくなければ）「プロジェクトが変更されました。もう一度取り込んでください」で中止する（終了コード `1`）。`updated_at` は秒単位なので、`updated_at` だけでは比べない。
2. `add` の音声を `WavRepository.read_wav` で入力フォルダから読み直し、`WavRepository.write_wav_atomic` でプロジェクトの `audio/<新しい id>.wav` に書く。`write_wav_atomic` は既存のファイルを置き換えるので、書く前にすべての書き先が存在しないことを確かめ、1 つでもあればファイル名を示して何も書かずに中止する（終了コード `1`。前回の失敗の残りなど。利用者が消してからやり直す）。
3. すべての音声を書いたあとで、`project.json` を `write_json_atomic` で 1 回だけ書く（`updated_at` を今の時刻に）。音声の途中または `project.json` の書き込みで失敗したら、その回に書いた音声を消してから止め、`project.json` は変えない（消せなかったファイルはパスを表示する）。
4. 新規作成（`--new`）は、`project_dir` が存在しないか、空のディレクトリ（シンボリックリンク／ジャンクションでない）のときだけ作る。親ディレクトリは存在していること（`mkdir` は 1 階層だけ）。それ以外は何も書かずに止める（終了コード `1`）。プロジェクトは `--name`（`validate_project_name`）・`--language`（既定 `ja`、`validate_language`）で作り、`project.json` は上書きしない書き方（`save_new_project`）で書く。追加する発話が 1 件もないときは作らない（終了コード `1`）。途中で失敗したら、その回に書いた音声と、この回に作ったディレクトリ（空になった場合）を消す。

### 3.5 CLI

* `seimon import-ju <project_dir> <ju_dataset_dir> [--apply] [--new --name <name> [--language <lang>]]`。
* `--name`・`--language` は `--new` のときだけ使え、`--new` には `--name` が要る。違反は終了コード `2`。
* 計画（追加・更新・飛ばす・拒否の件数、拒否の理由は最大 20 件と残りの件数）を表示する。`--apply` なしでは何も書かない（`--new` でもディレクトリを作らない）。
* 終了コードは既存の対応表に従う: 計画の表示・反映の成功（拒否があっても）は `0`、manifest がない・大きすぎる・UTF-8 でない・変更の検出・書き先の既存ファイル・`--new` の条件違反・追加 0 件での `--new` は `1`、引数の誤りは `2`、manifest やプロジェクトの `audio/` のパス境界違反は `3`。

### 3.6 GUI

* 画面上部に「ju から取り込む」「ju データから新規作成」を足す。フォルダを選ぶと計画を作り、件数と拒否の理由（最大 20 件、それ以上は件数）を確認のダイアログに出す。「ju データから新規作成」はプロジェクトのフォルダ・名前・言語も聞く。
* 取り込みはコントローラが idle のとき（録音中・処理中でない）だけ受け付ける（既存の `_guard_idle` と同じ扱い）。計画は、コントローラが持つ Project ではなくディスクから読み直した `project.json` に対して作り、§3.4 の 1 の比較もその内容で行う。
* 取り込み後はコントローラが持つ Project を反映後の内容に置き換え、発話の一覧と進捗を読み直す（古い Project を保存して取り込みを消さないため）。取り込んだ発話（`source_id` がある）は一覧で「ju」の印を出す。
* 処理は既存の GUI と同じく、重い I/O を UI のスレッドで長く止めない形で行う（既存の録音・学習の呼び出し方に合わせる）。

### 3.7 セキュリティ

* 入力フォルダの外のファイルを読まない（manifest は `resolve_guarded_child`、音声は `file_name == "audio/<id>.wav"` の完全一致と `WavRepository` の境界検査）。プロジェクトの外に書かない。既存の音声・`project.json` を上書きしない（`project.json` は今の内容に足した結果で置き換える）。
* ju の文言は既存の正規化を通し、制御文字を含めない。拒否の理由に入力の値を出すときは `repr` などで制御文字を見える形にする。

## 4. 受け入れ基準

### Core

- [x] `source_id` を足しても既存の `project.json` を読み書きでき、値がないときは書かれないこと（既存の `project.json` を読んで書き直しても内容が変わらないこと）。不正な（文字列でない・`ju:` で始まらない・ID の形式に合わない）・重複した `source_id` が拒否されること
- [x] 録り直し・スキップ・録音の破棄で `source_id` が保たれること
- [x] manifest の各行の検証（`source`・`id`（形式・予約名）・`file_name`・文言・`recorded_at`（タイムゾーンなし・日時でない）・重複・壊れた JSON・空行）で、その行だけが行番号と理由つきで拒否されること
- [x] マージの計画（追加・文言の更新・飛ばす）と新しい `id` の振り方（桁数・`999` → `1000`・0 件からの `001`・`recorded_at` の日時順で、表記の違う日時（`Z` と `+09:00`）でも正しく並ぶこと）が正しいこと

### Infra / 結合

- [x] 一時ディレクトリに作った ju の書き出しフォルダを取り込むと、`audio/` に WAV ができ、`project.json` に発話が足されること
- [x] 同じフォルダを 2 回取り込むと何も変わらず（`updated_at` も変わらない）、文言を直した書き出しを取り込むと文言だけが更新されること
- [x] 形式の違う WAV・長さが範囲外の WAV・PCM が欠けた WAV・`audio/<id>.wav` 以外の `file_name`・シンボリックリンクの WAV が、その発話だけ拒否されること。manifest がない・50 MB を超える・UTF-8 でないときは止まること
- [x] 計画を作ったあとに `project.json` が変わったら（`updated_at` が同じでも）反映を中止すること。書き先の WAV がすでにあれば何も書かずに中止すること。音声の途中または `project.json` の書き込みで失敗したら、その回の音声が消え `project.json` が変わらないこと（失敗は差し替えた書き込みで起こし、実時間を待たない）
- [x] `--new` で空のフォルダにプロジェクトができ、空でないフォルダ・追加 0 件では止まり何も残らないこと。`--apply` なしでは何も書かれないこと
- [x] CLI の終了コード（成功 `0`、§3.5 の各失敗 `1`、引数の誤り `2`、境界違反 `3`）

### GUI（コントローラ、ヘッドレス）

- [ ] 録音中は取り込みを受け付けず、取り込み後はコントローラの Project が反映後の内容に置き換わること

### 手動確認

- [ ] ju で書き出したフォルダを GUI から取り込み、一覧に「ju」の印が出て、書き出し（`whisper_lora/`）と学習に使えること
