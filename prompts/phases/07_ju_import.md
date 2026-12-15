# Phase 7: ju で集めた発話の取り込み（`features/ju_import`）

## 1. 参照ドキュメント
実装前に以下を読み込むこと:
* `CORE.md`
* `docs/design/02_data_modeling.md`（Utterance と `project.json`）
* `docs/design/03_architecture.md`（機能縦割りの一覧・Core の禁止 import）
* `docs/design/04_architecture_rules.md`
* `docs/specs/002_ju_import.md`

## 2. 前フェーズからの引き継ぎ
* Phase 1〜6 で台本管理・録音・書き出し・GUI・ローカル学習・評価ができている。

## 3. 今回の実装タスク

1. **Utterance の拡張（`features/script/`）**: `Utterance.source_id: str | None = None` を足し、`project_to_dict`（値があるときだけ書く）と `project_from_dict`（spec §3.1 の検証）を直す。
2. **Core（`features/ju_import/model.py`, `service.py`）**: `JuUtterance`（`ju_id`, `transcription`, `recorded_at`, `audio_relpath`）、`ImportPlan`（`add` / `update` / `skip` / `reject`）。`parse_manifest_lines(text) -> tuple[list[JuUtterance], list[tuple[int, str]]]`（行ごとの検証。ファイル I/O なし）、`plan_import(project, utterances) -> ImportPlan`、`next_utterance_ids(project, count) -> list[str]`、`apply_plan(project, plan, durations, now_iso) -> Project`（新しい `Project` を返す純粋関数）。Core の禁止 import を守る。
3. **Infra（`features/ju_import/repository.py`）**: manifest の読み込み（50 MB の上限、`resolve_guarded_child`）、各 WAV の検証（`WavRepository.read_wav_metadata`）、反映（spec §3.4。`updated_at` の確認、音声の書き込みと失敗時の後片付け、`write_json_atomic` 1 回）、新規作成（空のフォルダの確認）。
4. **Presentation**: CLI に `import-ju` サブコマンド（`--apply`・`--new`・`--name`・`--language`。既定は計画の表示だけ。終了コードは既存の対応表に従う）。GUI に「ju から取り込む」「ju データから新規作成」と確認のダイアログ、一覧の「ju」の印。
5. **設計書**: `docs/design/02_data_modeling.md` の Utterance・`project.json` と、`docs/design/03_architecture.md` の機能一覧を今の実装に合わせる（spec 作成時に更新済みの内容と食い違えば直す）。

## 4. テスト要件（実時間を待たないこと）
* Core: `tests/` に `source_id` の往復と拒否、manifest の行ごとの検証、計画、`id` の振り方（`999` → `1000` を含む）の単体テスト。
* 結合: 一時ディレクトリに 16kHz・モノラル・16bit の短い WAV（標準ライブラリの `wave` で作る）と manifest を作り、取り込み・2 回目・文言の更新・不正な WAV・フォルダの外を指す `file_name`・`updated_at` の食い違い・途中の失敗・`--new`・`--apply` なしを確かめる。GUI の動きは自動テストにしない。
* 実装中は変更したテストファイルだけを `-q` で回す。

## 5. 完了条件
* 仕上げに **`reifu hook verify`** を **1 回だけ** 実行して全パスさせること。
* Core の依存ルールの検査を緩めないこと。既存のテストを壊さないこと。
* テストがすべて通ったら、`docs/specs/002_ju_import.md` の自動で確かめられる受け入れ基準のチェックを更新する（手動確認は未チェックのまま）。
* `BLOCKED_REPORT.md` が生成されていないこと。修復時は 3 段階エスカレーションを守り、テスト改ざんを禁止する。
* UTF-8（BOM なし）・LF で保存し、一時ファイルを残さないこと。

## 6. 完了時の出力
1. 変更ファイル一覧と責務の要約
2. 実行したテストと `reifu hook verify` の結果（事実のみ）
3. 手動確認の手順: ju で書き出したフォルダを GUI の「ju から取り込む」で取り込み → 一覧に「ju」の印が出る → `whisper_lora/` エクスポートかローカル学習に進めることを確かめる
