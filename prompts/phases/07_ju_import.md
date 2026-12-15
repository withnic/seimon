# Phase 7: ju で集めた発話の取り込み — データ・Core・Infra・CLI（`features/ju_import`）

## 1. 参照ドキュメント
実装前に以下を読み込むこと:
* `CORE.md`
* `docs/design/02_data_modeling.md`（Utterance と `project.json`、§3 の ju の取り込みの検証、終了コード）
* `docs/design/03_architecture.md`（機能縦割りの一覧・Core の禁止 import）
* `docs/design/04_architecture_rules.md`
* `docs/specs/002_ju_import.md`

## 2. 前フェーズからの引き継ぎ
* Phase 1〜6 で台本管理・録音・書き出し・GUI・ローカル学習・評価ができている。
* GUI（ボタン・ダイアログ・一覧の印・コントローラ）は Phase 8 で行う。このフェーズでは `gui/` を変えない。

## 3. 今回の実装タスク

1. **Utterance の拡張（`features/script/`）**: `Utterance.source_id: str | None = None` を足し、`project_to_dict`（値があるときだけ書く）と `project_from_dict`（spec §3.1 の検証）を直す。録り直し・スキップ・破棄（`features/recording/service.py`）で `source_id` が保たれることをテストで確かめる。
2. **Core（`features/ju_import/model.py`, `service.py`）**: `JuUtterance`（`line_no`, `ju_id`, `transcription`, `recorded_at`, `audio_relpath`）、`ImportPlan`（`add` / `update` / `skip` / `reject`）。`parse_manifest_lines(text) -> tuple[list[JuUtterance], list[tuple[int, str]]]`（spec §3.2 の行ごとの検証。ファイル I/O なし。日時の解釈は標準の `datetime`）、`plan_import(project, utterances) -> ImportPlan`、`next_utterance_ids(project, count) -> list[str]`、`apply_plan(project, plan, durations, now_iso) -> Project`（新しい `Project` を返す純粋関数。入力の `Project` を変えない）。Core の禁止 import を守る。
3. **Infra（`features/ju_import/repository.py`）**: manifest の読み込み（`resolve_guarded_child`、読む前の 50 MB の上限、UTF-8）、各 WAV の検証（`WavRepository.read_wav` で入力フォルダの `audio/<id>.wav`。`SeimonError` はその発話の拒否にする）、反映（spec §3.4。読み直した `Project` との比較、書き先の存在確認、`write_wav_atomic`、失敗時の後片付け、`write_json_atomic` 1 回）、新規作成（空のフォルダの確認、`save_new_project`）。失敗の結合テストのため、WAV の書き込みと `project.json` の書き込みは差し替えられるようにする（コンストラクタで受け取る）。
4. **Presentation（CLI のみ）**: `cli/app.py` に `import-ju` サブコマンド（spec §3.5。`--apply`・`--new`・`--name`・`--language`、引数の組み合わせの検査、計画の表示、終了コード）。`--apply` が成功したら、GUI で開いていれば開き直すよう一言表示する。
5. **設計書**: `docs/design/` は spec 作成時に更新済み。実装で関数名・責務が食い違ったときだけ `02_data_modeling.md`・`03_architecture.md` を直す。

## 4. テスト要件（実時間を待たないこと）
* Core: `tests/test_ju_import_service.py` と `tests/test_script_service.py` に、`source_id` の往復と拒否、manifest の行ごとの検証、計画、`id` の振り方（`999` → `1000`、0 件から `001`、`Z` と `+09:00` が混ざった `recorded_at` の並び）の単体テスト。`tests/test_recording_service.py` に `source_id` が保たれるテスト。
* 結合: `tests/test_ju_import_repository.py`・`tests/test_cli_import_ju.py` で、`tmp_path` に 16kHz・モノラル・16bit の短い WAV（標準ライブラリの `wave` で 0.3 秒程度）と manifest を作り、spec §4「Infra / 結合」の各項目（取り込み・2 回目・文言の更新・不正な WAV・PCM の欠けた WAV・`file_name` の違反・シンボリックリンク（作れない環境では `pytest.skip`）・`project.json` の変更検出・書き先の既存ファイル・途中の失敗・`--new`・`--apply` なし・終了コード）を確かめる。50 MB の上限は上限値を引数で小さくして確かめ、大きなファイルを作らない。
* 実装中は変更・追加したテストファイルだけを `-q` で回す。全体のテストは完了条件の `reifu hook verify` に任せ、別に回さない。

## 5. 完了条件
* 仕上げに **`reifu hook verify`** を **1 回だけ** 実行して全パスさせること。
* Core の依存ルールの検査を緩めないこと。既存のテストを壊さないこと。
* テストがすべて通ったら、`docs/specs/002_ju_import.md` の受け入れ基準のうち「Core」「Infra / 結合」のチェックを更新する（「GUI」「手動確認」は Phase 8 で扱うので未チェックのまま）。
* `BLOCKED_REPORT.md` が生成されていないこと。修復時は 3 段階エスカレーションを守り、テスト改ざんを禁止する。
* UTF-8（BOM なし）・LF で保存し、一時ファイルを残さないこと。

## 6. 完了時の出力
1. 変更ファイル一覧と責務の要約
2. 実行したテストと `reifu hook verify` の結果（事実のみ）
3. 手動確認の手順: ju で書き出したフォルダに対して `seimon import-ju <project_dir> <ju_dataset_dir>` で計画を確かめ → `--apply` で取り込み → `seimon status` で件数が増え、2 回目の `--apply` で何も変わらないことを確かめる
