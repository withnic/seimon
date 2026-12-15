# Phase 8: ju で集めた発話の取り込み — GUI

## 1. 参照ドキュメント
実装前に以下を読み込むこと:
* `CORE.md`
* `docs/design/03_architecture.md`（Presentation 層の責務・GUI のテスト方針）
* `docs/design/04_architecture_rules.md`
* `docs/specs/002_ju_import.md`（§3.6 GUI）

## 2. 前フェーズからの引き継ぎ
* Phase 7 で `Utterance.source_id`、`features/ju_import`（Core・Infra）、CLI の `import-ju` ができている。計画の作成と反映は Phase 7 の Infra を呼ぶだけにし、GUI に取り込みの判断を書かない。

## 3. 今回の実装タスク

1. **コントローラ（`gui/controller.py`）**: `plan_ju_import(ju_dir)`（ディスクから読み直した `project.json` に対して計画を作る）・`apply_ju_import(plan)`・`create_project_from_ju(project_dir, ju_dir, name, language)` を足す。どれも idle のときだけ受け付け（`_guard_idle`）、処理中は busy にする。反映後はコントローラの Project を反映後の内容に置き換え、選択中の発話を保てなければ既存の `_pick_initial_utterance_id` で選び直す。
2. **画面（`gui/app.py`）**: 画面上部に「ju から取り込む」「ju データから新規作成」。フォルダ選択 → 計画をバックグラウンドで作る → 件数と拒否の理由（最大 20 件、それ以上は件数）の確認のダイアログ → 「取り込む」で反映（バックグラウンド、完了は `root.after` で UI スレッドへ）。「ju データから新規作成」はプロジェクトのフォルダ・名前・言語を聞く。一覧で `source_id` がある発話に「ju」の印を出す。録音中・処理中はボタンを無効にする。
3. **README**: GUI と CLI の取り込みの使い方と、CLI で取り込むときは GUI を閉じるか開き直す注意を書く。

## 4. テスト要件（実時間を待たないこと）
* `tests/test_gui_controller.py` に、フェイクの音声デバイス・`tmp_path` の ju フォルダで、録音中は取り込みを拒否すること・反映後にコントローラの Project が置き換わること・新規作成でプロジェクトが開かれることを確かめるテストを足す（tkinter のウィンドウは作らない）。
* 実装中は変更したテストファイルだけを `-q` で回す。全体のテストは完了条件の `reifu hook verify` に任せ、別に回さない。

## 5. 完了条件
* 仕上げに **`reifu hook verify`** を **1 回だけ** 実行して全パスさせること。
* Presentation の依存ルールの検査を緩めないこと。既存のテストを壊さないこと。
* テストが通ったら `docs/specs/002_ju_import.md` の「GUI（コントローラ、ヘッドレス）」のチェックを更新する（手動確認は未チェックのまま）。
* `BLOCKED_REPORT.md` が生成されていないこと。修復時は 3 段階エスカレーションを守り、テスト改ざんを禁止する。
* UTF-8（BOM なし）・LF で保存し、一時ファイルを残さないこと。

## 6. 完了時の出力
1. 変更ファイル一覧と責務の要約
2. 実行したテストと `reifu hook verify` の結果（事実のみ）
3. 手動確認の手順: ju で書き出したフォルダを GUI の「ju から取り込む」で取り込み → 確認のダイアログの件数が正しい → 一覧に「ju」の印が出る → もう一度取り込むと追加 0 件になる → `whisper_lora/` エクスポートかローカル学習に進めることを確かめる
