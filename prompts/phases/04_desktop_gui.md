# Phase 4: `tkinter` デスクトップ GUI（`src/seimon/gui/`, `python -m seimon`）

## 1. 参照ドキュメント
実装前に必ず以下を読み込むこと:
* `CORE.md`
* `docs/design/01_project_overview.md`
* `docs/design/02_data_modeling.md`
* `docs/design/03_architecture.md`
* `docs/design/04_architecture_rules.md`
* `docs/specs/001_initial_mvp.md`

## 2. 前フェーズからの引き継ぎ
* Phase 1〜3 で `script`, `recording`, `export` の Core/Infra と CLI が整備済み。
* 本フェーズでは Python 標準 `tkinter`（WebView 不使用）のデスクトップ GUI を実装し、台本ファイル選択〜録音・再生・個別録り直し〜`whisper_lora/` エクスポートまでを GUI から完結できるようにする。

## 3. 今回の実装タスク

### 3.1 GUI コントローラ（`src/seimon/gui/controller.py`）
* `tkinter` ウィジェットへ直接依存せず、GUI の状態管理・イベント処理・Core/Infra 呼び出しの調停を担う（ヘッドレス環境でのテスト容易性のため）。
* 主な操作メソッド:
  * `create_project_from_script(project_dir, script_path, project_name=None)`
  * `open_project(project_dir)`
  * `select_utterance(utterance_id)` / `select_next_pending()`
  * `start_recording()` / `stop_recording()`（録音中状態の二重実行ガード含む）
  * `play_selected()`（選択発話の再生確認）
  * `skip_selected()`
  * `export_bundle(out_dir, eval_ratio=0.1, seed=42, base_model=...)`
  * （Phase 5/6 の拡張フックとして `run_training(...)`, `run_evaluation(...)` 用の進捗コールバック受け口を用意）

### 3.2 `tkinter` メインウィンドウ（`src/seimon/gui/app.py`）
* Presentation 層として業務ロジックやファイル直接操作・`sounddevice` 直接 import を一切書かないこと（`tests/test_architecture.py` 厳守）。
* 画面構成:
  * **上部ツールバー**: 「台本から新規作成」（`filedialog.askopenfilename` で `.txt`/`.csv`/`.jsonl` 選択 + `askdirectory` で保存先指定）、「既存プロジェクトを開く」、「`whisper_lora/` エクスポート」
  * **左ペイン**: 発話一覧（`ttk.Treeview`: ID / 状態 / 秒数 / リテイク回数 / セリフ抜粋）＋進捗サマリラベル＆プログレスバー
  * **右ペイン**:
    * 選択中発話の ID・状態・リテイク回数・**拡大表示セリフテキスト**
    * 操作ボタン: 「録音開始 / 停止」（新規録音・選択中が `recorded` なら個別録り直し）、「再生」、「スキップ」、「前のセリフ」、「次の未録音」
    * 下部タブまたはパネル: 実行ログ表示領域（Phase 5 のローカル学習・Phase 6 の CER 評価ボタンを配置する受け口、未実装時は無効化または案内メッセージ表示）
* **スレッド安全・応答性**:
  * 録音・再生・エクスポートなどの I/O は `threading.Thread(..., daemon=True)` でバックグラウンド実行し、UI 更新・エラーダイアログ表示（`messagebox`）は必ず `root.after(0, ...)` でメインスレッドへ戻すこと。
  * 処理中は関連ボタンの状態を適切に制御し、二重録音・競合を防ぐ。

### 3.3 エントリーポイント統合（`src/seimon/__main__.py`, `src/seimon/cli/`）
* `python -m seimon`（引数なし）および `seimon gui [project_dir]` で `tkinter` GUI を起動する。
* `--help` や `init` / `status` / `record` / `export` 等のサブコマンド指定時は従来どおり CLI として動作する。

## 4. テスト要件（単体・結合・セキュリティ）
ヘッドレス環境でも落ちず、実時間を待たないテストを作成する:
* `tests/test_gui_controller.py`:
  * `FakeAudioDevice` + `FakeClock` + `tmp_path` を注入し、`GuiController` 経由で「台本から新規作成 → 録音開始/停止 → 再生 → 選択発話の個別録り直し（`retake_count == 1`） → スキップ → エクスポート（`whisper_lora/` 生成）」の一連フローを検証する。
  * 録音中の二重録音開始拒否、未録音発話の再生拒否、存在しないプロジェクト読み込みエラー等を検証する。
* `tests/test_cli_dispatch.py`: 引数あり CLI ディスパッチと `gui` コマンドの引数解析・DI 起動（モックランチャー差し替えで実ウィンドウを開かずに検証）をテストする。
* `tests/test_architecture.py` が `src/seimon/gui/*.py` の禁止 import（`sqlite3`, `subprocess`, `sounddevice`, `torch` 等）違反がないことを確認する。

## 5. 完了条件
1. 以下のコマンドがすべてエラー 0 で通過すること:
   * `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff format --check .`
   * `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff check .`
   * `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow"`
   * `reifu hook verify`
2. 3 段階エスカレーション修復ループ（各 Level 最大 3 回・計 9 回上限）。同一エラー 3 回連続または同一出力で打ち切り、最終行に `FAIL_REASON: <試した方針> | <失敗の直接原因>` を出力する。全 3 段階で未解決の場合は `BLOCKED_REPORT.md` を作成して終了する。
3. テスト改ざん禁止（アサーション緩和・削除・スキップ禁止、`test_architecture.py` の検査緩和禁止）。
4. 不要な一時ファイルや検証用ゴミを残さず、**`git commit` は実行しない**こと。

## 6. 完了時の出力
完了後、以下を簡潔に報告すること:
* 変更・新規作成したファイル一覧
* 実行したコマンドとテスト結果
* 次フェーズ（`05_local_lora_training.md`）への引き継ぎ事項
