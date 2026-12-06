# CORE.md — seimon

## 1. プロジェクト概要と参照ドキュメント

このリポジトリは **seimon**（プリセット: `python-uv`）である。実装・変更前に必ず以下のドキュメントを読み込むこと。

* `docs/design/01_project_overview.md`: 目的・全体ワークフロー・MVPスコープ・非機能要件
* `docs/design/02_data_modeling.md`: ドメイン用語・データ構造（ファイル / DB）・バリデーション・状態遷移・終了コード
* `docs/design/03_architecture.md`: アーキテクチャ・ディレクトリ構成・セキュリティ境界・テスト戦略・設計判断メモ
* `docs/design/04_architecture_rules.md`: 共通アーキテクチャ規約（言語標準レイアウト × 3 層。全プロジェクト共通の決まりなので書き換えない）
* `docs/specs/`: 機能追加ごとの仕様書兼タスクチェックリスト（`001_xxx.md` 等）
* `docs/lessons/`: 過去のコードレビュー・仕様レビューから抽出した再現性のある学び（`code_review.md` / `spec_review.md`）
* `docs/prompts/`: 段階的エスカレーション修復用プロンプト（`stage1_local.md` / `stage2_expand.md` / `stage3_pivot.md`）
* `prompts/phase0.md` / `prompts/add_feature.md` / `prompts/spec_review.md` / `prompts/review.md`: 初回設計・機能追加・仕様/設計レビュー・コード実装レビュー用プロンプト

> **エージェント共通構成**: 本ファイル `CORE.md` に全エージェントが守る行動規範を書く。各エージェントの入口のファイル（Claude Code は `CLAUDE.md`、Codex CLI は `AGENTS.md`、Gemini CLI は `GEMINI.md`、Antigravity は `docs/agents/agy.md` から `reifu sync` で書き出す `.agents/rules/reifu-agent.md`）は、本ファイルを読ませたうえで、そのエージェントだけへの指示を足す。エージェントごとの違いは入口のファイルに書き、本ファイルには書かない。各エージェントの設定は `.reifu.jsonc` を編集して `reifu sync` で反映する。

## 2. プロジェクト完結・安全ルール

* **プロジェクト内完結**: ファイルの作成・編集・削除は必ず本リポジトリ配下に限定し、ホームディレクトリ設定（`~/.claude/` 等）や OS システム領域を書き換えないこと。
* **機密保護**: `.env` / `.env.*` や認証情報の読み書き・コミットを禁止する。コミットの前に `reifu hook verify` が秘密情報と個人情報（ホームのパス・メールアドレス・API キー）を探す。例には `C:\Users\me`・`you@example.com` のような例示用の値を使う。
* **破壊的操作の禁止**: `git push` / `git reset --hard` / `rm -rf` などの破壊的・外部影響コマンドを実行しないこと。
* **文字コード・改行**: 生成・編集するファイルは UTF-8（BOM なし）・LF（`\n`）に統一すること。

## 3. 自律実行における行動規範

- **仕様優先（YAGNI）**: `docs/design/` および `docs/specs/` に記載のない機能や過剰な抽象化を独断で追加しないこと。
- **知見の還元**: 実装・レビュー中に判明したドメイン仕様・設計判断・環境制約は、`docs/design/` へ簡潔に反映して正本を最新に保つこと。
- **3 層アーキテクチャ（厳守）**: 「言語標準のエントリーポイント」×「機能ごとの縦割り（`features/`）× 3 層」で作る。依存は Presentation → Core ← Infra（または Presentation → Core → Infra）の一方向。Core は UI・HTTP・CLI フレームワーク・標準出力・SQL・ファイルパス操作を直接書かず、import もしない。Presentation は入力を検証して Core を呼び、結果を整形するだけにする。Infra には業務判断を書かない。4 層以上に分けない。`shared/` には 2 つ以上の機能が使う基盤だけを置く。依存の向きは 04 §5 のテスト・リンターで検査し、落ちたら検査を緩めずにコードを直す。言語ごとの配置・迷ったときの基準・例外は `docs/design/04_architecture_rules.md` に従う。
- **起点探索（Start-From-Target）**: 全リポジトリの無差別な `grep` やディレクトリ走査を禁止する。Level 1 では指示された起点ファイルと対応テストのみを読み、呼び出し元・型定義・依存パッケージの調査は、コンパイルエラーやスタックトレースから辿る場合および Level 2 以降でのみ許可する。
- **段階的エスカレーション修復（各 Level 最大 3 回・計 3 段階）**:
  1. **Level 1（局所修正）**: 公開 I/F を変えず、該当関数・ロジック・型不整合の局所修正で完結させる。
  2. **Level 2（周辺・構造修正）**: 前回までの失敗履歴を踏まえ、呼び出し元・依存関係・OS 差異・環境依存を含めて構造修正する。
  3. **Level 3（代替設計ピボット）**: 設計書の受け入れ基準を満たすよりシンプルな代替設計へ切り替える。
  - **早期打ち切りと敗因出力**: 同一エラーで 3 回連続失敗（または前回と全く同じエラー出力）となった場合は即座にその Level の試行を終了し、最終行に `FAIL_REASON: <試した方針> | <失敗の直接原因>` を 1 行で出力すること。全 3 段階（計 9 回）で未解決の場合は `BLOCKED_REPORT.md` に試行結果と根本原因をまとめて終了する。
- **テスト改ざん禁止**: アサーションの緩和・削除・スキップによる見かけ上のグリーン化は厳禁とする。

## 4. テストの回し方（トークンと時間を節約する）

* **変更した範囲から**: まず変更したモジュール・パッケージの速いテストだけを回し、全体のテストは仕上げの確認で回す。
* **詳細出力を付けない**: `-v`・`--verbose`・`--nocapture` などの詳細出力は付けない（成功したテストの出力でトークンを大きく使う）。成功したときは何も出さず、失敗したときは失敗した行だけを抜き出して読む。
* **重い検査は必要なときだけ**: レース検出（Go の `-race`）やサニタイザーは遅く重いので毎回は使わず、並行処理を変えたときの仕上げの確認でだけ使う。
* **終わるまで待つ**: テストはフォアグラウンドで終わるまで待つ。バックグラウンドで動かしてログを何度も見に行かない。
* **実時間を待たない**: テストで実際の時間を待たない（数十秒〜数十分のタイマー・`sleep`・タイムアウトを、そのまま動かして確かめない）。時計・タイマー・待ち時間は外から差し替えられるように作り、テストでは偽の時計・モック・短い値で進める。1 つのテストは数秒で終わるようにする。実時間でしか確かめられないことは自動テストにせず、手動確認の手順に書く。
* **プロジェクトのコマンドを使う**: Development commands のコマンド（またはプロジェクトの組み込みの方法）で回し、`make`・`just` などがある前提にしない。


## Development commands

初回は `prompts/phase0.md` を使って設計書と前提ファイル（`pyproject.toml`）を整えた上で、以下の標準コマンドを使用する。

- Setup — `uv lock --project .`
- Run — `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify python -m <package>`
- Format — `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff format .`
- Lint — `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff check .`
- Test — `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow"`
- Slow test — `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify --extra slow pytest -m slow`

### Python（uv / ruff / pytest）の決まり

uv 0.8.0 以降を対象とする。セットアップは `uv --version` で確認してから始める。

* **uv に統一する**: 依存の追加・削除は `uv add --project . --no-sync` / `uv remove --project . --no-sync`、実行は `uv run` を使う。`pip install`・`python -m pip`・`venv` の手作り・`requirements.txt` の手書きをしない。`.venv/` はコミットせず、`uv.lock` と使用する `.python-version` はコミットする。
* **Phase 1 の初期セットアップ**: 以下を同じ作業単位で行う。`pyproject.toml` ができた時点で `workflow.require_files` によるスキップが解除される（`reifu preset apply` で切り替えたプロジェクトでは、この手順を Phase 1 のタスクに追記してから実行する）。
  1. この手順の対象は独立した uv プロジェクト。`pyproject.toml` の有無にかかわらず、初期化、`preset apply`、依存追加、ロック更新、最初のフック起動の前に、対象と祖先の `[tool.uv.workspace]`、`members`、`exclude` を確認する。対象が共有ワークスペースのルートまたはメンバーならそこで止め、独立した配置になるまで手順を実行しない。独立していて `pyproject.toml` がなければ `uv init --package --no-workspace --author-from none .`。既存ファイルがあれば再初期化せず、不足分だけを追記する。
  2. `uv add --project . --no-sync --group reifu-verify ruff pytest` で軽量用のツールを登録する。既にグループにあるものは再追加しない。他のグループで管理しているツールは既存のバージョン条件・ソース指定を引き継いで参照または登録し、`[tool.uv].default-groups` と既存グループの用途を維持する。`dev` が既定から外れていてもフックは `reifu-verify` を明示して使う。軽いテスト固有の依存もこのグループに入れる。通常依存と軽量用グループの推移依存に、手動テスト専用の依存を入れない。切り替え元の通常依存に重いパッケージがあれば用途を確認し、手動テスト専用のものを `slow` extra（`[project.optional-dependencies].slow`）に移す。通常の起動にも必要な重い依存が残る構成では、利用者が検証対象の分離や `workflow.verify_steps` の調整を行ってから軽量フックを使う。
  3. `uv init --package` が生成したパッケージには `src/<package>/__main__.py` を追加し、既存の `main` を呼ぶ薄い入口にする。既存プロジェクトではパッケージ化の有無と起動入口を維持する。ルートの `main.py` で起動する構成は、既存の起動入口をそのまま使う。pytest に `"slow: 実モデル・GPU・ネットワーク・長時間のテスト"` を登録し、`tests/test_architecture.py` を作る。
  4. Setup の `uv lock --project .` でロックを作る。隔離実行は毎回 uv のキャッシュに環境を作る。既定設定でキャッシュに書けないセッションでは、利用者が事前準備前に `UV_CACHE_DIR` をそのセッションで書き込めるパス（例 `プロジェクトルート/.reifu/uv-cache` の絶対パス）に設定し、事前準備と実行に同じ値を引き継ぐ。既存設定や利用者の変更で Codex のネットワークを無効にしている場合は、ネットワークを使える実行環境で同じ隔離コマンドを一度動かしてキャッシュを準備するか、`reifu sandbox network on` で取得を許可する。ロックや依存定義を変更したら、フックの前にロックを更新する。新規パッケージは Run の `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify python -m <package>`、既存プロジェクトは既存の起動コマンドで正常終了を確認し、検証フックを通す。非パッケージ型なら同じ uv 引数に続けて `python main.py` を実行できる。
* **依存方向テストの参照先**: `docs/design/04_architecture_rules.md` §5「D. Python」を使う。D 節がない場合は、ルートを基準に同節の Core・CLI を探索し、標準ライブラリの `ast` で禁止 import と呼び出しを検査する。探索結果 0 件で失敗させ、`slow` を付けない。配置、別名と相対 import の扱い、禁止対象の詳細は reifu の [仕様 034](https://github.com/withnic/reifu/blob/main/docs/specs/034_python_uv_preset.md) §3.4 を参照する。
* **ruff で整える**: Format / Lint のコマンドを通す。Ruff の修正可能な指摘には `--fix` を使う。設定は `pyproject.toml` の `[tool.ruff]` に置き、検査を緩めて通さない。
* **重いテストは `slow` に分ける**: 実モデルのダウンロード・GPU・外部ネットワーク・数秒を超える処理を使うテストには `@pytest.mark.slow` を付ける。検証フックは `.reifu.jsonc` の `hooks.verify_command`（内蔵プリセットでは `reifu hook verify`）で、`workflow.verify_steps` の uv 引数で同期を限定し、pytest の `-m "not slow"` で実行対象を絞る（内蔵プリセットの例は上の Test のコマンド）。依存を使う `slow` テストは、利用者が Slow test のコマンドで回す。`slow` extra を持たない場合は `--extra slow` を省く。単体テストではモデル・GPU・ネットワークを小さな偽物やモックに差し替える。
* **収集を軽く保つ**: pytest はテストモジュールや `conftest.py` を読み込んでから `-m` で項目を選別する。重い import・モデル読み込み・GPU 初期化・通信や待機は、`slow` のテスト本体か、そのテストだけが明示的に使う fixture の本体まで遅らせる。モジュール直下、`conftest.py` のトップレベル、収集フック、共通の `autouse` fixture には置かない。
* **詳細出力を付けない**: `pytest` に `-v` を付けない。まず変更したモジュールの軽いテスト（例 `uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow" tests/test_x.py`）を回す。

