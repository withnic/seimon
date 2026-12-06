# 仕様・設計レビュー知見（spec_review）

## 互換性・出力契約

* `datasets.load_dataset("audiofolder", data_dir="dataset")` 読み込み時 → `metadata.csv` の `split` 列は自動分割されず全件が `"train"` split に入るため、学習・評価コード側で `split` 列（`train` / `validation`）によるフィルタを必ず行う。
* ローカル学習（`train`）・評価（`eval`）の既定データセット参照時 → `--dataset-dir` 省略時の参照先を `<project_dir>/outputs/dataset/` に統一し、`whisper_lora/dataset/` と同一の `metadata.csv` + `audio/` 契約で連携する。
* `whisper_lora/` への再エクスポート時 → `path_guard` 境界内でマニフェストを更新するとともに、今回の対象外となった古い `.wav` を `dataset/audio/` から除去する（削除された発話が次回学習に混入するのを防ぐため）。

## セキュリティ境界

* `train_colab.ipynb` への `drive_root` 等の設定埋め込み時 → `/` 始まりの非空 POSIX パス（制御文字・NUL・`..` 禁止）として検証したうえで `json.dumps()` 経由でコードセルへ埋め込む（生文字列補間によるコードインジェクションを防ぐため）。
* 既存 `project.json` があるディレクトリへの `init` 実行時 → 既存プロジェクトの上書きを `ValidationError`（終了コード `1`）で拒否し、読み込み時も `version`・ID 重複・`audio_relpath` の `path_guard` 境界を検証する。

## OS・環境差異・アーキテクチャ規約

* `features/recording/repository.py` での `sounddevice` 使用時 → PortAudio 未導入環境（CI / ヘッドレス）での import 時クラッシュを防ぐためメソッド内で遅延 import し、`OSError` / `ImportError` を `AudioDeviceError`（終了コード `4`）へ変換する。
* `shared/path_guard.py` および `shared/manifest_io.py` の利用境界 → ファイルシステム操作を含むため Infra 層専用とし、Core 層（`features/*/service.py`, `features/*/model.py`）からの import を `test_architecture.py` で禁止する。
