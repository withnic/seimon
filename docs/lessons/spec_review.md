# 仕様・設計レビュー知見（spec_review）

## 互換性・出力契約

* `datasets.load_dataset("audiofolder", data_dir="dataset")` 読み込み時 → `metadata.csv` の `split` 列は自動分割されず全件が `"train"` split に入るため、学習・評価コード側で `split` 列（`train` / `validation`）によるフィルタを必ず行う。
* ローカル学習（`train`）・評価（`eval`）の既定データセット参照時 → `--dataset-dir` 省略時の参照先を `<project_dir>/outputs/dataset/` に統一し、`whisper_lora/dataset/` と同一の `metadata.csv` + `audio/` 契約で連携する。
* `project.json` の並行変更の検出 → `updated_at` は秒単位（`Clock.now_iso`）で同じ秒の書き込みを見逃すため、読み直した `Project` の内容で比べる。
* GUI コントローラは保持中の `Project` をそのまま保存する → `project.json` を変える新機能は、GUI ではディスクから読み直した内容に対して行い、反映後にコントローラの `Project` を置き換える（古い内容での上書きを防ぐため）。
* `Utterance` へ項目を足すとき → 値があるときだけ書いて `version: 1` の既存ファイルを変えず、録り直し・スキップ・破棄で値が保たれることをテストする。
* `whisper_lora/` への再エクスポート時 → `path_guard` 境界内でマニフェストを更新するとともに、今回の対象外となった古い `.wav` を `dataset/audio/` から除去する（削除された発話が次回学習に混入するのを防ぐため）。

## セキュリティ境界

* `train_colab.ipynb` への `drive_root` 等の設定埋め込み時 → `/` 始まりの非空 POSIX パス（制御文字・NUL・`..` 禁止）として検証したうえで `json.dumps()` 経由でコードセルへ埋め込む（生文字列補間によるコードインジェクションを防ぐため）。
* 既存 `project.json` があるディレクトリへの `init` 実行時 → 既存プロジェクトの上書きを `ValidationError`（終了コード `1`）で拒否し、読み込み時も `version`・ID 重複・`audio_relpath` の `path_guard` 境界を検証する。

* 外部の書き出しフォルダ（ju 等）から音声を取り込むとき → `file_name` は `audio/<id>.wav` の完全一致に限って `WavRepository.read_wav` で PCM の実長まで検証し、プロジェクトへは書き先の不在を確かめてから `write_wav_atomic`（`os.replace` で既存を黙って置き換えるため）で書く。

## OS・環境差異・アーキテクチャ規約

* `features/recording/repository.py` での `sounddevice` 使用時 → PortAudio 未導入環境（CI / ヘッドレス）での import 時クラッシュを防ぐためメソッド内で遅延 import し、`OSError` / `ImportError` を `AudioDeviceError`（終了コード `4`）へ変換する。
* `shared/path_guard.py` および `shared/manifest_io.py` の利用境界 → ファイルシステム操作を含むため Infra 層専用とし、Core 層（`features/*/service.py`, `features/*/model.py`）からの import を `test_architecture.py` で禁止する。
