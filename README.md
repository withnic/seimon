# seimon

Whisper LoRA 向けの音声データセット収録・エクスポート・学習・CER 評価をローカルで管理するツール。

## 前提

- Python 3.11 以上
- [uv](https://docs.astral.sh/uv/) 0.8.0 以上

## 使い方（Phase 1: `init` / `status`）

台本（`.txt` / `.csv` / `.jsonl`、UTF-8）からプロジェクトを初期化し、進捗を確認できる。

```sh
# ヘルプ表示
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify python -m seimon --help

# プロジェクト初期化
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify python -m seimon init ./my_project --script ./script.txt --name my_voice --language ja

# 進捗表示
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify python -m seimon status ./my_project
```

## 開発・検証コマンド

```sh
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff format --check .
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify ruff check .
uv run --project . --no-env-file --locked --isolated --no-default-groups --group reifu-verify pytest -m "not slow"
```
