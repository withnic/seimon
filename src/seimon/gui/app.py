"""tkinter desktop GUI Presentation layer for seimon (no WebView, no business logic)."""

import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from seimon.features.evaluation.model import DEFAULT_EVAL_MODEL_RELPATH
from seimon.features.ju_import.model import ImportPlan
from seimon.features.recording.model import AudioDeviceInfo
from seimon.features.script.model import Utterance, UtteranceStatus
from seimon.features.training.model import (
    DEFAULT_BASE_MODEL,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_TRAIN_EPOCHS,
)
from seimon.features.training.service import describe_preset_summary
from seimon.gui.controller import GuiController, JuImportRequest
from seimon.shared.errors import SeimonError

_STATUS_LABELS: dict[UtteranceStatus, str] = {
    UtteranceStatus.PENDING: "未録音",
    UtteranceStatus.RECORDED: "録音済",
    UtteranceStatus.SKIPPED: "スキップ",
}


_WINDOW_ICON_PATH = Path(__file__).parent / "assets" / "seimon.ico"
_APP_USER_MODEL_ID = "seimon.gui"

_DEFAULT_DEVICE_LABEL = "既定（システム標準）"

_PRESET_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "自動おすすめ（発話数から自動判定）"),
    ("tiny", "お試し・超少量（〜30 発話向け）"),
    ("small", "少量（30〜100 発話向け / 苦手単語の調整）"),
    ("medium", "標準・おすすめ（100〜300 発話向け）"),
    ("large", "大量（300 発話以上向け）"),
    ("manual", "手動設定（エポック・学習率を自分で入力）"),
)


def _format_device_label(device: AudioDeviceInfo) -> str:
    if device.hostapi:
        return f"[{device.index}] {device.name} ({device.hostapi})"
    return f"[{device.index}] {device.name}"


def _excerpt_text(text: str, max_chars: int = 36) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 1]}…"


_MAX_SHOWN_JU_REJECTS = 20


def _format_ju_plan_text(plan: ImportPlan, *, is_new_project: bool) -> str:
    lines = [
        f"追加: {len(plan.add)} 件",
        f"文字の更新: {len(plan.update)} 件",
        f"変更なし: {len(plan.skip)} 件",
        f"取り込めない行: {len(plan.reject)} 件",
    ]
    if is_new_project:
        lines = [lines[0], lines[3]]
    if plan.reject:
        lines.append("")
        lines.append("取り込めない理由:")
        for line_no, reason in plan.reject[:_MAX_SHOWN_JU_REJECTS]:
            lines.append(f"  {line_no} 行目: {reason}")
        remaining = len(plan.reject) - _MAX_SHOWN_JU_REJECTS
        if remaining > 0:
            lines.append(f"  ほか {remaining} 件")
    return "\n".join(lines)


def _format_eval_summary_lines(report: Any) -> list[str]:
    target = report.target_summary
    target_acc = max(0.0, (1.0 - target.corpus_cer) * 100.0)
    target_err = target.corpus_cer * 100.0
    lines = [
        f"学習後モデルの正確さ: {target_acc:.1f}% "
        f"(文字ミス率 {target_err:.1f}% / テスト {target.sample_count} 件 / "
        f"CER={target.corpus_cer:.4f})"
    ]
    if report.base_summary is not None and report.cer_delta is not None:
        base = report.base_summary
        base_acc = max(0.0, (1.0 - base.corpus_cer) * 100.0)
        delta_pct = -report.cer_delta * 100.0
        if report.cer_delta <= -0.01:
            verdict = f"元のモデル ({base_acc:.1f}%) より +{delta_pct:.1f}% 改善しました！"
            next_step = "次: 下の表で苦手単語が直っていれば成功です。"
        elif report.cer_delta >= 0.01:
            verdict = f"元のモデル ({base_acc:.1f}%) より {-delta_pct:.1f}% 悪化しました"
            next_step = (
                "次: Whisper が間違えやすい単語や話し方を含むセリフを"
                " 100〜300 発話ほど集めて再学習するのがおすすめです。"
            )
        else:
            verdict = (
                f"元のモデル ({base_acc:.1f}%) とほぼ同じです"
                f"（差 {delta_pct:+.1f}%・1〜2 文字レベルの誤差）"
            )
            next_step = (
                "次: 一般文は元モデルも得意なため、固有名詞・口癖を混ぜて"
                " 100 発話以上に増やすと差が出やすくなります。"
            )
        lines.append(f"比較結果: {verdict} (差分={report.cer_delta:+.4f})")
        lines.append(next_step)
    if target.sample_count < 10:
        lines.append(
            f"※ テストが {target.sample_count} 件と少ないため、1〜2 文字の違いで数値が動きます。"
            "下の表で直接見比べてみてください。"
        )
    return lines


class SeimonApp:
    """Main tkinter desktop window delegating all state and I/O to GuiController."""

    def __init__(
        self,
        root: Any,
        *,
        controller: GuiController | None = None,
        initial_project_dir: Path | None = None,
    ) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, simpledialog, ttk

        self._tk = tk
        self._ttk = ttk
        self._filedialog = filedialog
        self._messagebox = messagebox
        self._simpledialog = simpledialog
        self._root = root
        self._destroyed = False
        self._closing = False
        self._updating_tree = False
        self._updating_devices = False
        self._input_option_ids: list[int | None] = [None]
        self._output_option_ids: list[int | None] = [None]

        self._controller = (
            controller
            if controller is not None
            else GuiController(
                on_log=self._on_controller_log,
                on_state_change=self._on_controller_state_change,
            )
        )
        if controller is not None:
            self._controller.set_callbacks(
                on_log=self._on_controller_log,
                on_state_change=self._on_controller_state_change,
            )

        self._root.title("seimon — Whisper LoRA 音声収録スタジオ")
        self._root.geometry("1040x700")
        self._root.minsize(820, 560)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._refresh_ui()
        self._refresh_devices_async(show_error_dialog=False)

        if initial_project_dir is not None:
            self._run_async(
                "プロジェクト読み込み",
                lambda: self._controller.open_project(initial_project_dir),
            )

    def _schedule_ui(self, callback: Callable[[], None]) -> None:
        if self._destroyed:
            return
        try:
            self._root.after(0, callback)
        except (self._tk.TclError, RuntimeError):
            pass

    def _on_controller_log(self, message: str) -> None:
        self._schedule_ui(lambda: self._append_log(message))

    def _on_controller_state_change(self) -> None:
        self._schedule_ui(self._refresh_ui)

    def _build_ui(self) -> None:
        tk = self._tk
        ttk = self._ttk

        self._root.columnconfigure(0, weight=1)
        self._root.rowconfigure(2, weight=1)

        toolbar = ttk.Frame(self._root, padding=(10, 8))
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.columnconfigure(5, weight=1)

        self._btn_new = ttk.Button(
            toolbar,
            text="台本から新規作成",
            command=self._handle_new_project,
        )
        self._btn_new.grid(row=0, column=0, padx=(0, 6))

        self._btn_open = ttk.Button(
            toolbar,
            text="既存プロジェクトを開く",
            command=self._handle_open_project,
        )
        self._btn_open.grid(row=0, column=1, padx=(0, 6))

        self._btn_export = ttk.Button(
            toolbar,
            text="whisper_lora/ エクスポート",
            command=self._handle_export_bundle,
        )
        self._btn_export.grid(row=0, column=2, padx=(0, 6))

        self._btn_import_ju = ttk.Button(
            toolbar,
            text="ju から取り込む",
            command=self._handle_import_ju,
        )
        self._btn_import_ju.grid(row=0, column=3, padx=(0, 6))

        self._btn_new_from_ju = ttk.Button(
            toolbar,
            text="ju データから新規作成",
            command=self._handle_new_project_from_ju,
        )
        self._btn_new_from_ju.grid(row=0, column=4, padx=(0, 12))

        self._project_var = tk.StringVar(value="プロジェクト未読み込み")
        ttk.Label(toolbar, textvariable=self._project_var, anchor="w").grid(
            row=0, column=5, sticky="ew"
        )

        device_bar = ttk.Frame(self._root, padding=(10, 0, 10, 6))
        device_bar.grid(row=1, column=0, sticky="ew")
        device_bar.columnconfigure(1, weight=1)
        device_bar.columnconfigure(3, weight=1)

        ttk.Label(device_bar, text="マイク:").grid(row=0, column=0, sticky="w", padx=(0, 4))
        self._input_device_var = tk.StringVar(value=_DEFAULT_DEVICE_LABEL)
        self._combo_input = ttk.Combobox(
            device_bar,
            textvariable=self._input_device_var,
            values=[_DEFAULT_DEVICE_LABEL],
            state="readonly",
            width=30,
        )
        self._combo_input.grid(row=0, column=1, sticky="ew", padx=(0, 10))
        self._combo_input.bind("<<ComboboxSelected>>", self._handle_select_input_device)

        ttk.Label(device_bar, text="出力:").grid(row=0, column=2, sticky="w", padx=(0, 4))
        self._output_device_var = tk.StringVar(value=_DEFAULT_DEVICE_LABEL)
        self._combo_output = ttk.Combobox(
            device_bar,
            textvariable=self._output_device_var,
            values=[_DEFAULT_DEVICE_LABEL],
            state="readonly",
            width=30,
        )
        self._combo_output.grid(row=0, column=3, sticky="ew", padx=(0, 8))
        self._combo_output.bind("<<ComboboxSelected>>", self._handle_select_output_device)

        self._btn_refresh_devices = ttk.Button(
            device_bar,
            text="更新",
            command=self._handle_refresh_devices,
            width=6,
        )
        self._btn_refresh_devices.grid(row=0, column=4, sticky="e")

        paned = ttk.PanedWindow(self._root, orient=tk.HORIZONTAL)
        paned.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))

        left_frame = ttk.Frame(paned, padding=6)
        left_frame.columnconfigure(0, weight=1)
        left_frame.rowconfigure(2, weight=1)
        paned.add(left_frame, weight=2)

        self._summary_var = tk.StringVar(value="総数: 0 / 録音済: 0 / 未録音: 0 / スキップ: 0")
        ttk.Label(left_frame, textvariable=self._summary_var, anchor="w").grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4)
        )

        self._progress = ttk.Progressbar(left_frame, mode="determinate", maximum=1, value=0)
        self._progress.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        columns = ("id", "source", "status", "duration", "retakes", "text")
        self._tree = ttk.Treeview(
            left_frame,
            columns=columns,
            show="headings",
            selectmode="browse",
        )
        self._tree.heading("id", text="ID")
        self._tree.heading("source", text="由来")
        self._tree.heading("status", text="状態")
        self._tree.heading("duration", text="秒数")
        self._tree.heading("retakes", text="リテイク")
        self._tree.heading("text", text="セリフ抜粋")
        self._tree.column("id", width=55, anchor="center", stretch=False)
        self._tree.column("source", width=40, anchor="center", stretch=False)
        self._tree.column("status", width=75, anchor="center", stretch=False)
        self._tree.column("duration", width=65, anchor="e", stretch=False)
        self._tree.column("retakes", width=65, anchor="e", stretch=False)
        self._tree.column("text", width=210, anchor="w", stretch=True)
        self._tree.grid(row=2, column=0, sticky="nsew")

        tree_scroll = ttk.Scrollbar(left_frame, orient=tk.VERTICAL, command=self._tree.yview)
        tree_scroll.grid(row=2, column=1, sticky="ns")
        self._tree.configure(yscrollcommand=tree_scroll.set)
        self._tree.bind("<<TreeviewSelect>>", self._handle_tree_select)

        right_frame = ttk.Frame(paned, padding=6)
        right_frame.columnconfigure(0, weight=1)
        right_frame.rowconfigure(1, weight=2)
        right_frame.rowconfigure(3, weight=2)
        paned.add(right_frame, weight=3)

        self._utterance_meta_var = tk.StringVar(value="発話が選択されていません")
        ttk.Label(
            right_frame,
            textvariable=self._utterance_meta_var,
            font=("TkDefaultFont", 11, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", pady=(0, 6))

        text_frame = ttk.LabelFrame(right_frame, text="読み上げセリフ", padding=8)
        text_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 8))
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)

        self._utterance_text = tk.Text(
            text_frame,
            wrap=tk.WORD,
            height=6,
            font=("TkDefaultFont", 16),
            state=tk.DISABLED,
            padx=8,
            pady=8,
        )
        self._utterance_text.grid(row=0, column=0, sticky="nsew")

        controls = ttk.Frame(right_frame, padding=(0, 4))
        controls.grid(row=2, column=0, sticky="ew", pady=(0, 8))

        self._btn_record = ttk.Button(
            controls,
            text="録音開始",
            command=self._handle_toggle_record,
        )
        self._btn_record.grid(row=0, column=0, padx=(0, 6), pady=2)

        self._btn_play = ttk.Button(
            controls,
            text="再生",
            command=self._handle_play,
        )
        self._btn_play.grid(row=0, column=1, padx=(0, 6), pady=2)

        self._btn_skip = ttk.Button(
            controls,
            text="スキップ",
            command=self._handle_skip,
        )
        self._btn_skip.grid(row=0, column=2, padx=(0, 6), pady=2)

        self._btn_prev = ttk.Button(
            controls,
            text="前のセリフ",
            command=self._handle_prev,
        )
        self._btn_prev.grid(row=0, column=3, padx=(0, 6), pady=2)

        self._btn_next_pending = ttk.Button(
            controls,
            text="次の未録音",
            command=self._handle_next_pending,
        )
        self._btn_next_pending.grid(row=0, column=4, pady=2)

        notebook = ttk.Notebook(right_frame)
        notebook.grid(row=3, column=0, sticky="nsew")

        log_tab = ttk.Frame(notebook, padding=6)
        log_tab.columnconfigure(0, weight=1)
        log_tab.rowconfigure(0, weight=1)
        notebook.add(log_tab, text="実行ログ")

        self._log_text = tk.Text(
            log_tab,
            wrap=tk.WORD,
            height=8,
            state=tk.DISABLED,
        )
        self._log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll = ttk.Scrollbar(log_tab, orient=tk.VERTICAL, command=self._log_text.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self._log_text.configure(yscrollcommand=log_scroll.set)

        log_actions = ttk.Frame(log_tab, padding=(0, 6, 0, 0))
        log_actions.grid(row=1, column=0, columnspan=2, sticky="w")
        self._btn_copy_report_log = ttk.Button(
            log_actions,
            text="AI 相談用レポートをコピー",
            command=self._handle_copy_ai_report,
        )
        self._btn_copy_report_log.grid(row=0, column=0)

        ml_tab = ttk.Frame(notebook, padding=10)
        ml_tab.columnconfigure(1, weight=1)
        notebook.add(ml_tab, text="学習")

        self._train_base_model_var = tk.StringVar(value=DEFAULT_BASE_MODEL)
        self._train_preset_var = tk.StringVar(value=_PRESET_CHOICES[0][1])
        self._train_epochs_var = tk.StringVar(value=str(DEFAULT_NUM_TRAIN_EPOCHS))
        self._train_lr_var = tk.StringVar(value=str(DEFAULT_LEARNING_RATE))
        self._train_dataset_var = tk.StringVar(value="")
        self._train_config_var = tk.StringVar(value="")
        self._train_export_ggml_var = tk.BooleanVar(value=True)

        ttk.Label(ml_tab, text="ベースモデル:").grid(
            row=0, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._entry_base_model = ttk.Entry(ml_tab, textvariable=self._train_base_model_var)
        self._entry_base_model.grid(row=0, column=1, columnspan=2, sticky="ew", pady=2)

        ttk.Label(ml_tab, text="学習プリセット:").grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._combo_preset = ttk.Combobox(
            ml_tab,
            textvariable=self._train_preset_var,
            values=[label for _, label in _PRESET_CHOICES],
            state="readonly",
        )
        self._combo_preset.grid(row=1, column=1, columnspan=2, sticky="ew", pady=2)
        self._combo_preset.bind("<<ComboboxSelected>>", self._handle_preset_change)

        hyper_frame = ttk.Frame(ml_tab)
        hyper_frame.grid(row=2, column=0, columnspan=3, sticky="ew", pady=2)
        ttk.Label(hyper_frame, text="手動時 — エポック数:").grid(
            row=0, column=0, sticky="w", padx=(0, 6)
        )
        self._entry_epochs = ttk.Entry(hyper_frame, textvariable=self._train_epochs_var, width=8)
        self._entry_epochs.grid(row=0, column=1, sticky="w", padx=(0, 14))
        ttk.Label(hyper_frame, text="学習率:").grid(row=0, column=2, sticky="w", padx=(0, 6))
        self._entry_lr = ttk.Entry(hyper_frame, textvariable=self._train_lr_var, width=12)
        self._entry_lr.grid(row=0, column=3, sticky="w")

        ttk.Label(ml_tab, text="データセット (任意):").grid(
            row=3, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._entry_dataset = ttk.Entry(ml_tab, textvariable=self._train_dataset_var)
        self._entry_dataset.grid(row=3, column=1, sticky="ew", pady=2)
        self._btn_browse_dataset = ttk.Button(
            ml_tab,
            text="選択...",
            command=self._handle_browse_dataset,
        )
        self._btn_browse_dataset.grid(row=3, column=2, padx=(6, 0), pady=2)

        ttk.Label(ml_tab, text="設定 JSON (任意):").grid(
            row=4, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._entry_config = ttk.Entry(ml_tab, textvariable=self._train_config_var)
        self._entry_config.grid(row=4, column=1, sticky="ew", pady=2)
        self._btn_browse_config = ttk.Button(
            ml_tab,
            text="選択...",
            command=self._handle_browse_config,
        )
        self._btn_browse_config.grid(row=4, column=2, padx=(6, 0), pady=2)

        ml_buttons = ttk.Frame(ml_tab)
        ml_buttons.grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 4))

        self._btn_train = ttk.Button(
            ml_buttons,
            text="ローカル LoRA 学習",
            command=self._handle_train,
        )
        self._btn_train.grid(row=0, column=0, padx=(0, 8))

        self._btn_convert_ggml = ttk.Button(
            ml_buttons,
            text="既存モデルを GGUF / GGML に変換...",
            command=self._handle_convert_ggml,
        )
        self._btn_convert_ggml.grid(row=0, column=1, padx=(0, 8))

        self._chk_export_ggml = ttk.Checkbutton(
            ml_tab,
            text="学習後に GGUF (.gguf / Hex・transcribe.cpp 用) へ自動変換",
            variable=self._train_export_ggml_var,
        )
        self._chk_export_ggml.grid(row=6, column=0, columnspan=3, sticky="w", pady=(0, 4))

        self._ml_notice_var = tk.StringVar(value="")
        ttk.Label(
            ml_tab,
            textvariable=self._ml_notice_var,
            justify=tk.LEFT,
            anchor="w",
        ).grid(row=7, column=0, columnspan=3, sticky="ew")

        eval_tab = ttk.Frame(notebook, padding=8)
        eval_tab.columnconfigure(1, weight=1)
        eval_tab.rowconfigure(5, weight=1)
        notebook.add(eval_tab, text="評価（CER）")

        self._eval_model_var = tk.StringVar(value=DEFAULT_EVAL_MODEL_RELPATH)
        self._eval_compare_base_var = tk.BooleanVar(value=False)
        self._eval_base_model_var = tk.StringVar(value=DEFAULT_BASE_MODEL)
        self._eval_dataset_var = tk.StringVar(value="")

        ttk.Label(eval_tab, text="評価モデル:").grid(
            row=0, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._entry_eval_model = ttk.Entry(eval_tab, textvariable=self._eval_model_var)
        self._entry_eval_model.grid(row=0, column=1, sticky="ew", pady=2)
        self._btn_browse_eval_model = ttk.Button(
            eval_tab,
            text="選択...",
            command=self._handle_browse_eval_model,
        )
        self._btn_browse_eval_model.grid(row=0, column=2, padx=(6, 0), pady=2)

        self._chk_compare_base = ttk.Checkbutton(
            eval_tab,
            text="ベースモデル比較:",
            variable=self._eval_compare_base_var,
            command=self._refresh_ui,
        )
        self._chk_compare_base.grid(row=1, column=0, sticky="w", padx=(0, 6), pady=2)
        self._entry_eval_base_model = ttk.Entry(eval_tab, textvariable=self._eval_base_model_var)
        self._entry_eval_base_model.grid(row=1, column=1, columnspan=2, sticky="ew", pady=2)

        ttk.Label(eval_tab, text="データセット (任意):").grid(
            row=2, column=0, sticky="w", padx=(0, 6), pady=2
        )
        self._entry_eval_dataset = ttk.Entry(eval_tab, textvariable=self._eval_dataset_var)
        self._entry_eval_dataset.grid(row=2, column=1, sticky="ew", pady=2)
        self._btn_browse_eval_dataset = ttk.Button(
            eval_tab,
            text="選択...",
            command=self._handle_browse_eval_dataset,
        )
        self._btn_browse_eval_dataset.grid(row=2, column=2, padx=(6, 0), pady=2)

        eval_actions = ttk.Frame(eval_tab)
        eval_actions.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(4, 4))
        self._btn_eval = ttk.Button(
            eval_actions,
            text="CER 評価を実行",
            command=self._handle_eval,
        )
        self._btn_eval.grid(row=0, column=0, padx=(0, 8))
        self._btn_copy_report_eval = ttk.Button(
            eval_actions,
            text="AI 相談用レポートをコピー",
            command=self._handle_copy_ai_report,
        )
        self._btn_copy_report_eval.grid(row=0, column=1, padx=(0, 10))
        ttk.Label(
            eval_actions,
            text="※データ未指定時は検証分割を自動評価",
        ).grid(row=0, column=2, sticky="w")

        self._eval_summary_var = tk.StringVar(value="評価未実行")
        ttk.Label(
            eval_tab,
            textvariable=self._eval_summary_var,
            justify=tk.LEFT,
            anchor="w",
        ).grid(row=4, column=0, columnspan=3, sticky="ew", pady=(0, 4))

        eval_tree_frame = ttk.Frame(eval_tab)
        eval_tree_frame.grid(row=5, column=0, columnspan=3, sticky="nsew")
        eval_tree_frame.columnconfigure(0, weight=1)
        eval_tree_frame.rowconfigure(0, weight=1)

        eval_columns = ("id", "cer", "base_cer", "reference", "hypothesis")
        self._eval_tree = ttk.Treeview(
            eval_tree_frame,
            columns=eval_columns,
            show="headings",
            height=5,
        )
        self._eval_tree.heading("id", text="ID")
        self._eval_tree.heading("cer", text="CER")
        self._eval_tree.heading("base_cer", text="Base CER")
        self._eval_tree.heading("reference", text="正解テキスト")
        self._eval_tree.heading("hypothesis", text="認識結果")
        self._eval_tree.column("id", width=48, anchor="center", stretch=False)
        self._eval_tree.column("cer", width=64, anchor="e", stretch=False)
        self._eval_tree.column("base_cer", width=72, anchor="e", stretch=False)
        self._eval_tree.column("reference", width=160, anchor="w", stretch=True)
        self._eval_tree.column("hypothesis", width=160, anchor="w", stretch=True)
        self._eval_tree.grid(row=0, column=0, sticky="nsew")

        eval_scroll = ttk.Scrollbar(
            eval_tree_frame, orient=tk.VERTICAL, command=self._eval_tree.yview
        )
        eval_scroll.grid(row=0, column=1, sticky="ns")
        self._eval_tree.configure(yscrollcommand=eval_scroll.set)

    def _append_log(self, message: str) -> None:
        if self._destroyed:
            return
        tk = self._tk
        self._log_text.configure(state=tk.NORMAL)
        self._log_text.insert(tk.END, f"{message}\n")
        self._log_text.see(tk.END)
        self._log_text.configure(state=tk.DISABLED)

    def _set_utterance_text(self, text: str) -> None:
        tk = self._tk
        self._utterance_text.configure(state=tk.NORMAL)
        self._utterance_text.delete("1.0", tk.END)
        self._utterance_text.insert("1.0", text)
        self._utterance_text.configure(state=tk.DISABLED)

    def _refresh_ui(self) -> None:
        if self._destroyed:
            return

        project = self._controller.project
        project_dir = self._controller.project_dir
        summary = self._controller.get_summary()
        selected = self._controller.selected_utterance
        is_recording = self._controller.is_recording
        is_busy = self._controller.is_busy

        if project is None or project_dir is None or summary is None:
            self._project_var.set("プロジェクト未読み込み")
            self._summary_var.set("総数: 0 / 録音済: 0 / 未録音: 0 / スキップ: 0")
            self._progress.configure(maximum=1, value=0)
            self._utterance_meta_var.set("発話が選択されていません")
            self._set_utterance_text("")
        else:
            self._project_var.set(f"{project.project_name} ({project.language}) — {project_dir}")
            self._summary_var.set(
                f"総数: {summary.total} / 録音済: {summary.recorded} / "
                f"未録音: {summary.pending} / スキップ: {summary.skipped} / "
                f"合計: {summary.total_duration_sec:.1f}s"
            )
            self._progress.configure(
                maximum=max(summary.total, 1),
                value=summary.recorded + summary.skipped,
            )

            if selected is None:
                self._utterance_meta_var.set("発話が選択されていません")
                self._set_utterance_text("")
            else:
                dur_str = (
                    f"{selected.duration_sec:.2f}s" if selected.duration_sec is not None else "-"
                )
                status_label = _STATUS_LABELS.get(selected.status, selected.status.value)
                rec_badge = "  [録音中]" if is_recording else ""
                self._utterance_meta_var.set(
                    f"ID: {selected.id} | 状態: {status_label} | "
                    f"長さ: {dur_str} | リテイク: {selected.retake_count}{rec_badge}"
                )
                self._set_utterance_text(selected.text)

        self._refresh_tree(project.utterances if project is not None else [], selected)
        self._refresh_devices_ui(is_recording or is_busy or self._closing)
        self._refresh_train_guide(summary.recorded if summary is not None else 0)
        self._refresh_buttons(project is not None, selected, is_recording, is_busy)

    def _selected_preset_key(self) -> str:
        idx = self._combo_preset.current()
        if 0 <= idx < len(_PRESET_CHOICES):
            return _PRESET_CHOICES[idx][0]
        label = self._train_preset_var.get()
        for key, choice_label in _PRESET_CHOICES:
            if choice_label == label:
                return key
        return "auto"

    def _refresh_train_guide(self, recorded_count: int) -> None:
        preset_key = self._selected_preset_key()
        self._ml_notice_var.set(describe_preset_summary(preset_key, recorded_count))

    def _handle_preset_change(self, _event: Any) -> None:
        self._refresh_ui()

    def _refresh_devices_ui(self, blocked: bool) -> None:
        self._updating_devices = True
        try:
            for combo, var, devices, selected_id, id_attr in (
                (
                    self._combo_input,
                    self._input_device_var,
                    self._controller.input_devices,
                    self._controller.selected_input_device,
                    "_input_option_ids",
                ),
                (
                    self._combo_output,
                    self._output_device_var,
                    self._controller.output_devices,
                    self._controller.selected_output_device,
                    "_output_option_ids",
                ),
            ):
                labels = [_DEFAULT_DEVICE_LABEL]
                option_ids: list[int | None] = [None]
                selected_label = _DEFAULT_DEVICE_LABEL
                for dev in devices:
                    label = _format_device_label(dev)
                    labels.append(label)
                    option_ids.append(dev.index)
                    if dev.index == selected_id:
                        selected_label = label
                setattr(self, id_attr, option_ids)
                combo.configure(values=labels)
                var.set(selected_label)
                combo.configure(state="disabled" if blocked else "readonly")
            self._btn_refresh_devices.configure(
                state=self._tk.DISABLED if blocked else self._tk.NORMAL
            )
        finally:
            self._updating_devices = False

    def _refresh_tree(
        self,
        utterances: list[Utterance],
        selected: Utterance | None,
    ) -> None:
        self._updating_tree = True
        try:
            existing = set(self._tree.get_children())
            desired_ids = {u.id for u in utterances}
            for item_id in existing - desired_ids:
                self._tree.delete(item_id)

            for index, u in enumerate(utterances):
                dur_str = f"{u.duration_sec:.2f}s" if u.duration_sec is not None else "-"
                values = (
                    u.id,
                    "ju" if u.source_id is not None else "",
                    _STATUS_LABELS.get(u.status, u.status.value),
                    dur_str,
                    str(u.retake_count),
                    _excerpt_text(u.text),
                )
                if u.id in existing:
                    self._tree.item(u.id, values=values)
                    self._tree.move(u.id, "", index)
                else:
                    self._tree.insert("", index, iid=u.id, values=values)

            if selected is not None and self._tree.exists(selected.id):
                self._tree.selection_set(selected.id)
                self._tree.see(selected.id)
            else:
                self._tree.selection_remove(*self._tree.selection())
        finally:
            self._updating_tree = False

    def _refresh_buttons(
        self,
        has_project: bool,
        selected: Utterance | None,
        is_recording: bool,
        is_busy: bool,
    ) -> None:
        tk = self._tk
        blocked = is_recording or is_busy or self._closing
        idle_with_project = has_project and not blocked
        idle_with_selected = idle_with_project and selected is not None

        self._btn_new.configure(state=tk.DISABLED if blocked else tk.NORMAL)
        self._btn_open.configure(state=tk.DISABLED if blocked else tk.NORMAL)
        self._btn_export.configure(state=tk.NORMAL if idle_with_project else tk.DISABLED)
        self._btn_import_ju.configure(state=tk.NORMAL if idle_with_project else tk.DISABLED)
        self._btn_new_from_ju.configure(state=tk.DISABLED if blocked else tk.NORMAL)

        if is_recording:
            self._btn_record.configure(
                text="録音停止",
                state=tk.DISABLED if (is_busy or self._closing) else tk.NORMAL,
            )
        else:
            rec_label = (
                "録り直し開始"
                if selected is not None and selected.status == UtteranceStatus.RECORDED
                else "録音開始"
            )
            self._btn_record.configure(
                text=rec_label,
                state=tk.NORMAL if idle_with_selected else tk.DISABLED,
            )

        can_play = (
            idle_with_selected and selected is not None and selected.audio_relpath is not None
        )
        self._btn_play.configure(state=tk.NORMAL if can_play else tk.DISABLED)
        self._btn_skip.configure(state=tk.NORMAL if idle_with_selected else tk.DISABLED)
        self._btn_prev.configure(state=tk.NORMAL if idle_with_project else tk.DISABLED)
        self._btn_next_pending.configure(state=tk.NORMAL if idle_with_project else tk.DISABLED)

        self._btn_train.configure(
            state=tk.NORMAL if (idle_with_project and self._controller.can_train) else tk.DISABLED
        )
        self._btn_convert_ggml.configure(
            state=tk.NORMAL if (not blocked and self._controller.can_convert) else tk.DISABLED
        )
        self._btn_eval.configure(
            state=tk.NORMAL
            if (idle_with_project and self._controller.can_evaluate)
            else tk.DISABLED
        )
        train_input_state = tk.DISABLED if blocked else tk.NORMAL
        for widget in (
            self._entry_base_model,
            self._entry_dataset,
            self._btn_browse_dataset,
            self._entry_config,
            self._btn_browse_config,
            self._chk_export_ggml,
            self._entry_eval_model,
            self._btn_browse_eval_model,
            self._chk_compare_base,
            self._entry_eval_dataset,
            self._btn_browse_eval_dataset,
        ):
            widget.configure(state=train_input_state)
        self._combo_preset.configure(state="disabled" if blocked else "readonly")
        manual_hyper_state = (
            tk.NORMAL if (not blocked and self._selected_preset_key() == "manual") else tk.DISABLED
        )
        self._entry_epochs.configure(state=manual_hyper_state)
        self._entry_lr.configure(state=manual_hyper_state)
        eval_base_state = (
            tk.NORMAL if (not blocked and self._eval_compare_base_var.get()) else tk.DISABLED
        )
        self._entry_eval_base_model.configure(state=eval_base_state)

    def _run_async(
        self,
        action_label: str,
        fn: Callable[[], Any],
        *,
        on_success: Callable[[Any], None] | None = None,
    ) -> None:
        def _worker() -> None:
            try:
                result = fn()
            except SeimonError as exc:
                msg = str(exc)
                self._schedule_ui(lambda: self._show_error(action_label, msg))
                return
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                self._schedule_ui(lambda: self._show_error(action_label, msg))
                return

            if on_success is not None:
                self._schedule_ui(lambda: on_success(result))

        threading.Thread(target=_worker, daemon=True).start()

    def _show_error(self, title: str, message: str) -> None:
        if self._destroyed:
            return
        line = f"[ERROR] {title}: {message}"
        self._controller.record_log(line)
        self._append_log(line)
        self._refresh_ui()
        if self._closing:
            return
        self._messagebox.showerror(title, message, parent=self._root)

    def _show_info(self, title: str, message: str) -> None:
        if self._destroyed or self._closing:
            return
        self._refresh_ui()
        self._messagebox.showinfo(title, message, parent=self._root)

    def _handle_tree_select(self, _event: Any) -> None:
        if self._updating_tree or self._closing:
            return
        selection = self._tree.selection()
        if not selection:
            return
        utterance_id = selection[0]
        if utterance_id == self._controller.selected_utterance_id:
            return
        try:
            self._controller.select_utterance(utterance_id)
        except SeimonError as exc:
            self._show_error("発話選択", str(exc))

    def _refresh_devices_async(self, *, show_error_dialog: bool) -> None:
        def _worker() -> None:
            try:
                self._controller.refresh_audio_devices()
            except SeimonError as exc:
                msg = str(exc)
                if show_error_dialog:
                    self._schedule_ui(lambda: self._show_error("音声デバイス更新", msg))
                else:
                    self._schedule_ui(lambda: self._append_log(f"[WARN] 音声デバイス取得: {msg}"))
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                if show_error_dialog:
                    self._schedule_ui(lambda: self._show_error("音声デバイス更新", msg))
                else:
                    self._schedule_ui(lambda: self._append_log(f"[WARN] 音声デバイス取得: {msg}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _handle_refresh_devices(self) -> None:
        self._refresh_devices_async(show_error_dialog=True)

    def _handle_select_device(
        self,
        combo: Any,
        option_ids: list[int | None],
        setter: Callable[[int | None], None],
        title: str,
    ) -> None:
        if self._updating_devices or self._closing:
            return
        idx = combo.current()
        if idx < 0 or idx >= len(option_ids):
            return
        try:
            setter(option_ids[idx])
        except SeimonError as exc:
            self._show_error(title, str(exc))

    def _handle_select_input_device(self, _event: Any) -> None:
        self._handle_select_device(
            self._combo_input,
            self._input_option_ids,
            self._controller.set_input_device,
            "マイク選択",
        )

    def _handle_select_output_device(self, _event: Any) -> None:
        self._handle_select_device(
            self._combo_output,
            self._output_option_ids,
            self._controller.set_output_device,
            "出力デバイス選択",
        )

    def _handle_new_project(self) -> None:
        script_file = self._filedialog.askopenfilename(
            parent=self._root,
            title="台本ファイルを選択",
            filetypes=[
                ("台本ファイル", "*.txt *.csv *.jsonl"),
                ("すべてのファイル", "*.*"),
            ],
        )
        if not script_file:
            return
        project_dir = self._filedialog.askdirectory(
            parent=self._root,
            title="プロジェクト保存先ディレクトリを選択",
        )
        if not project_dir:
            return
        self._run_async(
            "台本から新規作成",
            lambda: self._controller.create_project_from_script(project_dir, script_file),
        )

    def _handle_open_project(self) -> None:
        project_dir = self._filedialog.askdirectory(
            parent=self._root,
            title="既存プロジェクトディレクトリを選択",
        )
        if not project_dir:
            return
        self._run_async(
            "既存プロジェクトを開く",
            lambda: self._controller.open_project(project_dir),
        )

    def _handle_export_bundle(self) -> None:
        out_dir = self._filedialog.askdirectory(
            parent=self._root,
            title="whisper_lora/ 出力先の親ディレクトリを選択",
        )
        if not out_dir:
            return
        self._run_async(
            "whisper_lora/ エクスポート",
            lambda: self._controller.export_bundle(out_dir),
            on_success=lambda res: self._show_info(
                "エクスポート完了",
                f"エクスポートが完了しました:\n{res.bundle_root}\n"
                f"件数: {res.total_count} "
                f"(train={res.train_count}, validation={res.validation_count})",
            ),
        )

    def _handle_import_ju(self) -> None:
        ju_dir = self._filedialog.askdirectory(
            parent=self._root,
            title="ju で書き出したフォルダ（ju_manifest.jsonl があるフォルダ）を選択",
        )
        if not ju_dir:
            return
        self._run_async(
            "ju から取り込む",
            lambda: self._controller.plan_ju_import(ju_dir),
            on_success=self._confirm_ju_import,
        )

    def _handle_new_project_from_ju(self) -> None:
        ju_dir = self._filedialog.askdirectory(
            parent=self._root,
            title="ju で書き出したフォルダ（ju_manifest.jsonl があるフォルダ）を選択",
        )
        if not ju_dir:
            return
        project_dir = self._filedialog.askdirectory(
            parent=self._root,
            title="新しいプロジェクトのフォルダを選択（空のフォルダ）",
        )
        if not project_dir:
            return
        name = self._simpledialog.askstring(
            "ju データから新規作成",
            "プロジェクト名:",
            initialvalue=Path(project_dir).name,
            parent=self._root,
        )
        if name is None:
            return
        language = self._simpledialog.askstring(
            "ju データから新規作成",
            "言語コード（例: ja）:",
            initialvalue="ja",
            parent=self._root,
        )
        if language is None:
            return
        self._run_async(
            "ju データから新規作成",
            lambda: self._controller.plan_new_project_from_ju(project_dir, ju_dir, name, language),
            on_success=self._confirm_ju_import,
        )

    def _confirm_ju_import(self, request: JuImportRequest) -> None:
        if self._destroyed or self._closing:
            return
        self._refresh_ui()
        plan = request.plan
        title = "ju データから新規作成" if request.is_new_project else "ju から取り込む"
        summary = _format_ju_plan_text(plan, is_new_project=request.is_new_project)

        if request.is_new_project and not plan.add:
            self._show_info(title, f"{summary}\n\n取り込める発話がないため、作成しません。")
            return
        if not request.is_new_project and not plan.has_changes:
            self._show_info(title, f"{summary}\n\n取り込む変更はありません。")
            return

        if request.is_new_project:
            question = f"{request.project_dir} に新しいプロジェクトを作成して取り込みますか？"
        else:
            question = "この内容でプロジェクトに取り込みますか？"
        if not self._ask_confirm(title, f"{summary}\n\n{question}", ok_label="取り込む"):
            self._append_log("[INFO] ju からの取り込みを取り消しました。")
            return

        self._run_async(
            title,
            lambda: self._controller.apply_ju_import(request),
            on_success=lambda project: self._show_info(
                f"{title}完了",
                f"取り込みが完了しました: 追加 {len(plan.add)} 件 / "
                f"更新 {len(plan.update)} 件\n発話数: {len(project.utterances)} 件",
            ),
        )

    def _ask_confirm(self, title: str, message: str, *, ok_label: str) -> bool:
        tk = self._tk
        ttk = self._ttk
        dialog = tk.Toplevel(self._root)
        dialog.title(title)
        dialog.transient(self._root)
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(0, weight=1)

        text = tk.Text(dialog, wrap=tk.WORD, width=72, height=16, padx=8, pady=8)
        text.insert("1.0", message)
        text.configure(state=tk.DISABLED)
        text.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 6))
        scroll = ttk.Scrollbar(dialog, orient=tk.VERTICAL, command=text.yview)
        scroll.grid(row=0, column=1, sticky="ns", pady=(10, 6))
        text.configure(yscrollcommand=scroll.set)

        answer = {"ok": False}

        def _ok() -> None:
            answer["ok"] = True
            dialog.destroy()

        buttons = ttk.Frame(dialog, padding=(10, 0, 10, 10))
        buttons.grid(row=1, column=0, columnspan=2, sticky="e")
        ttk.Button(buttons, text=ok_label, command=_ok).grid(row=0, column=0, padx=(0, 6))
        ttk.Button(buttons, text="キャンセル", command=dialog.destroy).grid(row=0, column=1)
        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.grab_set()
        self._root.wait_window(dialog)
        return answer["ok"]

    def _handle_toggle_record(self) -> None:
        if self._controller.is_busy:
            return
        if self._controller.is_recording:
            self._run_async("録音停止", self._controller.stop_recording)
        else:
            self._run_async("録音開始", self._controller.start_recording)

    def _handle_play(self) -> None:
        self._run_async("再生", self._controller.play_selected)

    def _handle_skip(self) -> None:
        self._run_async("スキップ", self._controller.skip_selected)

    def _handle_prev(self) -> None:
        try:
            self._controller.select_previous()
        except SeimonError as exc:
            self._show_error("前のセリフ", str(exc))

    def _handle_next_pending(self) -> None:
        try:
            nxt = self._controller.select_next_pending()
            if nxt is None:
                self._show_info("次の未録音", "未録音（pending）の発話はありません。")
        except SeimonError as exc:
            self._show_error("次の未録音", str(exc))

    def _handle_browse_dataset(self) -> None:
        selected = self._filedialog.askdirectory(
            parent=self._root,
            title="学習用データセットディレクトリを選択",
        )
        if selected:
            self._train_dataset_var.set(selected)

    def _handle_browse_config(self) -> None:
        selected = self._filedialog.askopenfilename(
            parent=self._root,
            title="train_config.json を選択",
            filetypes=[("JSON ファイル", "*.json"), ("すべてのファイル", "*.*")],
        )
        if selected:
            self._train_config_var.set(selected)

    def _handle_train(self) -> None:
        base_model = self._train_base_model_var.get().strip() or None
        preset_key = self._selected_preset_key()
        epochs_raw = self._train_epochs_var.get().strip()
        lr_raw = self._train_lr_var.get().strip()
        dataset_dir = self._train_dataset_var.get().strip() or None
        config_path = self._train_config_var.get().strip() or None

        epochs: int | None = None
        lr: float | None = None
        if preset_key == "manual":
            try:
                epochs = int(epochs_raw) if epochs_raw else None
            except ValueError:
                self._show_error(
                    "ローカル LoRA 学習", f"エポック数は整数で指定してください: {epochs_raw!r}"
                )
                return

            try:
                lr = float(lr_raw) if lr_raw else None
            except ValueError:
                self._show_error(
                    "ローカル LoRA 学習", f"学習率は数値で指定してください: {lr_raw!r}"
                )
                return

        export_gguf = bool(self._train_export_ggml_var.get())

        def _on_train_success(res: Any) -> None:
            if not hasattr(res, "merged_model_dir"):
                return
            lines = [
                "学習が完了しました:",
                f"ステップ数: {res.global_step} / 損失: {res.train_loss:.4f}",
                f"アダプタ: {res.lora_adapter_dir}",
                f"マージ済みモデル: {res.merged_model_dir}",
            ]
            if getattr(res, "gguf_model_path", None):
                lines.append(f"GGUF モデル: {res.gguf_model_path}")
            if getattr(res, "ggml_model_path", None):
                lines.append(f"GGML モデル: {res.ggml_model_path}")
            self._show_info("ローカル LoRA 学習完了", "\n".join(lines))

        self._run_async(
            "ローカル LoRA 学習",
            lambda: self._controller.run_training(
                dataset_dir=dataset_dir,
                config_path=config_path,
                base_model=base_model,
                epochs=epochs,
                learning_rate=lr,
                preset=preset_key,
                export_gguf=export_gguf,
            ),
            on_success=_on_train_success,
        )

    def _handle_convert_ggml(self) -> None:
        initial_model_dir: str | None = None
        if self._controller.project_dir is not None:
            candidate = self._controller.project_dir / "outputs" / "merged_model"
            if candidate.is_dir():
                initial_model_dir = str(candidate)
            else:
                initial_model_dir = str(self._controller.project_dir)

        ask_dir_kwargs: dict[str, Any] = {
            "parent": self._root,
            "title": "変換元の Hugging Face モデルフォルダを選択",
        }
        if initial_model_dir is not None:
            ask_dir_kwargs["initialdir"] = initial_model_dir

        model_dir = self._filedialog.askdirectory(**ask_dir_kwargs)
        if not model_dir:
            return

        model_path = Path(model_dir)
        default_dir = (
            str(self._controller.project_dir / "outputs")
            if self._controller.project_dir is not None
            and (self._controller.project_dir / "outputs").is_dir()
            else str(model_path.parent)
        )
        out_path = self._filedialog.asksaveasfilename(
            parent=self._root,
            title="出力する GGUF / GGML ファイル先を選択",
            initialdir=default_dir,
            initialfile="model.gguf",
            defaultextension=".gguf",
            filetypes=[
                ("GGUF モデル (Hex / transcribe.cpp)", "*.gguf"),
                ("GGML モデル (whisper.cpp)", "*.bin"),
                ("すべてのファイル", "*.*"),
            ],
        )
        if not out_path:
            return

        output_format = "ggml" if out_path.lower().endswith(".bin") else "gguf"
        self._run_async(
            "GGUF / GGML 変換",
            lambda: self._controller.run_conversion(
                model_dir=model_dir,
                out_path=out_path,
                output_format=output_format,
            ),
            on_success=lambda res: (
                self._show_info(
                    "モデル変換完了",
                    f"{res.output_format.upper()} モデルの変換が完了しました:\n"
                    f"出力先: {res.output_path}\n"
                    f"精度: {res.dtype} / テンソル数: {res.tensor_count}\n"
                    f"サイズ: {res.output_size_bytes / (1024 * 1024):.1f} MiB",
                )
                if hasattr(res, "output_path")
                else None
            ),
        )

    def _handle_browse_eval_model(self) -> None:
        selected = self._filedialog.askdirectory(
            parent=self._root,
            title="評価するモデルディレクトリを選択",
        )
        if selected:
            self._eval_model_var.set(selected)

    def _handle_browse_eval_dataset(self) -> None:
        selected = self._filedialog.askdirectory(
            parent=self._root,
            title="評価用データセットディレクトリを選択",
        )
        if selected:
            self._eval_dataset_var.set(selected)

    def _handle_eval(self) -> None:
        model_path = self._eval_model_var.get().strip() or None
        compare_enabled = self._eval_compare_base_var.get()
        compare_base = self._eval_base_model_var.get().strip() or None if compare_enabled else None
        dataset_dir = self._eval_dataset_var.get().strip() or None

        if compare_enabled and compare_base is None:
            self._show_error("CER 評価", "比較するベースモデル名またはパスを指定してください。")
            return

        self._run_async(
            "CER 評価",
            lambda: self._controller.run_evaluation(
                model=model_path,
                compare_base=compare_base,
                dataset_dir=dataset_dir,
            ),
            on_success=self._on_eval_success,
        )

    def _handle_copy_ai_report(self) -> None:
        if self._destroyed or self._closing:
            return
        report_text = self._controller.build_ai_consultation_report()
        self._root.clipboard_clear()
        self._root.clipboard_append(report_text)
        self._root.update_idletasks()
        self._append_log("[INFO] AI 相談用レポートをクリップボードにコピーしました。")
        self._show_info(
            "コピー完了",
            "AI 相談用レポートをクリップボードにコピーしました。\n"
            "そのまま ChatGPT / Claude / Gemini 等に貼り付けて質問できます。",
        )

    def _on_eval_success(self, result: Any) -> None:
        if self._destroyed:
            return
        if not hasattr(result, "report"):
            return

        report = result.report
        summary_lines = _format_eval_summary_lines(report)
        self._eval_summary_var.set("\n".join(summary_lines))

        for item_id in self._eval_tree.get_children():
            self._eval_tree.delete(item_id)
        for sample in report.samples:
            base_cer_str = f"{sample.base_cer:.4f}" if sample.base_cer is not None else "-"
            self._eval_tree.insert(
                "",
                self._tk.END,
                iid=sample.utterance_id,
                values=(
                    sample.utterance_id,
                    f"{sample.cer:.4f}",
                    base_cer_str,
                    sample.reference,
                    sample.hypothesis,
                ),
            )

        self._show_info(
            "CER 評価完了",
            "\n".join(summary_lines) + f"\n保存先: {result.report_path}",
        )

    def _on_close(self) -> None:
        if self._destroyed:
            return
        if self._controller.is_busy:
            if not self._closing:
                self._closing = True
                self._append_log("処理中のため終了を待っています...")
                self._refresh_ui()
                self._schedule_close_poll()
            return
        self._finalize_close()

    def _schedule_close_poll(self) -> None:
        if self._destroyed:
            return
        try:
            self._root.after(100, self._poll_close)
        except (self._tk.TclError, RuntimeError):
            pass

    def _poll_close(self) -> None:
        if self._destroyed:
            return
        if self._controller.is_busy:
            self._schedule_close_poll()
            return
        self._finalize_close()

    def _finalize_close(self) -> None:
        self._closing = True
        self._destroyed = True
        self._controller.cancel_recording_if_active()
        self._root.destroy()


def _set_app_user_model_id() -> None:
    """Show seimon's own icon in the Windows taskbar instead of pythonw.exe's."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(_APP_USER_MODEL_ID)


def _set_window_icon(root: Any) -> None:
    """Apply the icon to the root window and its dialogs (.ico is Windows only)."""
    if sys.platform == "win32":
        root.iconbitmap(default=str(_WINDOW_ICON_PATH))


def launch_gui(
    project_dir: Path | None = None,
    *,
    controller: GuiController | None = None,
) -> int:
    """Create the tkinter root window, launch SeimonApp, and enter mainloop."""
    try:
        import tkinter as tk
    except ImportError as exc:
        raise SeimonError(f"tkinter is not available in this Python environment: {exc}") from exc

    _set_app_user_model_id()
    try:
        root = tk.Tk()
        _set_window_icon(root)
    except tk.TclError as exc:
        raise SeimonError(f"Failed to initialize GUI display: {exc}") from exc

    SeimonApp(root, controller=controller, initial_project_dir=project_dir)
    root.mainloop()
    return 0
