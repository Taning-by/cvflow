"""启动时自动运行：设置、设置对话框，以及"是不是第一个打开的 CVFlow"。

设置存在本机（QSettings），不写进方案文件：方案拷到别的电脑上不该一打开就去连 PLC。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QDir, QLockFile, QSettings, QStandardPaths
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout,
                               QLineEdit, QPushButton)

from .comm_dialogs import _BaseDialog
from .i18n import tr

log = logging.getLogger("cvflow.ui")


@dataclass
class AutoStart:
    enabled: bool = False
    solution: str = ""
    continuous: bool = False
    flow: str = ""               # 连续运行哪条流程
    interval: float = 0.5        # 连续运行的间隔（秒）

    @classmethod
    def load(cls) -> "AutoStart":
        s = QSettings()
        return cls(enabled=s.value("autostart/enabled", False, type=bool),
                   solution=str(s.value("autostart/solution", "") or ""),
                   continuous=s.value("autostart/continuous", False, type=bool),
                   flow=str(s.value("autostart/flow", "") or ""),
                   interval=s.value("autostart/interval", 0.5, type=float))

    def save(self) -> None:
        s = QSettings()
        for key in ("enabled", "solution", "continuous", "flow", "interval"):
            s.setValue(f"autostart/{key}", getattr(self, key))
        s.sync()                 # 马上写盘：生产电脑可能直接断电关机

    def matches(self, path: str | Path | None) -> bool:
        """打开的方案是不是设置的那一个。"""
        if not path or not self.solution:
            return False
        try:
            return Path(path).samefile(self.solution)
        except OSError:
            return False


def flow_names(path: str) -> list[str]:
    """方案文件里的流程名。不是方案文件时抛 ValueError，读不了时抛 OSError。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    flows = data.get("flows") if isinstance(data, dict) else None
    if not isinstance(flows, list):
        raise ValueError("不是 CVFlow 方案文件")
    return [str(f.get("name", "")) for f in flows if isinstance(f, dict)]


def claim_first_instance(folder: str | None = None) -> tuple[QLockFile | None, bool]:
    """占住"第一个打开的 CVFlow"，返回 (锁, 是不是第一个)。锁要一直留着，进程没了就自动失效。

    两个 CVFlow 都自动运行会抢相机和端口。锁文件建不了（没有写权限之类）时当作第一个：
    宁可少一道保护，也不能让生产电脑开机后不运行。
    """
    folder = folder or QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation)
    QDir().mkpath(folder)
    lock = QLockFile(str(Path(folder) / "cvflow.lock"))
    lock.setStaleLockTime(0)     # 开着多久都算数，不按时间判过期
    if lock.tryLock(0):
        return lock, True
    if lock.error() == QLockFile.LockFailedError:
        return None, False
    log.warning("建不了锁文件 %s，无法判断是不是已经有一个 CVFlow 在运行", lock.fileName())
    return None, True


class AutoStartDialog(_BaseDialog):
    """流程 → 启动时自动运行…"""

    def __init__(self, parent, cfg: AutoStart, current_solution: str = "") -> None:
        super().__init__(parent, "启动时自动运行")
        form = QFormLayout(self.body)
        self.enabled = QCheckBox("启用")
        self.enabled.setChecked(cfg.enabled)
        form.addRow("", self.enabled)

        self.solution = QLineEdit(cfg.solution or current_solution)
        self.btn_browse = QPushButton("浏览…")
        self.btn_browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.solution, 1)
        row.addWidget(self.btn_browse)
        form.addRow("方案", row)

        self.continuous = QCheckBox("连续运行")
        self.continuous.setChecked(cfg.continuous)
        form.addRow("", self.continuous)
        self.flow = QComboBox()
        form.addRow("流程", self.flow)
        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.01, 3600)
        self.interval.setDecimals(2)
        self.interval.setSuffix(" s")
        self.interval.setValue(cfg.interval)
        form.addRow("间隔", self.interval)

        self._fill_flows()
        if cfg.flow:
            self.flow.setCurrentIndex(self.flow.findText(cfg.flow))   # 流程已经不在了就空着，让人重新选
        self.solution.textChanged.connect(self._fill_flows)
        self.enabled.toggled.connect(self._sync)
        self.continuous.toggled.connect(self._sync)
        self._sync()

    def _path(self) -> str:
        return self.solution.text().strip().strip('"')

    def _browse(self) -> None:
        start = self._path()
        path, _ = QFileDialog.getOpenFileName(self, tr("Open solution"), str(Path(start).parent) if start else "",
                                              tr("CVFlow solution (*.json)"))
        if path:
            self.solution.setText(path)

    def _fill_flows(self) -> None:
        keep = self.flow.currentText()
        try:
            names = flow_names(self._path())
        except (OSError, ValueError):
            names = []
        self.flow.clear()
        self.flow.addItems(names)
        if keep in names:
            self.flow.setCurrentText(keep)

    def _sync(self) -> None:
        on = self.enabled.isChecked()
        for w in (self.solution, self.btn_browse, self.continuous):
            w.setEnabled(on)
        for w in (self.flow, self.interval):
            w.setEnabled(on and self.continuous.isChecked())

    def validate(self) -> str:
        if not self.enabled.isChecked():
            return ""
        if not self._path():
            return "请选择方案文件。"
        try:
            flow_names(self._path())
        except FileNotFoundError:
            return "找不到这个方案文件。"
        except OSError as e:
            return f"方案文件读不了：{e.strerror or e}"
        except ValueError as e:
            return f"方案文件有问题：{e}"
        if self.continuous.isChecked() and not self.flow.currentText():
            return "请选择要连续运行的流程。"
        return ""

    def config(self) -> AutoStart:
        path = self._path()
        return AutoStart(self.enabled.isChecked(), str(Path(path).resolve()) if path else "",
                         self.continuous.isChecked(), self.flow.currentText(), self.interval.value())

    def accept(self) -> None:
        self.config().save()
        super().accept()
