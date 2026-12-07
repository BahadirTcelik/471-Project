"""Qt table models: an editable view of a Network table and a read-only view of a result DataFrame."""

from __future__ import annotations

import math
from typing import Callable

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QStyledItemDelegate

from loadflow.network import Network, NetworkError
from loadflow.schema import NODE_REFERENCES, SCHEMA

# Columns the user may not edit directly
READ_ONLY = {("Node", "bus_type"), ("Network", "schema_version")}
CHOICES = {("Transformer", "tap_side"): ["hv", "lv"],
           ("Transformer", "tap_changer_type"): ["ratio"]}

RED = QColor(255, 205, 205)
YELLOW = QColor(255, 240, 190)
GREY = QColor(225, 225, 225)


def fmt(value, digits: int = 6, clip_zero: bool = True) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if clip_zero and abs(value) < 1e-8:        # numerical noise such as -1.2e-9 MW is shown as 0
            return "0"
        return f"{value:.{digits}g}"
    return str(value)


class NetworkTableModel(QAbstractTableModel):
    """Editable view of one input table. Every change goes through Network.update_element,
    so invalid values are rejected with a message instead of corrupting the case."""

    edited = Signal()
    error = Signal(str)

    def __init__(self, get_network: Callable[[], Network | None], table: str):
        super().__init__()
        self._get = get_network
        self.table = table
        self.columns = list(SCHEMA[table])

    # ---- helpers
    def df(self) -> pd.DataFrame | None:
        net = self._get()
        return None if net is None else net.tables[self.table]

    def refresh(self):
        self.beginResetModel()
        self.endResetModel()

    def element_id(self, row: int) -> int:
        return 0 if self.table == "Network" else int(self.df()["id"].iat[row])

    def _type(self, col: int):
        return SCHEMA[self.table][self.columns[col]][0]

    def _editable(self, col: int) -> bool:
        name = self.columns[col]
        return name != "id" and (self.table, name) not in READ_ONLY

    # ---- Qt interface
    def rowCount(self, parent=QModelIndex()):
        df = self.df()
        return 0 if df is None or parent.isValid() else len(df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        return self.columns[section] if orientation == Qt.Horizontal else str(section)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        col = self.columns[index.column()]
        value = self.df()[col].iat[index.row()]
        typ = self._type(index.column())
        if hasattr(value, "item"):
            value = value.item()
        if typ is bool:
            if role == Qt.CheckStateRole:
                return Qt.Checked if value else Qt.Unchecked
            return None
        if role == Qt.DisplayRole:
            return fmt(value, 10)
        if role == Qt.EditRole:
            return fmt(value, 15)
        if role == Qt.TextAlignmentRole and typ in (int, float):
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if role == Qt.BackgroundRole and not self._editable(index.column()):
            return GREY
        if role == Qt.BackgroundRole and self.table == "Node" and col == "bus_type":
            return GREY
        return None

    def flags(self, index):
        f = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if not self._editable(index.column()):
            return f
        if self._type(index.column()) is bool:
            return f | Qt.ItemIsUserCheckable
        return f | Qt.ItemIsEditable

    def setData(self, index, value, role=Qt.EditRole):
        if not index.isValid():
            return False
        col = self.columns[index.column()]
        if self._type(index.column()) is bool:
            if role != Qt.CheckStateRole:
                return False
            value = value in (Qt.Checked, Qt.Checked.value, 2)
        elif role != Qt.EditRole:
            return False
        try:
            self._get().update_element(self.table, self.element_id(index.row()), **{col: value})
        except NetworkError as e:
            self.error.emit(str(e))
            return False
        self.edited.emit()
        return True


class ChoiceDelegate(QStyledItemDelegate):
    """Drop-down editor, used for bus-name columns and fixed choices such as tap_side."""

    def __init__(self, get_choices: Callable[[], list[str]], parent=None):
        super().__init__(parent)
        self._choices = get_choices

    def createEditor(self, parent, option, index):
        box = QComboBox(parent)
        box.addItems(self._choices())
        return box

    def setEditorData(self, editor, index):
        editor.setCurrentText(index.data(Qt.EditRole))

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText(), Qt.EditRole)


def delegates_for(table: str, get_network, parent) -> dict[int, QStyledItemDelegate]:
    """Column index -> delegate for the given input table."""
    cols = list(SCHEMA[table])
    out = {}
    for c in NODE_REFERENCES.get(table, []):
        out[cols.index(c)] = ChoiceDelegate(lambda: get_network().bus_names(), parent)
    for (t, c), choices in CHOICES.items():
        if t == table:
            out[cols.index(c)] = ChoiceDelegate(lambda ch=choices: ch, parent)
    return out


class DataFrameModel(QAbstractTableModel):
    """Read-only view of a result table, with optional row highlighting."""

    def __init__(self, df: pd.DataFrame | None = None,
                 highlight: Callable[[pd.Series], QColor | None] | None = None, digits: int = 6,
                 clip_zero: bool = True):
        super().__init__()
        self._clip_zero = clip_zero
        self._df = df if df is not None else pd.DataFrame()
        self._highlight = highlight
        self._digits = digits
        self._colors: list = []
        self._recolor()

    def set_frame(self, df: pd.DataFrame, highlight=None):
        self.beginResetModel()
        self._df = df
        if highlight is not None:
            self._highlight = highlight
        self._recolor()
        self.endResetModel()

    def frame(self) -> pd.DataFrame:
        return self._df

    def _recolor(self):
        if self._highlight is None:
            self._colors = [None] * len(self._df)
        else:
            self._colors = [self._highlight(r) for _, r in self._df.iterrows()]

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._df.columns)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        return str(self._df.columns[section]) if orientation == Qt.Horizontal else str(section)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        value = self._df.iat[index.row(), index.column()]
        if hasattr(value, "item"):
            value = value.item()
        if role == Qt.DisplayRole:
            return fmt(value, self._digits, self._clip_zero)
        if role == Qt.TextAlignmentRole and isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(Qt.AlignRight | Qt.AlignVCenter)
        if role == Qt.BackgroundRole:
            return self._colors[index.row()]
        return None
