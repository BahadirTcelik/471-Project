"""Dialog for adding a new element; the form is generated from the table schema."""

from __future__ import annotations

import math

from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                               QLabel, QLineEdit, QMessageBox, QScrollArea, QVBoxLayout, QWidget)

from loadflow.network import Network, NetworkError
from loadflow.schema import NODE_REFERENCES, REQUIRED, SCHEMA

from .table_models import CHOICES


class AddElementDialog(QDialog):
    def __init__(self, net: Network, table: str, parent=None):
        super().__init__(parent)
        self.net, self.table = net, table
        self.new_id: int | None = None
        self.setWindowTitle(f"Add {table}")
        self.fields: dict[str, QWidget] = {}

        form = QFormLayout()
        form.addRow(QLabel(f"<b>New {table}</b> — fields marked * are required."))
        form.addRow("id", QLabel(str(net.next_id(table))))
        bus_cols = NODE_REFERENCES.get(table, [])

        for col, (typ, default) in SCHEMA[table].items():
            if col == "id" or (table == "Node" and col == "bus_type"):
                continue
            if col in bus_cols:
                w = QComboBox(); w.addItems(net.bus_names())
                if col in ("to_node", "lv_node") and w.count() > 1:
                    w.setCurrentIndex(1)
            elif (table, col) in CHOICES:
                w = QComboBox(); w.addItems(CHOICES[(table, col)])
            elif typ is bool:
                w = QCheckBox(); w.setChecked(bool(default))
            else:
                w = QLineEdit()
                if default is REQUIRED:
                    w.setPlaceholderText("required")
                elif not (isinstance(default, float) and math.isnan(default)):
                    w.setText(str(default))
                else:
                    w.setPlaceholderText("optional")
            label = col + (" *" if default is REQUIRED else "")
            form.addRow(label, w)
            self.fields[col] = w

        inner = QWidget(); inner.setLayout(form)
        scroll = QScrollArea(); scroll.setWidget(inner); scroll.setWidgetResizable(True)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.try_accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self); lay.addWidget(scroll); lay.addWidget(buttons)
        self.resize(420, min(120 + 34 * len(self.fields), 720))

    def values(self) -> dict:
        out = {}
        for col, w in self.fields.items():
            if isinstance(w, QComboBox):
                out[col] = w.currentText()
            elif isinstance(w, QCheckBox):
                out[col] = w.isChecked()
            elif w.text().strip():
                out[col] = w.text().strip()
            # empty optional text field -> schema default
        return out

    def try_accept(self):
        try:
            self.new_id = self.net.add_element(self.table, **self.values())
        except NetworkError as e:
            QMessageBox.warning(self, "Cannot add element", str(e))
            return
        self.accept()
