"""Help > Licence: shows what this install is licensed as. Read-only."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from live_action_aov.licence import LICENCE_FILENAME, licence_dir, licence_status


class LicenceDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Licence")
        self.setMinimumWidth(520)
        st = licence_status()

        # First line of the message is the headline; any further line says
        # why a licence file was not used.
        head, _, note = st.message.partition("\n")
        title = QLabel(f"<b>{escape(head)}</b>")
        title.setWordWrap(True)
        message = QLabel(note)
        message.setWordWrap(True)
        message.setTextFormat(Qt.TextFormat.PlainText)
        message.setVisible(bool(note))

        form = QFormLayout()
        if st.holder:
            holder = QLabel(st.holder)
            holder.setTextFormat(Qt.TextFormat.PlainText)
            form.addRow("Licensed to:", holder)
        if st.kind == "commercial":
            form.addRow("Seats:", QLabel(str(st.seats) if st.seats else "Whole company / studio"))
            expires = QLabel(st.expires or "Never (perpetual)")
            expires.setTextFormat(Qt.TextFormat.PlainText)
            form.addRow("Expires:", expires)
        source = QLabel(str(st.source) if st.source else f"No {LICENCE_FILENAME} found")
        source.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        source.setWordWrap(True)
        source.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow("Licence file:", source)

        where = QLabel(
            f"Commercial licence holders: put {LICENCE_FILENAME} in this folder:<br>"
            f"{escape(str(licence_dir()))}<br><br>"
            "Licence terms: LICENSE and COMMERCIAL.md in the install folder. "
            "No account, no licence server: nothing is sent anywhere."
        )
        where.setWordWrap(True)
        where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        open_btn = QPushButton("Open licence folder")
        buttons.addButton(open_btn, QDialogButtonBox.ButtonRole.ActionRole)
        open_btn.clicked.connect(self._open_folder)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(title)
        lay.addWidget(message)
        lay.addSpacing(6)
        lay.addLayout(form)
        lay.addSpacing(6)
        lay.addWidget(where)
        lay.addWidget(buttons)

    def _open_folder(self) -> None:
        folder = licence_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
