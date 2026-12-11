"""The SayScript window."""
import os
import sys
import time
from dataclasses import dataclass, field

from PySide6.QtCore import QSettings, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMenu,
                               QMessageBox, QProgressBar, QPushButton, QRadioButton, QSpinBox, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from . import __version__, engine, media, models, paths, subtitles, theme

ORG = "SayScript"
STATE_MARK = {"queued": "•", "working": "▶", "done": "✓", "failed": "✗", "cancelled": "–"}


def clock(seconds):
    seconds = int(round(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"


@dataclass
class Job:
    path: str
    duration: float = 0.0
    tracks: list = field(default_factory=list)
    track: int = 0
    state: str = "queued"
    error: str = ""
    language: str = ""
    cues: list = field(default_factory=list)
    seconds_taken: float = 0.0
    saved: list = field(default_factory=list)


# ---------------------------------------------------------------- background jobs
class Downloader(QThread):
    progress = Signal(object, object)
    ok = Signal()
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, key):
        super().__init__()
        self.key, self._cancel = key, False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            models.download(self.key, progress=lambda d, t, n: self.progress.emit(d, t), cancelled=lambda: self._cancel)
            self.ok.emit()
        except media.Cancelled:
            self.stopped.emit()
        except Exception as e:
            self.failed.emit(f"The download did not finish: {e}\nCheck your internet connection and press Start again: "
                             "it continues where it stopped.")


class TranscribeWorker(QThread):
    status = Signal(int, str)
    progress = Signal(int, float)
    cues = Signal(int, object)
    done = Signal(int, object)
    failed = Signal(int, str)
    cancelled_job = Signal(int)
    fatal = Signal(str)

    def __init__(self, work):
        super().__init__()
        self.work, self._cancel = work, False          # work = [(index, path, Options), ...]

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            first = self.work[0][2]
            self.status.emit(self.work[0][0], "Loading the speech model...")
            model = engine.load_model(first.model, use_gpu=first.use_gpu)
        except Exception as e:
            self.fatal.emit(f"Could not load the speech model: {e}")
            return
        for index, path, opts in self.work:
            if self._cancel:
                self.cancelled_job.emit(index)
                continue
            try:
                res = engine.transcribe_file(
                    model, path, opts, progress=lambda f, i=index: self.progress.emit(i, f),
                    status=lambda t, i=index: self.status.emit(i, t), cancelled=lambda: self._cancel,
                    on_cues=lambda c, i=index: self.cues.emit(i, c))
                self.done.emit(index, res)
            except media.Cancelled:
                self.cancelled_job.emit(index)
            except media.MediaError as e:
                self.failed.emit(index, str(e))
            except Exception as e:                      # never let one bad file stop the others
                self.failed.emit(index, f"Something went wrong: {e}")


# ---------------------------------------------------------------- the window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"SayScript {__version__}")
        self.resize(1180, 760)
        self.setAcceptDrops(True)
        self.settings = QSettings(ORG, ORG)
        self.jobs = []
        self.current = None
        self.worker = None
        self.downloader = None
        self.started_at = 0.0
        self._filling = False

        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)

        # ---- left: files + options
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left_box = QWidget()
        left_box.setLayout(left)
        left_box.setFixedWidth(410)                      # the subtitle table gets all the spare room
        outer.addWidget(left_box)
        left.addWidget(QLabel("<b>1. Audio or video files</b>"))
        self.files = QListWidget()
        self.files.setSelectionMode(QAbstractItemView.SingleSelection)
        self.files.setMinimumWidth(330)
        self.files.setContextMenuPolicy(Qt.CustomContextMenu)
        self.files.customContextMenuRequested.connect(self.file_menu)
        self.files.currentRowChanged.connect(self.select_job)
        left.addWidget(self.files, 1)
        row = QHBoxLayout()
        self.add_btn = QPushButton("Add files...")
        self.add_btn.clicked.connect(self.add_dialog)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self.remove_selected)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear_files)
        for b in (self.add_btn, self.remove_btn, self.clear_btn):
            row.addWidget(b)
        left.addLayout(row)

        left.addWidget(QLabel("<b>2. Options</b>"))
        box = QGroupBox()
        form = QVBoxLayout(box)
        self.model = QComboBox()
        for m in models.MODELS:
            self.model.addItem(m.label, m.key)
        self.model.setToolTip("Bigger models are more accurate but slower. They are downloaded once.")
        self.model_note = QLabel()
        self.model_note.setWordWrap(True)
        self.model_note.setStyleSheet("color: gray;")
        self.lang = QComboBox()
        for code, name in engine.LANGUAGES:
            self.lang.addItem(name, code)
        self.lang.setToolTip("Leave on 'Detect automatically' unless the model guesses the wrong language.")
        self.task = QComboBox()
        self.task.addItem("Write down what is said", "transcribe")
        self.task.addItem("Translate the speech into English", "translate")
        self.track = QComboBox()
        self.track.setToolTip("Some videos have several audio tracks (for example different languages).")
        self.track.currentIndexChanged.connect(self.track_changed)
        self.track_row = self._labeled("Audio track", self.track)
        for text, widget in (("Speech model", self.model), (None, self.model_note), ("Spoken language", self.lang),
                             ("What to produce", self.task)):
            form.addWidget(self._labeled(text, widget) if text else widget)
        form.addWidget(self.track_row)
        self.vad = QCheckBox("Skip silence and noise (fewer made-up words)")
        self.vad.setChecked(True)
        form.addWidget(self.vad)
        line_row = QHBoxLayout()
        line_row.addWidget(QLabel("Subtitle lines"))
        self.lines = QComboBox()
        self.lines.addItem("2 lines", 2)
        self.lines.addItem("1 line", 1)
        self.chars = QSpinBox()
        self.chars.setRange(20, 80)
        self.chars.setValue(42)
        self.chars.setSuffix(" characters wide")
        line_row.addWidget(self.lines)
        line_row.addWidget(self.chars)
        form.addLayout(line_row)
        self.gpu = QCheckBox("Use my NVIDIA graphics card (faster; needs CUDA)")
        self.gpu.setVisible(engine.gpu_available())
        form.addWidget(self.gpu)
        left.addWidget(box)
        self.model.currentIndexChanged.connect(self.model_changed)

        left.addWidget(QLabel("<b>3. Save as</b>"))
        sbox = QGroupBox()
        sform = QVBoxLayout(sbox)
        fmt_row = QHBoxLayout()
        self.fmt = {}
        for key, text, tip in (("srt", "SRT subtitles", "Works in almost every video player"),
                               ("vtt", "VTT subtitles", "For web pages and some players"),
                               ("txt", "Text transcript", "Plain readable text")):
            cb = QCheckBox(text)
            cb.setToolTip(tip)
            self.fmt[key] = cb
            fmt_row.addWidget(cb)
        self.fmt["srt"].setChecked(True)
        sform.addLayout(fmt_row)
        self.stamps = QCheckBox("Put times in the text transcript")
        sform.addWidget(self.stamps)
        self.where_same = QRadioButton("Next to each original file")
        self.where_same.setChecked(True)
        self.where_dir = QRadioButton("In a folder I choose")
        self.pick_dir = QPushButton("Choose folder...")
        self.pick_dir.clicked.connect(self.choose_folder)
        self.out_dir = ""
        dir_row = QHBoxLayout()
        dir_row.addWidget(self.where_dir)
        dir_row.addWidget(self.pick_dir)
        sform.addWidget(self.where_same)
        sform.addLayout(dir_row)
        self.autosave = QCheckBox("Save automatically when a file is finished")
        self.autosave.setChecked(True)
        sform.addWidget(self.autosave)
        left.addWidget(sbox)

        self.go = QPushButton("Start")
        self.go.setStyleSheet("font-size:16px;padding:8px;font-weight:bold;")
        self.go.clicked.connect(self.start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setVisible(False)
        self.stop_btn.clicked.connect(self.stop)
        left.addWidget(self.go)
        left.addWidget(self.stop_btn)

        # ---- right: the subtitles
        right = QVBoxLayout()
        outer.addLayout(right, 1)
        self.header = QLabel("<b>Subtitles</b>")
        self.header.setTextFormat(Qt.RichText)
        right.addWidget(self.header)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["From", "To", "Text (double-click to fix a mistake)"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setWordWrap(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.table_menu)
        self.table.itemChanged.connect(self.cell_edited)
        self.empty = QLabel("Drop audio or video files here,\nor press \"Add files...\".\n\n"
                            "Then press Start. The words appear here as they are recognised,\n"
                            "and you can fix any mistakes before saving.")
        self.empty.setAlignment(Qt.AlignCenter)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.table)
        right.addWidget(self.stack, 1)
        btns = QHBoxLayout()
        self.save_btn = QPushButton("Save files now")
        self.save_btn.setToolTip("Writes the chosen formats (existing files are never overwritten: a number is added)")
        self.save_btn.clicked.connect(self.save_current)
        self.copy_btn = QPushButton("Copy all text")
        self.copy_btn.clicked.connect(self.copy_text)
        self.show_btn = QPushButton("Show saved file")
        self.show_btn.clicked.connect(self.show_saved)
        btns.addStretch()
        for b in (self.copy_btn, self.show_btn, self.save_btn):
            btns.addWidget(b)
        right.addLayout(btns)

        # ---- status bar
        self.status = QLabel("Ready.")
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setMaximumWidth(260)
        self.bar.setVisible(False)
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.bar)

        # ---- menus
        m = self.menuBar().addMenu("&File")
        for text, key, fn in (("Add files...", QKeySequence.Open, self.add_dialog), ("Quit", QKeySequence.Quit, self.close)):
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(fn)
            m.addAction(a)
        theme.add_menu(self, self.settings)
        hm = self.menuBar().addMenu("&Help")
        for text, fn in (("Tips for better results", self.tips), ("Open the models folder", self.open_models),
                         ("About", self.about)):
            a = QAction(text, self)
            a.triggered.connect(fn)
            hm.addAction(a)

        self.load_settings()
        self.model_changed()
        self.update_buttons()

    # ---- small helpers
    @staticmethod
    def _labeled(text, widget):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        if text:
            lab = QLabel(text)
            lab.setMinimumWidth(100)
            h.addWidget(lab)
        h.addWidget(widget, 1)
        return w

    def load_settings(self):
        s = self.settings

        def pick(combo, key, default):
            i = combo.findData(s.value(key, default))
            combo.setCurrentIndex(i if i >= 0 else 0)
        pick(self.model, "model", "small")
        pick(self.lang, "language", None)
        pick(self.task, "task", "transcribe")
        self.vad.setChecked(s.value("vad", "true") == "true")
        self.chars.setValue(int(s.value("chars", 42)))
        i = self.lines.findData(int(s.value("lines", 2)))
        self.lines.setCurrentIndex(max(0, i))
        for k, cb in self.fmt.items():
            cb.setChecked(s.value("fmt_" + k, "true" if k == "srt" else "false") == "true")
        self.stamps.setChecked(s.value("stamps", "false") == "true")
        self.autosave.setChecked(s.value("autosave", "true") == "true")
        self.gpu.setChecked(s.value("gpu", "false") == "true")
        self.out_dir = str(s.value("out_dir", ""))
        if self.out_dir and os.path.isdir(self.out_dir) and s.value("where", "same") == "dir":
            self.where_dir.setChecked(True)
        self.pick_dir.setText(self.out_dir and f"Folder: {os.path.basename(self.out_dir)}" or "Choose folder...")

    def save_settings(self):
        s = self.settings
        s.setValue("model", self.model.currentData())
        s.setValue("language", self.lang.currentData())
        s.setValue("task", self.task.currentData())
        s.setValue("vad", "true" if self.vad.isChecked() else "false")
        s.setValue("chars", self.chars.value())
        s.setValue("lines", self.lines.currentData())
        for k, cb in self.fmt.items():
            s.setValue("fmt_" + k, "true" if cb.isChecked() else "false")
        s.setValue("stamps", "true" if self.stamps.isChecked() else "false")
        s.setValue("autosave", "true" if self.autosave.isChecked() else "false")
        s.setValue("gpu", "true" if self.gpu.isChecked() else "false")
        s.setValue("out_dir", self.out_dir)
        s.setValue("where", "dir" if self.where_dir.isChecked() else "same")

    def model_changed(self, *_):
        info = models.BY_KEY[self.model.currentData()]
        for i in range(self.model.count()):
            m = models.MODELS[i]
            ready = models.model_ready(m.key)
            self.model.setItemText(i, f"{m.label}  ·  " + ("ready" if ready else f"{m.size_mb} MB download"))
        ready = models.model_ready(info.key)
        self.model_note.setText(f"{info.speed}." + ("" if ready else f" Downloaded once ({info.size_mb} MB), then works offline."))
        item = self.task.model().item(1)                # translating is not possible with every model
        item.setEnabled(info.translates)
        if not info.translates and self.task.currentData() == "translate":
            self.task.setCurrentIndex(0)

    def update_buttons(self):
        busy = self.worker is not None or self.downloader is not None
        has_job = self.current is not None and 0 <= self.current < len(self.jobs)
        job = self.jobs[self.current] if has_job else None
        self.go.setEnabled(not busy and any(j.state != "done" for j in self.jobs))
        self.go.setText("Start" if not any(j.state == "done" for j in self.jobs) else "Start (skips finished files)")
        self.stop_btn.setVisible(busy)
        for w in (self.add_btn, self.remove_btn, self.clear_btn, self.model, self.lang, self.task, self.vad, self.lines,
                  self.chars, self.gpu):
            w.setEnabled(not busy)
        self.save_btn.setEnabled(bool(job and job.cues) and not (busy and job.state == "working"))
        self.copy_btn.setEnabled(bool(job and job.cues))
        self.show_btn.setEnabled(bool(job and job.saved))
        self.track_row.setVisible(bool(job and len(job.tracks) > 1))
        if not busy:
            self.model_changed()

    # ---- file list
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def add_dialog(self):
        pattern = " ".join("*" + x for x in sorted(media.MEDIA_EXTS))
        paths_, _ = QFileDialog.getOpenFileNames(self, "Choose audio or video files", self.settings.value("last_dir", str(os.path.expanduser("~"))),
                                                 f"Audio and video ({pattern});;All files (*)")
        if paths_:
            self.settings.setValue("last_dir", os.path.dirname(paths_[0]))
            self.add_paths(paths_)

    def add_paths(self, found):
        files = []
        for p in found:
            if os.path.isdir(p):
                for folder, _dirs, names in os.walk(p):
                    files += [os.path.join(folder, n) for n in sorted(names) if media.is_media(n)]
            else:
                files.append(p)
        have = {j.path for j in self.jobs}
        problems = []
        for p in files:
            if p in have:
                continue
            try:
                info = media.probe(p)
            except media.MediaError as e:
                problems.append(f"{os.path.basename(p)}: {e}")
                continue
            if not info.audio_tracks:
                problems.append(f"{os.path.basename(p)}: this file has no audio track.")
                continue
            job = Job(p, info.duration, info.audio_tracks)
            self.jobs.append(job)
            self.files.addItem(QListWidgetItem())
            self.refresh_item(len(self.jobs) - 1)
            have.add(p)
        if problems:
            QMessageBox.warning(self, "Some files were skipped", "\n".join(problems[:12]))
        if self.jobs and self.files.currentRow() < 0:
            self.files.setCurrentRow(0)
        self.update_buttons()

    def refresh_item(self, i):
        job = self.jobs[i]
        text = f"{STATE_MARK[job.state]}  {os.path.basename(job.path)}"
        if job.duration:
            text += f"   ({clock(job.duration)})"
        item = self.files.item(i)
        item.setText(text)
        item.setToolTip(job.path + (f"\n{job.error}" if job.error else ""))

    def remove_selected(self):
        i = self.files.currentRow()
        if i >= 0 and self.worker is None:
            self.files.takeItem(i)
            del self.jobs[i]
            self.current = None
            self.select_job(self.files.currentRow())
            self.update_buttons()

    def clear_files(self):
        if self.worker is None:
            self.files.clear()
            self.jobs.clear()
            self.current = None
            self.select_job(-1)
            self.update_buttons()

    def file_menu(self, pos):
        i = self.files.indexAt(pos).row()
        if i < 0 or self.worker is not None:
            return
        menu = QMenu(self)
        menu.addAction("Transcribe again", lambda: self.requeue(i))
        menu.addAction("Remove from list", lambda: (self.files.setCurrentRow(i), self.remove_selected()))
        menu.exec(self.files.viewport().mapToGlobal(pos))

    def requeue(self, i):
        self.jobs[i].state, self.jobs[i].error = "queued", ""
        self.refresh_item(i)
        self.update_buttons()

    def select_job(self, row):
        self.current = row if 0 <= row < len(self.jobs) else None
        self.track.blockSignals(True)
        self.track.clear()
        if self.current is not None:
            job = self.jobs[self.current]
            for label in job.tracks:
                self.track.addItem(label)
            self.track.setCurrentIndex(job.track)
        self.track.blockSignals(False)
        self.fill_table()
        self.update_buttons()

    def track_changed(self, i):
        if self.current is not None and i >= 0 and self.worker is None:
            self.jobs[self.current].track = i
            self.requeue(self.current)

    # ---- the subtitle table
    def fill_table(self):
        self._filling = True
        self.table.setRowCount(0)
        if self.current is None:
            self.header.setText("<b>Subtitles</b>")
            self.stack.setCurrentIndex(0)
            self._filling = False
            return
        job = self.jobs[self.current]
        self.stack.setCurrentIndex(1)
        for cue in job.cues:
            self.append_row(cue)
        self.table.resizeRowsToContents()
        self.update_header(job)
        self._filling = False

    def append_row(self, cue):
        r = self.table.rowCount()
        self.table.insertRow(r)
        for col, text in ((0, subtitles.timestamp(cue.start, ".")), (1, subtitles.timestamp(cue.end, ".")), (2, cue.text)):
            it = QTableWidgetItem(text)
            if col < 2:
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(r, col, it)

    def update_header(self, job):
        name = os.path.basename(job.path)
        bits = []
        if job.state == "done":
            bits.append(f"{len(job.cues)} subtitles")
            if job.language:
                bits.append(f"language: {job.language}")
            if job.seconds_taken and job.duration:
                bits.append(f"took {clock(job.seconds_taken)} ({job.duration / job.seconds_taken:.1f}x real time)")
        elif job.state == "working":
            bits.append("working...")
        elif job.state == "failed":
            bits.append("<span style='color:#d33'>could not be transcribed</span>")
        elif job.state == "cancelled":
            bits.append("stopped")
        else:
            bits.append("waiting")
        self.header.setText(f"<b>{name}</b>  <span style='color:gray'>{' · '.join(bits)}</span>")
        if job.state == "failed" and not job.cues:
            self.stack.setCurrentIndex(0)
            self.empty.setText(job.error)
        elif self.stack.currentIndex() == 0 and (job.cues or job.state == "working"):
            self.stack.setCurrentIndex(1)
        elif not job.cues and job.state in ("queued", "cancelled"):
            self.stack.setCurrentIndex(0)
            self.empty.setText("Press Start to transcribe this file.")

    def cell_edited(self, item):
        if self._filling or item.column() != 2 or self.current is None:
            return
        cues = self.jobs[self.current].cues
        if 0 <= item.row() < len(cues):
            cues[item.row()].text = item.text().strip()
            self.table.resizeRowToContents(item.row())

    def table_menu(self, pos):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows or self.current is None or (self.worker is not None and self.jobs[self.current].state == "working"):
            return
        menu = QMenu(self)
        menu.addAction("Delete subtitle" + ("s" if len(rows) > 1 else ""), lambda: self.delete_rows(rows))
        if len(rows) == 1 and rows[0] + 1 < len(self.jobs[self.current].cues):
            menu.addAction("Join with the next subtitle", lambda: self.join_next(rows[0]))
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def delete_rows(self, rows):
        cues = self.jobs[self.current].cues
        for r in reversed(rows):
            if 0 <= r < len(cues):
                del cues[r]
        self.fill_table()
        self.update_buttons()

    def join_next(self, r):
        cues = self.jobs[self.current].cues
        a, b = cues[r], cues.pop(r + 1)
        a.end = b.end
        a.text = subtitles.wrap_lines(a.text.replace("\n", " ") + " " + b.text.replace("\n", " "),
                                      self.chars.value(), self.lines.currentData())
        self.fill_table()

    # ---- saving
    def chosen_formats(self):
        return [k for k, cb in self.fmt.items() if cb.isChecked()]

    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Where should the subtitle files go?", self.out_dir or os.path.expanduser("~"))
        if d:
            self.out_dir = d
            self.where_dir.setChecked(True)
            self.pick_dir.setText(f"Folder: {os.path.basename(d)}")

    def target_folder(self):
        return self.out_dir if (self.where_dir.isChecked() and self.out_dir) else None

    def write_files(self, job, quiet=False):
        formats = self.chosen_formats()
        if not formats:
            if not quiet:
                QMessageBox.information(self, "Nothing to save", "Tick at least one format under \"3. Save as\".")
            return
        try:
            written = engine.save(job.cues, job.path, job.language, formats, folder=self.target_folder(),
                                  timestamps=self.stamps.isChecked())
        except OSError as e:
            QMessageBox.warning(self, "Could not save", f"{e}\n\nTry \"In a folder I choose\" under \"3. Save as\".")
            return
        job.saved = written
        self.status.setText("Saved: " + ", ".join(os.path.basename(p) for p in written))
        self.update_buttons()

    def save_current(self):
        if self.current is not None and self.jobs[self.current].cues:
            self.write_files(self.jobs[self.current])

    def copy_text(self):
        if self.current is not None:
            QApplication.clipboard().setText(subtitles.to_txt(self.jobs[self.current].cues, timestamps=self.stamps.isChecked()))
            self.status.setText("Text copied.")

    def show_saved(self):
        if self.current is not None and self.jobs[self.current].saved:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(self.jobs[self.current].saved[0])))

    # ---- running
    def start(self):
        if not any(j.state != "done" for j in self.jobs):
            return
        self.save_settings()
        key = self.model.currentData()
        if not models.model_ready(key):
            info = models.BY_KEY[key]
            ask = QMessageBox.question(
                self, "Download the speech model",
                f"SayScript needs the \"{info.key}\" speech model: about {info.size_mb} MB, downloaded once.\n"
                "After that it works without internet.\n\nDownload it now?")
            if ask == QMessageBox.Yes:
                self.begin_download(key)
            return
        self.begin_work()

    def begin_download(self, key):
        self.downloader = Downloader(key)
        self.downloader.progress.connect(self.on_download_progress)
        self.downloader.ok.connect(self.on_download_ok)
        self.downloader.failed.connect(self.on_download_failed)
        self.downloader.stopped.connect(lambda: self.end_download("Download stopped. Press Start to continue it later."))
        self.bar.setVisible(True)
        self.bar.setValue(0)
        self.status.setText("Downloading the speech model...")
        self.downloader.start()
        self.update_buttons()

    def on_download_progress(self, done, total):
        self.bar.setValue(int(1000 * done / total) if total else 0)
        self.status.setText(f"Downloading the speech model: {done / 1e6:,.0f} of {total / 1e6:,.0f} MB")

    def on_download_ok(self):
        self.end_download("Model downloaded.")
        QTimer.singleShot(0, self.begin_work)

    def on_download_failed(self, message):
        self.end_download("Download failed.")
        QMessageBox.warning(self, "Download failed", message)

    def end_download(self, text):
        if self.downloader:
            self.downloader.wait(3000)
        self.downloader = None
        self.bar.setVisible(False)
        self.status.setText(text)
        self.update_buttons()

    def begin_work(self):
        work = []
        for i, job in enumerate(self.jobs):
            if job.state == "done":
                continue
            opts = engine.Options(model=self.model.currentData(), language=self.lang.currentData(),
                                  task=self.task.currentData(), vad=self.vad.isChecked(), max_chars=self.chars.value(),
                                  max_lines=self.lines.currentData(), track=job.track, use_gpu=self.gpu.isChecked())
            job.state, job.error, job.cues, job.saved = "queued", "", [], []
            self.refresh_item(i)
            work.append((i, job.path, opts))
        if not work:
            return
        self.worker = TranscribeWorker(work)
        w = self.worker
        w.status.connect(self.on_status)
        w.progress.connect(self.on_progress)
        w.cues.connect(self.on_cues)
        w.done.connect(self.on_done)
        w.failed.connect(self.on_failed)
        w.cancelled_job.connect(self.on_cancelled_job)
        w.fatal.connect(self.on_fatal)
        w.finished.connect(self.on_finished)
        self.started_at = time.time()
        self.bar.setVisible(True)
        self.bar.setValue(0)
        self.files.setCurrentRow(work[0][0])
        w.start()
        self.update_buttons()

    def stop(self):
        if self.worker:
            self.worker.cancel()
            self.status.setText("Stopping...")
        if self.downloader:
            self.downloader.cancel()

    def on_status(self, i, text):
        job = self.jobs[i]
        if job.state != "working":
            job.state = "working"
            self.refresh_item(i)
            if self.current != i:
                self.files.setCurrentRow(i)
        self.status.setText(f"{os.path.basename(job.path)}: {text}")

    def on_progress(self, i, frac):
        self.bar.setValue(int(frac * 1000))
        job = self.jobs[i]
        left = ""
        if 0.05 < frac < 1 and time.time() - self.started_at > 5:
            left = f" · about {clock((time.time() - self.started_at) / frac * (1 - frac))} left"
        self.status.setText(f"{os.path.basename(job.path)}: listening... {frac * 100:.0f}%{left}")

    def on_cues(self, i, new):
        job = self.jobs[i]
        job.cues.extend(new)
        if self.current == i:
            self._filling = True
            for cue in new:
                self.append_row(cue)
            self.table.resizeRowsToContents()
            self.table.scrollToBottom()
            self.update_header(job)
            self._filling = False
            self.update_buttons()

    def on_done(self, i, res):
        job = self.jobs[i]
        job.state, job.cues, job.seconds_taken = "done", res.cues, res.seconds_taken
        job.language = "en" if self.task.currentData() == "translate" else res.language
        self.refresh_item(i)
        if not res.cues:
            job.error = "No speech was found in this file."
            self.status.setText(f"{os.path.basename(job.path)}: no speech found.")
        elif self.autosave.isChecked():
            self.write_files(job, quiet=True)
        if self.current == i:
            self.fill_table()
            if not res.cues:
                self.stack.setCurrentIndex(0)
                self.empty.setText("No speech was found in this file.\nIf you are sure there is speech, untick "
                                   "\"Skip silence and noise\" and try again.")
        self.update_buttons()

    def on_failed(self, i, message):
        job = self.jobs[i]
        job.state, job.error = "failed", message
        self.refresh_item(i)
        if self.current == i:
            self.fill_table()
        self.status.setText(f"{os.path.basename(job.path)}: {message}")

    def on_cancelled_job(self, i):
        if self.jobs[i].state in ("queued", "working"):
            self.jobs[i].state = "cancelled"
            self.refresh_item(i)
            if self.current == i:
                self.update_header(self.jobs[i])

    def on_fatal(self, message):
        for j in self.jobs:
            if j.state in ("queued", "working"):
                j.state = "queued"
        QMessageBox.warning(self, "Could not start", message)

    def on_finished(self):
        self.worker = None
        self.bar.setVisible(False)
        for i, j in enumerate(self.jobs):
            self.refresh_item(i)
        done = sum(j.state == "done" and bool(j.cues) for j in self.jobs)
        failed = sum(j.state == "failed" for j in self.jobs)
        self.status.setText(f"Finished: {done} file(s) transcribed" + (f", {failed} failed" if failed else "")
                            + (" and saved." if done and self.autosave.isChecked() and self.chosen_formats() else "."))
        self.update_buttons()

    # ---- help
    def tips(self):
        QMessageBox.information(self, "Tips for better results", (
            "• Pick the spoken language instead of \"Detect automatically\" if the guess is wrong.\n"
            "• A bigger speech model understands accents, quiet voices and background noise better (but is slower).\n"
            "• Keep \"Skip silence and noise\" ticked for music or noisy videos: it stops invented words.\n"
            "• Names, brands and unusual words may need a quick fix: double-click the text in the table.\n"
            "• The saved .srt has the same name as the video plus the language (movie.en.srt), so most players load it automatically.\n"
            "• Files are never overwritten: if movie.en.srt exists, the new one is called movie.en (2).srt."))

    def open_models(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.models_dir())))

    def about(self):
        QMessageBox.about(self, "About SayScript", f"SayScript {__version__}\nTurns speech in audio and video into subtitles and text.\n"
                          "Runs entirely on your computer.\nSpeech models: Whisper by OpenAI (MIT licence), via faster-whisper.")

    def closeEvent(self, e):
        if self.worker or self.downloader:
            if QMessageBox.question(self, "Stop?", "SayScript is still working. Stop and close?") != QMessageBox.Yes:
                e.ignore()
                return
            for t in (self.worker, self.downloader):
                if t:
                    t.cancel()
                    t.wait(8000)
        self.save_settings()
        super().closeEvent(e)


def run():
    app = QApplication(sys.argv)
    app.setApplicationName("SayScript")
    theme.init(QSettings(ORG, ORG))
    w = MainWindow()
    w.show()
    return app.exec()
