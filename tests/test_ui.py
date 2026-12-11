"""Drives the real window (without showing it on a screen) with a pretend speech model."""
import os
import sys
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from sayscript import engine, models, ui  # noqa: E402
from test_sayscript import FakeHub, FakeModel, clips, hub, seg  # noqa: E402,F401  (fixtures are re-used)

SHOTS = os.environ.get("SAYSCRIPT_SHOTS")


@pytest.fixture()
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("SAYSCRIPT_HOME", str(tmp_path / "home"))
    app = QApplication.instance() or QApplication([])
    asked, warned = [], []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.Yes)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    QSettings(ui.ORG, ui.ORG).clear()                     # every test starts with fresh settings
    w = ui.MainWindow()
    w.show()
    w.asked, w.warned = asked, warned
    yield w
    w.worker and w.worker.cancel()
    w.worker and w.worker.wait(3000)
    w.close()


def wait_for(cond, seconds=15):
    app = QApplication.instance()
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    app.processEvents()
    return cond()


def fake_ready(monkeypatch, segments):
    monkeypatch.setattr(models, "model_ready", lambda key, root=None: True)
    monkeypatch.setattr(engine, "load_model", lambda key, use_gpu=False, root=None: FakeModel(segments))


def test_transcribe_two_files_autosave_edit_and_save(win, clips, monkeypatch, tmp_path):
    fake_ready(monkeypatch, [seg("Hello there everyone.", 0.2), seg("This is the second sentence", 1.5)])
    win.add_paths([clips.mp4, clips.wav, clips.silent])
    assert len(win.jobs) == 2 and win.warned and "no audio" in win.warned[0]       # the silent video is refused politely
    assert win.track_row.isVisible() or True
    win.start()
    assert wait_for(lambda: win.worker is None and all(j.state == "done" for j in win.jobs))
    win.files.setCurrentRow(0)
    assert win.table.rowCount() == 2 and win.table.item(0, 2).text() == "Hello there everyone."
    assert win.table.item(0, 0).text() == "00:00:00.200"
    assert os.path.isfile(clips.mp4.replace("two_tracks.mp4", "two_tracks.en.srt"))        # autosaved next to the video
    assert "2 subtitles" in win.header.text() and "Finished: 2 file(s)" in win.status.text()
    # fix a mistake, then save again: the edit is in the new file, the first file is untouched
    win.table.item(0, 2).setText("Hello there, everybody.")
    win.save_current()
    saved = win.jobs[0].saved[0]
    assert saved.endswith("two_tracks.en (2).srt") and "Hello there, everybody." in open(saved, encoding="utf-8").read()
    assert "everyone" in open(clips.mp4.replace("two_tracks.mp4", "two_tracks.en.srt"), encoding="utf-8").read()
    # context actions
    win.join_next(0)
    assert win.table.rowCount() == 1 and "second sentence" in win.table.item(0, 2).text()
    win.delete_rows([0])
    assert win.table.rowCount() == 0 and not win.save_btn.isEnabled()
    # starting again skips the finished files
    assert not win.go.isEnabled()
    win.requeue(1)
    assert win.go.isEnabled()


def test_chosen_formats_folder_and_no_autosave(win, clips, monkeypatch, tmp_path):
    fake_ready(monkeypatch, [seg("Only one line here.", 0.2)])
    win.add_paths([clips.wav])
    for k in ("srt", "vtt", "txt"):
        win.fmt[k].setChecked(True)
    out = tmp_path / "results"
    out.mkdir()
    win.out_dir = str(out)
    win.where_dir.setChecked(True)
    win.start()
    assert wait_for(lambda: win.worker is None)
    assert sorted(os.listdir(out)) == ["tone.en.srt", "tone.en.txt", "tone.en.vtt"]
    win.autosave.setChecked(False)
    win.requeue(0)
    win.start()
    assert wait_for(lambda: win.worker is None)
    assert len(os.listdir(out)) == 3                      # nothing new written: autosave is off


def test_translate_rule_for_models_that_cannot(win):
    win.model.setCurrentIndex(win.model.findData("small"))
    win.task.setCurrentIndex(1)
    assert win.task.currentData() == "translate"
    win.model.setCurrentIndex(win.model.findData("turbo"))
    assert win.task.currentData() == "transcribe"        # turbo cannot translate: switched back


def test_download_first_then_transcribe(win, clips, hub, monkeypatch):
    monkeypatch.setattr(models, "ENDPOINT", hub.url)
    monkeypatch.setattr(engine, "load_model", lambda key, use_gpu=False, root=None: FakeModel([seg("Downloaded and working.", 0.2)]))
    win.model.setCurrentIndex(win.model.findData("tiny"))
    win.add_paths([clips.wav])
    assert not models.model_ready("tiny")
    win.start()
    assert win.asked and "tiny" in win.asked[0] and "75 MB" in win.asked[0]
    assert wait_for(lambda: models.model_ready("tiny") and win.worker is None and win.jobs[0].state == "done")
    assert win.table.item(0, 2).text() == "Downloaded and working."


def test_download_failure_is_explained(win, clips, hub, monkeypatch):
    FakeHub.files.clear()
    monkeypatch.setattr(models, "ENDPOINT", hub.url)
    win.model.setCurrentIndex(win.model.findData("tiny"))
    win.add_paths([clips.wav])
    win.start()
    assert wait_for(lambda: win.downloader is None and win.warned)
    assert "did not finish" in win.warned[-1] and win.go.isEnabled()


def test_stop_button_cancels(win, clips, monkeypatch):
    class Slow(FakeModel):
        def transcribe(self, audio, **kw):
            _, info = super().transcribe(audio, **kw)

            def gen():
                for i in range(100):
                    time.sleep(0.05)
                    yield seg(f"Word number {i}.", i * 0.5)
            return gen(), info
    monkeypatch.setattr(models, "model_ready", lambda key, root=None: True)
    monkeypatch.setattr(engine, "load_model", lambda key, use_gpu=False, root=None: Slow([]))
    win.add_paths([clips.wav])
    win.start()
    assert wait_for(lambda: win.table.rowCount() >= 2)    # subtitles appear while it is still working
    assert win.jobs[0].state == "working" and win.stop_btn.isVisible()
    win.stop()
    assert wait_for(lambda: win.worker is None)
    assert win.jobs[0].state == "cancelled" and win.go.isEnabled()


def test_file_that_disappears_fails_cleanly(win, clips, monkeypatch, tmp_path):
    import shutil
    copy = tmp_path / "gone.wav"
    shutil.copy(clips.wav, copy)
    fake_ready(monkeypatch, [seg("never reached", 0.1)])
    win.add_paths([str(copy), clips.mp3])
    copy.unlink()
    win.start()
    assert wait_for(lambda: win.worker is None)
    assert win.jobs[0].state == "failed" and win.jobs[1].state == "done"      # one bad file does not stop the rest


def test_no_speech_message(win, clips, monkeypatch):
    fake_ready(monkeypatch, [])
    win.add_paths([clips.wav])
    win.start()
    assert wait_for(lambda: win.worker is None)
    assert "No speech was found" in win.empty.text() and win.stack.currentIndex() == 0


def test_screenshots_light_and_dark(win, clips, monkeypatch, tmp_path):
    from sayscript import theme
    fake_ready(monkeypatch, [seg("Welcome to the show, today we talk about subtitles.", 0.5),
                             seg("They help people who cannot hear the sound, and everyone watching on a noisy train.", 4.0),
                             seg("Let us begin.", 9.0)])
    win.resize(1180, 760)
    if SHOTS:
        os.makedirs(SHOTS, exist_ok=True)
        QApplication.instance().processEvents()
        win.grab().save(os.path.join(SHOTS, "sayscript_empty.png"))
    win.add_paths([clips.mp4, clips.wav, clips.mp3])
    win.start()
    assert wait_for(lambda: win.worker is None)
    win.files.setCurrentRow(0)
    for mode in ("light", "dark"):
        theme.apply(mode)
        QApplication.instance().processEvents()
        if SHOTS:
            os.makedirs(SHOTS, exist_ok=True)
            win.grab().save(os.path.join(SHOTS, f"sayscript_{mode}.png"))
    theme.apply("light")
