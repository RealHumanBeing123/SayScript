import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sayscript import engine, media, models, subtitles  # noqa: E402
from sayscript.subtitles import Cue, Word  # noqa: E402

FFMPEG = shutil.which("ffmpeg")


def words(text, start=0.0, per=0.4, gap_after=None):
    """' Hello', ' world' ... with times, like Whisper delivers them."""
    out, t = [], start
    for i, w in enumerate(text.split()):
        out.append(Word(t, t + per - 0.05, " " + w))
        t += per
        if gap_after and i == gap_after[0]:
            t += gap_after[1]
    return out


# ------------------------------------------------------------------ subtitles
def test_wrap_balances_two_lines():
    out = subtitles.wrap_lines("This is a fairly long sentence that needs two lines to read well", 42, 2)
    a, b = out.split("\n")
    assert len(a) <= 42 and len(b) <= 42 and abs(len(a) - len(b)) < 14


def test_wrap_short_and_single_line_and_no_spaces():
    assert subtitles.wrap_lines("Short one", 42, 2) == "Short one"
    assert "\n" not in subtitles.wrap_lines("word " * 30, 42, 1)
    cjk = subtitles.wrap_lines("これは長い日本語の字幕でスペースがありません" * 2, 20, 2)
    assert cjk.count("\n") == 1


def test_cues_split_at_sentence_end_and_pause():
    w = words("Hello there my friend. How are you doing today") + words("After a long pause we continue", start=30)
    cues = subtitles.build_cues(w)
    texts = [c.text.replace("\n", " ") for c in cues]
    assert texts[0] == "Hello there my friend."
    assert texts[1].startswith("How are you")
    assert any(t.startswith("After a long pause") for t in texts)


def test_cues_respect_length_and_duration_limits():
    w = words("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty", per=0.5)
    cues = subtitles.build_cues(w, max_chars=20, max_lines=2, max_seconds=7)
    for c in cues:
        assert all(len(line) <= 20 for line in c.text.split("\n")) and len(c.text.split("\n")) <= 2
        assert c.end - c.start <= 7.5
    assert " ".join(c.text.replace("\n", " ") for c in cues).split() == [x.text.strip() for x in w]   # nothing lost or repeated


def test_finalize_no_overlap_and_min_length():
    cues = subtitles.finalize([Cue(0, 0.2, "a"), Cue(0.5, 3, "b"), Cue(2.0, 4, "c")])
    assert cues[0].end - cues[0].start >= 0.45          # lengthened, but not into the next one
    for a, b in zip(cues, cues[1:]):
        assert a.end <= b.start + 1e-9


def test_srt_vtt_txt_formats_and_roundtrip():
    cues = [Cue(1.5, 3.25, "Hello world"), Cue(3725.004, 3727, "Second\nline")]
    srt = subtitles.to_srt(cues)
    assert srt.startswith("1\n00:00:01,500 --> 00:00:03,250\nHello world\n\n2\n01:02:05,004 --> 01:02:07,000\nSecond\nline")
    back = subtitles.parse_srt(srt)
    assert [(c.start, c.end, c.text) for c in back] == [(1.5, 3.25, "Hello world"), (3725.004, 3727.0, "Second\nline")]
    vtt = subtitles.to_vtt(cues)
    assert vtt.startswith("WEBVTT\n\n00:00:01.500 --> 00:00:03.250")
    txt = subtitles.to_txt([Cue(0, 2, "Hi there."), Cue(2.5, 4, "How are\nyou?"), Cue(20, 22, "New paragraph.")], timestamps=True)
    assert txt == "[00:00:00] Hi there. How are you?\n\n[00:00:20] New paragraph.\n"


def test_empty_cues():
    assert subtitles.to_srt([]) == "" and subtitles.to_txt([]) == ""
    assert subtitles.build_cues([]) == []


# ------------------------------------------------------------------ media
@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    if not FFMPEG:
        pytest.skip("ffmpeg not available to make test clips")
    d = tmp_path_factory.mktemp("clips")

    def run(*args):
        subprocess.run([FFMPEG, "-y", "-v", "error", *args], check=True)
    mp4 = d / "two_tracks.mp4"
    run("-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-f", "lavfi", "-i", "sine=frequency=880:duration=3",
        "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=3", "-map", "2:v", "-map", "0:a", "-map", "1:a", "-c:v", "mpeg4",
        "-c:a", "aac", "-metadata:s:a:1", "language=spa", str(mp4))
    silent = d / "no_audio.mp4"
    run("-f", "lavfi", "-i", "color=c=red:s=160x120:d=2", "-c:v", "mpeg4", str(silent))
    wav = d / "tone.wav"
    run("-f", "lavfi", "-i", "sine=frequency=300:duration=2", "-ar", "44100", "-ac", "2", str(wav))
    mp3 = d / "tone.mp3"
    run("-f", "lavfi", "-i", "sine=frequency=300:duration=2", str(mp3))
    junk = d / "junk.mp4"
    junk.write_bytes(b"this is not a video" * 50)
    return NS(mp4=str(mp4), silent=str(silent), wav=str(wav), mp3=str(mp3), junk=str(junk))


def test_is_media():
    assert media.is_media("a/B.MP4") and media.is_media("x.mp3") and not media.is_media("x.txt")


def test_probe_video_with_two_tracks(clips):
    info = media.probe(clips.mp4)
    assert info.has_video and len(info.audio_tracks) == 2 and 2.5 < info.duration < 3.6
    assert "spa" in info.audio_tracks[1]


def test_load_audio_from_video_audio_and_tracks(clips):
    a = media.load_audio(clips.mp4)
    assert a.dtype == np.float32 and 2.8 * 16000 < len(a) < 3.3 * 16000 and 0.05 < np.abs(a).max() <= 1.0
    # the two tracks hold different tones: the 880 Hz track crosses zero about twice as often
    b = media.load_audio(clips.mp4, track=1)
    zc = lambda x: int(np.sum(np.diff(np.sign(x)) != 0))
    assert 1.6 < zc(b) / zc(a) < 2.4
    assert 1.8 * 16000 < len(media.load_audio(clips.wav)) < 2.2 * 16000      # 44.1 kHz stereo -> 16 kHz mono
    assert 1.8 * 16000 < len(media.load_audio(clips.mp3)) < 2.4 * 16000
    assert len(media.load_audio(clips.mp4, track=99)) == len(a)            # unknown track: use the first


def test_media_errors_are_friendly(clips, tmp_path):
    with pytest.raises(media.MediaError, match="no audio"):
        media.load_audio(clips.silent)
    with pytest.raises(media.MediaError):
        media.load_audio(clips.junk)
    with pytest.raises(media.MediaError, match="not found"):
        media.load_audio(str(tmp_path / "nope.mp4"))
    with pytest.raises(media.MediaError):
        media.probe(clips.junk)


def test_load_audio_can_be_cancelled(clips):
    with pytest.raises(media.Cancelled):
        media.load_audio(clips.mp4, cancelled=lambda: True)


# ------------------------------------------------------------------ model download (against a local pretend Hugging Face)
class FakeHub(http.server.BaseHTTPRequestHandler):
    files = {}      # repo -> {name: bytes}
    drop_after = None   # make the server hang up after this many bytes (to test resuming)

    def log_message(self, *a):
        pass

    def _repo_and_file(self):
        path = self.path.split("?")[0]
        if path.startswith("/api/models/"):
            return path[len("/api/models/"):], None
        repo, _, name = path.lstrip("/").partition("/resolve/main/")
        return repo, name

    def do_GET(self, head=False):
        repo, name = self._repo_and_file()
        if repo not in self.files:
            self.send_error(404)
            return
        if name is None:
            body = json.dumps({"siblings": [{"rfilename": n, "size": len(b)} for n, b in self.files[repo].items()]
                               + [{"rfilename": "README.md"}, {"rfilename": "onnx/other.bin", "size": 5}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        data = self.files[repo].get(name)
        if data is None:
            self.send_error(404)
            return
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
            if start >= len(data):
                self.send_error(416)
                return
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        if head:
            return
        chunk = data[start:]
        if FakeHub.drop_after is not None:
            chunk = chunk[:FakeHub.drop_after]
        self.wfile.write(chunk)

    def do_HEAD(self):
        self.do_GET(head=True)


@pytest.fixture()
def hub():
    FakeHub.drop_after = None
    FakeHub.files = {"Systran/faster-whisper-tiny": {
        "config.json": b'{"a":1}', "model.bin": os.urandom(3_000_000), "tokenizer.json": b"{}", "vocabulary.txt": b"a\nb\n"}}
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield NS(url=f"http://127.0.0.1:{server.server_port}", files=FakeHub.files["Systran/faster-whisper-tiny"])
    server.shutdown()


def test_download_lists_only_wanted_files(hub):
    names = [n for n, _ in models.remote_files("Systran/faster-whisper-tiny", hub.url)]
    assert sorted(names) == ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"]


def test_download_whole_model_and_ready_check(hub, tmp_path):
    assert not models.model_ready("tiny", tmp_path)
    seen = []
    models.download("tiny", progress=lambda d, t, n: seen.append((d, t)), root=tmp_path, endpoint=hub.url)
    assert models.model_ready("tiny", tmp_path)
    assert (tmp_path / "tiny" / "model.bin").read_bytes() == hub.files["model.bin"]
    assert seen[-1][0] == seen[-1][1] == sum(len(b) for b in hub.files.values())
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)
    (tmp_path / "tiny" / "model.bin").write_bytes(b"corrupt")          # a damaged file is noticed
    assert not models.model_ready("tiny", tmp_path)


def test_download_cancel_and_resume(hub, tmp_path):
    calls = {"n": 0}

    def cancel_midway():
        calls["n"] += 1
        return calls["n"] > 4
    with pytest.raises(media.Cancelled):
        models.download("tiny", cancelled=cancel_midway, root=tmp_path, endpoint=hub.url)
    assert not models.model_ready("tiny", tmp_path)
    part = tmp_path / "tiny" / "model.bin.part"
    assert part.exists() and 0 < part.stat().st_size < 3_000_000
    models.download("tiny", root=tmp_path, endpoint=hub.url)           # continues where it stopped
    assert models.model_ready("tiny", tmp_path)
    assert (tmp_path / "tiny" / "model.bin").read_bytes() == hub.files["model.bin"]


def test_download_detects_server_hanging_up(hub, tmp_path):
    FakeHub.drop_after = 100_000
    with pytest.raises(IOError, match="stopped early"):
        models.download("tiny", root=tmp_path, endpoint=hub.url)
    assert not models.model_ready("tiny", tmp_path)


def test_download_unknown_repo(tmp_path):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    FakeHub.files = {}
    with pytest.raises(Exception):
        models.download("tiny", root=tmp_path, endpoint=f"http://127.0.0.1:{srv.server_port}")
    srv.shutdown()


# ------------------------------------------------------------------ engine with a pretend model
class FakeModel:
    """Same shape as faster-whisper's WhisperModel.transcribe: (segments, info)."""

    def __init__(self, segments, language="en"):
        self.segments, self.language, self.calls = segments, language, []

    def transcribe(self, audio, **kw):
        self.calls.append(kw)
        info = NS(language=self.language, language_probability=0.97, duration=len(audio) / 16000)
        return iter(self.segments), info


def seg(text, start, **kw):
    w = words(text, start=start)
    return NS(start=w[0].start, end=w[-1].end, text=text, words=[NS(start=x.start, end=x.end, word=x.text) for x in w], **kw)


def test_engine_transcribes_video_end_to_end(clips):
    model = FakeModel([seg("Hello there everyone.", 0.2), seg("This is the second sentence", 1.5)])
    prog, stat, batches = [], [], []
    res = engine.transcribe_file(model, clips.mp4, engine.Options(language="en"), progress=prog.append, status=stat.append,
                                 on_cues=batches.append)
    assert [c.text for c in res.cues] == ["Hello there everyone.", "This is the second sentence"]
    assert res.language == "en" and 2.5 < res.duration < 3.5 and len(batches) == 2
    assert prog == sorted(prog) and prog[-1] == 1.0 and "Listening..." in stat
    call = model.calls[0]
    assert call["word_timestamps"] is True and call["vad_filter"] is True and call["language"] == "en" and call["task"] == "transcribe"


def test_engine_passes_options_and_detects_language(clips):
    model = FakeModel([seg("Hola amigos.", 0.1)], language="es")
    res = engine.transcribe_file(model, clips.wav, engine.Options(language=None, vad=False, task="translate"))
    call = model.calls[0]
    assert call["language"] is None and call["vad_filter"] is False and call["task"] == "translate" and res.language == "es"


def test_engine_segment_without_word_times(clips):
    model = FakeModel([NS(start=0.5, end=2.0, text=" No word times here", words=None)])
    res = engine.transcribe_file(model, clips.wav, engine.Options())
    assert res.cues[0].text == "No word times here" and res.cues[0].start == 0.5


def test_engine_cancel_and_errors(clips):
    model = FakeModel([seg("one two three.", 0.1), seg("four five six.", 1.0)])
    stop = {"now": False}
    with pytest.raises(media.Cancelled):                      # stop as soon as the first passage arrives
        engine.transcribe_file(model, clips.wav, engine.Options(), cancelled=lambda: stop["now"],
                               on_cues=lambda c: stop.update(now=True))
    with pytest.raises(media.MediaError, match="no audio"):
        engine.transcribe_file(model, clips.silent, engine.Options())
    with pytest.raises(media.MediaError, match="cannot translate"):
        engine.transcribe_file(model, clips.wav, engine.Options(model="turbo", task="translate"))


def test_engine_no_speech_gives_no_cues(clips):
    res = engine.transcribe_file(FakeModel([]), clips.wav, engine.Options())
    assert res.cues == []


def test_save_names_formats_and_never_overwrites(tmp_path):
    src = tmp_path / "My Movie.mp4"
    src.write_bytes(b"x")
    cues = [Cue(0, 2, "Hello")]
    first = engine.save(cues, str(src), "en", ["srt", "vtt", "txt"])
    assert [os.path.basename(p) for p in first] == ["My Movie.en.srt", "My Movie.en.vtt", "My Movie.en.txt"]
    assert open(first[0], encoding="utf-8").read().startswith("1\n00:00:00,000 --> 00:00:02,000\nHello")
    second = engine.save(cues, str(src), "en", ["srt"])
    assert os.path.basename(second[0]) == "My Movie.en (2).srt"
    again = engine.save(cues, str(src), "en", ["srt"], overwrite=True)
    assert os.path.basename(again[0]) == "My Movie.en.srt"
    out = engine.save(cues, str(src), "", ["srt"], folder=str(tmp_path / "out" / "deep"))
    assert os.path.basename(out[0]) == "My Movie.srt" and os.path.isfile(out[0])


# ------------------------------------------------------------------ command line
def test_cli_transcribe_writes_files(clips, tmp_path, monkeypatch, capsys):
    from sayscript import cli
    monkeypatch.setattr(models, "model_ready", lambda key, root=None: True)
    monkeypatch.setattr(engine, "load_model", lambda key, use_gpu=False, root=None: FakeModel([seg("Hello from the command line.", 0.2)]))
    code = cli.main(["transcribe", clips.mp4, clips.silent, "-f", "srt,txt", "-o", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 1 and "no audio track" in out                       # the silent video fails, the other still works
    assert (tmp_path / "two_tracks.en.srt").is_file() and (tmp_path / "two_tracks.en.txt").is_file()
    assert cli.main(["transcribe", clips.mp4, "-f", "doc"]) == 2
