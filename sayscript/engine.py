"""The transcriber: audio in, subtitle cues out. No window code here.

Flow:  read the sound  ->  Whisper listens (with word times)  ->  words become subtitles.
"""
import os
import time
from dataclasses import dataclass, field

from . import media, models, subtitles
from .media import Cancelled, MediaError
from .subtitles import Cue, Word

# language code -> name shown in the window (None = let the model work it out)
LANGUAGES = [
    (None, "Detect automatically"), ("en", "English"), ("es", "Spanish"), ("fr", "French"), ("de", "German"),
    ("it", "Italian"), ("pt", "Portuguese"), ("nl", "Dutch"), ("sv", "Swedish"), ("da", "Danish"), ("no", "Norwegian"),
    ("fi", "Finnish"), ("pl", "Polish"), ("cs", "Czech"), ("ro", "Romanian"), ("hu", "Hungarian"), ("el", "Greek"),
    ("tr", "Turkish"), ("ru", "Russian"), ("uk", "Ukrainian"), ("ar", "Arabic"), ("he", "Hebrew"), ("fa", "Persian"),
    ("hi", "Hindi"), ("bn", "Bengali"), ("ur", "Urdu"), ("th", "Thai"), ("vi", "Vietnamese"), ("id", "Indonesian"),
    ("ms", "Malay"), ("tl", "Filipino"), ("zh", "Chinese"), ("ja", "Japanese"), ("ko", "Korean"),
]


@dataclass
class Options:
    model: str = "small"
    language: str = None             # None = detect
    task: str = "transcribe"         # or "translate" (speech in any language -> English text)
    vad: bool = True                 # skip silence and noise: fewer made-up words
    max_chars: int = 42              # characters per subtitle line
    max_lines: int = 2
    max_seconds: float = 7.0
    track: int = 0                   # which audio track of the file
    use_gpu: bool = False


@dataclass
class Result:
    path: str
    language: str = ""
    language_probability: float = 0.0
    duration: float = 0.0
    cues: list = field(default_factory=list)
    seconds_taken: float = 0.0


def gpu_available() -> bool:
    try:
        import ctranslate2
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def load_model(key, use_gpu=False, root=None):
    """Load a downloaded model. Falls back to the processor if the graphics card cannot be used."""
    if not models.model_ready(key, root):
        raise MediaError(f"The '{key}' speech model has not been downloaded yet.")
    from faster_whisper import WhisperModel
    folder = str(models.model_dir(key, root))
    if use_gpu and gpu_available():
        try:
            return WhisperModel(folder, device="cuda", compute_type="float16", local_files_only=True)
        except Exception:
            pass                                        # no usable CUDA libraries: use the processor instead
    return WhisperModel(folder, device="cpu", compute_type="int8", local_files_only=True)


def transcribe_file(model, path, opts: Options, progress=None, status=None, cancelled=lambda: False, on_cues=None) -> Result:
    """Transcribe one file.
    progress(fraction 0..1)   status(text)   cancelled() -> True to stop   on_cues(new_cues) after each spoken passage."""
    started = time.time()
    say = status or (lambda _t: None)
    tick = progress or (lambda _f: None)
    if opts.task == "translate" and not models.BY_KEY.get(opts.model, models.MODELS[0]).translates:
        raise MediaError("This model cannot translate. Pick another model, or choose 'Transcribe'.")

    say("Reading the sound...")
    audio = media.load_audio(path, track=opts.track, cancelled=cancelled, progress=lambda f: tick(f * 0.05))
    duration = len(audio) / media.SAMPLE_RATE
    if cancelled():
        raise Cancelled()

    say("Listening...")
    segments, info = model.transcribe(
        audio, language=opts.language, task=opts.task, vad_filter=opts.vad, word_timestamps=True,
        beam_size=5, condition_on_previous_text=False)      # False: stops the model repeating itself in long files
    result = Result(path=str(path), language=getattr(info, "language", "") or (opts.language or ""),
                    language_probability=float(getattr(info, "language_probability", 0.0) or 0.0), duration=duration)
    all_words = []
    for segment in segments:                                # the model works while we loop: this is lazy
        if cancelled():
            raise Cancelled()
        words = [Word(w.start, w.end, w.word) for w in (segment.words or [])]
        if not words and segment.text.strip():              # no word times: use the whole passage
            words = [Word(segment.start, segment.end, " " + segment.text.strip())]
        all_words.extend(words)
        new = subtitles.build_cues(words, opts.max_chars, opts.max_lines, opts.max_seconds)
        if new and on_cues:
            on_cues(new)
        tick(0.05 + 0.95 * min(1.0, segment.end / duration if duration else 0.0))
    result.cues = subtitles.build_cues(all_words, opts.max_chars, opts.max_lines, opts.max_seconds)   # final, consistent timing
    result.seconds_taken = time.time() - started
    tick(1.0)
    return result


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def unique_path(path):
    """name.srt -> name (2).srt if name.srt already exists (we never overwrite your files)."""
    base, ext = os.path.splitext(path)
    candidate, n = path, 2
    while os.path.exists(candidate):
        candidate = f"{base} ({n}){ext}"
        n += 1
    return candidate


def output_name(source_path, language, fmt, folder=None):
    """movie.mp4 + en + srt -> movie.en.srt (players pick up this name automatically)."""
    stem = os.path.splitext(os.path.basename(source_path))[0]
    folder = folder or os.path.dirname(os.path.abspath(source_path))
    suffix = f".{language}" if language else ""
    return os.path.join(folder, f"{stem}{suffix}.{fmt}")


def save(cues, source_path, language, formats, folder=None, timestamps=False, overwrite=False):
    """Write the chosen formats. Returns the list of files written."""
    written = []
    for fmt in formats:
        target = output_name(source_path, language, fmt, folder)
        if not overwrite:
            target = unique_path(target)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write(subtitles.render(cues, fmt, timestamps=timestamps))
        written.append(target)
    return written
