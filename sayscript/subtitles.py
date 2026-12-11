"""Turns spoken words with times into subtitle cues, and writes .srt / .vtt / .txt files.

No window code and no AI in here, so it is easy to test.

Vocabulary:
  Word  = one spoken word with its start and end time (in seconds).
  Cue   = one subtitle: the text shown on screen from `start` to `end`.
"""
import re
from dataclasses import dataclass

SENTENCE_END = (".", "?", "!", "。", "？", "！", "…", "‼", "⁉")
CLAUSE_END = (",", ";", ":", "，", "、", "；", "：")


@dataclass
class Word:
    start: float
    end: float
    text: str            # Whisper puts the space BEFORE the word: " Hello", " world"


@dataclass
class Cue:
    start: float
    end: float
    text: str            # may contain a line break ("\n") between the two lines


# --------------------------------------------------------------------------
# Making cues out of words
# --------------------------------------------------------------------------
def _tidy(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def wrap_lines(text: str, max_chars: int = 42, max_lines: int = 2) -> str:
    """Split a subtitle into at most `max_lines` lines of about equal length."""
    text = _tidy(text)
    if len(text) <= max_chars or max_lines <= 1:
        return text
    if max_lines == 2:
        spaces = [i for i, ch in enumerate(text) if ch == " "]
        if not spaces:                                    # e.g. Japanese: no spaces, cut in the middle
            cut = len(text) // 2
            return text[:cut] + "\n" + text[cut:]
        middle = len(text) / 2
        fits = [i for i in spaces if i <= max_chars and len(text) - i - 1 <= max_chars]
        best = min(fits or spaces, key=lambda i: abs(i - middle))
        return text[:best] + "\n" + text[best + 1:]
    lines, line = [], ""                                  # 3+ lines: simple left-to-right filling
    for word in text.split(" "):
        if line and len(line) + 1 + len(word) > max_chars:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word) if line else word
    lines.append(line)
    return "\n".join(lines)


def build_cues(words, max_chars=42, max_lines=2, max_seconds=7.0, silence_gap=0.8):
    """Group words into subtitles that are short enough to read.

    A new subtitle starts when: the text would not fit on `max_lines` lines of `max_chars`,
    it would stay on screen longer than `max_seconds`, the speaker paused for more than
    `silence_gap` seconds, or a sentence just ended.
    """
    limit = max(1, max_chars * max(1, max_lines))
    cues, cur = [], []

    def text_of(items):
        return _tidy("".join(w.text for w in items))

    def fits(text):                                   # can this text be shown in max_lines lines of max_chars?
        lines = wrap_lines(text, max_chars, max_lines).split("\n")
        return len(lines) <= max_lines and all(len(line) <= max_chars for line in lines)

    def flush():
        if cur:
            text = text_of(cur)
            if text:
                cues.append(Cue(cur[0].start, cur[-1].end, wrap_lines(text, max_chars, max_lines)))
            cur.clear()

    for word in words:
        if not word.text.strip():
            continue
        if cur:
            current_len = len(text_of(cur))
            previous = cur[-1].text.strip()
            starts_new = (
                not fits(text_of(cur + [word]))
                or word.end - cur[0].start > max_seconds
                or word.start - cur[-1].end > silence_gap
                or (previous.endswith(SENTENCE_END) and current_len >= 12)
                or (previous.endswith(CLAUSE_END) and current_len >= 0.6 * limit)
            )
            if starts_new:
                flush()
        cur.append(word)
    flush()
    return finalize(cues)


def finalize(cues, min_seconds=1.0):
    """Tidy the timing: no overlaps, no flash-by subtitles, times rounded to milliseconds."""
    cues = [c for c in cues if _tidy(c.text)]
    for i, cue in enumerate(cues):
        nxt = cues[i + 1].start if i + 1 < len(cues) else None
        if cue.end < cue.start:
            cue.end = cue.start
        if cue.end - cue.start < min_seconds:             # too short to read: stay longer if there is room
            cue.end = cue.start + min_seconds
        if nxt is not None and cue.end > nxt:             # never overlap the next subtitle
            cue.end = max(cue.start, nxt)
        cue.start, cue.end = round(cue.start, 3), round(cue.end, 3)
    return cues


# --------------------------------------------------------------------------
# Writing files
# --------------------------------------------------------------------------
def timestamp(seconds: float, decimal: str = ",") -> str:
    ms = round(max(0.0, seconds) * 1000)
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}{decimal}{ms:03}"


def to_srt(cues) -> str:
    blocks = [f"{i}\n{timestamp(c.start)} --> {timestamp(c.end)}\n{c.text}\n" for i, c in enumerate(cues, 1)]
    return "\n".join(blocks)


def to_vtt(cues) -> str:
    blocks = [f"{timestamp(c.start, '.')} --> {timestamp(c.end, '.')}\n{c.text}\n" for c in cues]
    return "WEBVTT\n\n" + "\n".join(blocks)


def to_txt(cues, timestamps=False, pause=2.0, max_paragraph=600) -> str:
    """A readable transcript: subtitles joined into paragraphs (a long pause starts a new one)."""
    paragraphs, current, start, last_end = [], [], 0.0, None
    for cue in cues:
        text = _tidy(cue.text)
        if current and last_end is not None:
            long_pause = cue.start - last_end > pause
            too_long = len(" ".join(current)) > max_paragraph and current[-1].endswith(SENTENCE_END)
            if long_pause or too_long:
                paragraphs.append((start, " ".join(current)))
                current = []
        if not current:
            start = cue.start
        current.append(text)
        last_end = cue.end
    if current:
        paragraphs.append((start, " ".join(current)))
    lines = [(f"[{timestamp(s, '.')[:8]}] " if timestamps else "") + t for s, t in paragraphs]
    return "\n\n".join(lines) + ("\n" if lines else "")


FORMATS = {"srt": to_srt, "vtt": to_vtt, "txt": to_txt}


def render(cues, fmt: str, timestamps: bool = False) -> str:
    if fmt == "txt":
        return to_txt(cues, timestamps=timestamps)
    return FORMATS[fmt](cues)


def parse_srt(text: str):
    """Reads an .srt back into cues (used by the tests and handy for checking files)."""
    cues = []
    for block in re.split(r"\n\s*\n", text.strip().replace("\r\n", "\n")):
        lines = block.split("\n")
        if len(lines) < 2:
            continue
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", lines[1] if lines[0].strip().isdigit() else lines[0])
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        body = lines[2:] if lines[0].strip().isdigit() else lines[1:]
        cues.append(Cue(start, end, "\n".join(body)))
    return cues
