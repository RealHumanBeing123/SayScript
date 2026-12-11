"""Reading the sound out of audio AND video files.

PyAV (installed together with faster-whisper) carries its own copy of FFmpeg's decoders,
so nothing else has to be installed: an .mp4, .mkv, .mov, .mp3, .wav ... all work.
The speech model wants 16 000 samples per second, mono, as decimal numbers.
"""
import gc
import os
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16000
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aiff", ".aif", ".amr", ".mka", ".ac3"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg", ".ts", ".m2ts", ".mts", ".3gp", ".ogv"}
MEDIA_EXTS = AUDIO_EXTS | VIDEO_EXTS


class MediaError(Exception):
    """A problem with the file, written so that it can be shown to the person."""


class Cancelled(Exception):
    pass


@dataclass
class MediaInfo:
    duration: float = 0.0                           # seconds (0 when unknown)
    has_video: bool = False
    audio_tracks: list = field(default_factory=list)   # a short label for each audio track


def is_media(path) -> bool:
    return os.path.splitext(str(path))[1].lower() in MEDIA_EXTS


def _av():
    try:
        import av
        return av
    except ImportError as e:                         # pragma: no cover
        raise MediaError("The audio reader (PyAV) is missing. Run: pip install -r requirements.txt") from e


def probe(path) -> MediaInfo:
    """Quick look inside the file: how long, is there video, which audio tracks."""
    av = _av()
    try:
        with av.open(str(path), mode="r") as container:
            info = MediaInfo()
            if container.duration:
                info.duration = container.duration / 1_000_000
            info.has_video = len(container.streams.video) > 0
            for n, stream in enumerate(container.streams.audio, 1):
                meta = stream.metadata or {}
                bits = [b for b in (meta.get("language"), meta.get("title"), stream.codec_context.name,
                                    {1: "mono", 2: "stereo"}.get(stream.codec_context.channels)) if b]
                info.audio_tracks.append(f"Track {n}" + (f" ({', '.join(bits)})" if bits else ""))
            if not info.duration:                    # some containers do not say: use the audio stream
                for stream in container.streams.audio:
                    if stream.duration and stream.time_base:
                        info.duration = float(stream.duration * stream.time_base)
                        break
            return info
    except MediaError:
        raise
    except FileNotFoundError as e:
        raise MediaError(f"File not found: {path}") from e
    except Exception as e:
        raise MediaError(f"Could not open this file ({e}).") from e


def load_audio(path, track=0, cancelled=lambda: False, progress=None) -> np.ndarray:
    """All the sound of one audio track as 16 kHz mono float32 numbers between -1 and 1."""
    av = _av()
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    chunks = []
    try:
        with av.open(str(path), mode="r") as container:
            if not container.streams.audio:
                raise MediaError("This file has no audio track, so there is nothing to transcribe.")
            if track >= len(container.streams.audio):
                track = 0
            stream = container.streams.audio[track]
            total = float(stream.duration * stream.time_base) if stream.duration and stream.time_base else (
                container.duration / 1_000_000 if container.duration else 0.0)
            for packet in container.demux(stream):
                if cancelled():
                    raise Cancelled()
                try:
                    frames = packet.decode()
                except av.error.InvalidDataError:     # a damaged bit in the middle: skip it
                    continue
                for frame in frames:
                    for out in resampler.resample(frame):
                        chunks.append(out.to_ndarray().reshape(-1))
                        if progress and total:
                            progress(min(1.0, sum(len(c) for c in chunks) / SAMPLE_RATE / total))
            for out in resampler.resample(None):      # flush what the resampler still holds
                chunks.append(out.to_ndarray().reshape(-1))
    except (MediaError, Cancelled):
        raise
    except FileNotFoundError as e:
        raise MediaError(f"File not found: {path}") from e
    except Exception as e:
        raise MediaError(f"Could not read the sound of this file ({e}).") from e
    del resampler
    gc.collect()
    if not chunks:
        raise MediaError("No sound could be read from this file.")
    return np.concatenate(chunks).astype(np.float32) / 32768.0
