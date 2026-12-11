"""Command-line use (also handy for testing):
    python -m sayscript models
    python -m sayscript download small
    python -m sayscript transcribe movie.mp4 [more files] [-m small] [-l en] [-f srt,vtt,txt] [-o FOLDER] [--translate]
"""
import argparse
import sys

from . import engine, media, models


def _bar(done, total, name):
    if total:
        print(f"\r  downloading {name or 'done'}: {done / 1e6:,.0f} of {total / 1e6:,.0f} MB", end="", flush=True)


def _ensure_model(key):
    if models.model_ready(key):
        return True
    print(f"Downloading the '{key}' model (about {models.BY_KEY[key].size_mb} MB, only needed once)...")
    models.download(key, progress=_bar)
    print()
    return True


def main(argv):
    ap = argparse.ArgumentParser(prog="sayscript")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models", help="list the speech models")
    d = sub.add_parser("download", help="download a speech model")
    d.add_argument("model", choices=[m.key for m in models.MODELS])
    t = sub.add_parser("transcribe", help="make subtitles and a transcript from audio or video files")
    t.add_argument("files", nargs="+")
    t.add_argument("-m", "--model", default="small", choices=[m.key for m in models.MODELS])
    t.add_argument("-l", "--language", default=None, help="language code such as en, es, ja (default: detect)")
    t.add_argument("-f", "--formats", default="srt", help="comma separated: srt,vtt,txt")
    t.add_argument("-o", "--out", default=None, help="folder for the results (default: next to each file)")
    t.add_argument("--translate", action="store_true", help="translate the speech to English")
    t.add_argument("--no-vad", action="store_true", help="do not skip silence")
    t.add_argument("--timestamps", action="store_true", help="put times in the .txt transcript")
    args = ap.parse_args(argv)

    if args.cmd == "models":
        for m in models.MODELS:
            state = "downloaded" if models.model_ready(m.key) else f"download {m.size_mb} MB"
            print(f"{m.key:9} {m.label:48} {state}")
        return 0
    if args.cmd == "download":
        _ensure_model(args.model)
        return 0

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    bad = [f for f in formats if f not in ("srt", "vtt", "txt")]
    if bad:
        print("Unknown format:", ", ".join(bad), "(use srt, vtt, txt)")
        return 2
    _ensure_model(args.model)
    opts = engine.Options(model=args.model, language=args.language, task="translate" if args.translate else "transcribe",
                          vad=not args.no_vad)
    model = engine.load_model(args.model)
    code = 0
    for path in args.files:
        print(path)
        try:
            res = engine.transcribe_file(model, path, opts,
                                         progress=lambda f: print(f"\r  {f * 100:3.0f}%", end="", flush=True),
                                         status=lambda s: print("\r  " + s.ljust(30)))
            print()
            lang = "en" if args.translate else res.language
            for out in engine.save(res.cues, path, lang, formats, folder=args.out, timestamps=args.timestamps):
                print("  saved", out)
            speed = res.duration / res.seconds_taken if res.seconds_taken else 0
            print(f"  {len(res.cues)} subtitles, language {res.language}, {res.seconds_taken:.0f} s ({speed:.1f}x real time)")
        except (media.MediaError, media.Cancelled) as e:
            print("  ERROR:", e)
            code = 1
    return code
