# SayScript

Turn speech into subtitles and text. Drop in an **audio or video file** and SayScript listens to its sound track and
writes subtitles (`.srt`, `.vtt`) and a readable transcript (`.txt`). It uses the free Whisper speech models and runs
entirely on your computer: your files are never uploaded. After the one-time model download it works with no internet.

## What it does

- Works with video files (mp4, mkv, mov, avi, webm ...) by using the audio inside them, and with audio files
  (mp3, wav, m4a, flac, ogg, opus ...). Nothing extra (like FFmpeg) has to be installed.
- Add many files, or a whole folder, and let it work through them one after another.
- Detects the spoken language, or you choose it (34 languages in the list). Can also **translate speech into English**.
- Choose how accurate it should be: Tiny, Base, Small (recommended), Medium, Turbo or Large. Bigger = more accurate and slower.
- Subtitles are cut into easy-to-read pieces: one or two lines, about 42 characters wide, no overlapping, a new
  subtitle at sentence ends and pauses. You can change the line width.
- The subtitles appear in the window as they are recognised. Double-click any text to fix a mistake, right-click to
  delete a subtitle or join two. Then save.
- Videos with several audio tracks (for example two languages): pick the track.
- Saves next to the original file as `movie.en.srt` (name + language), which most video players load automatically.
  It never overwrites a file: if `movie.en.srt` exists, the new one is `movie.en (2).srt`.
- Dark mode: **View > Theme** (Same as Windows, Light or Dark).

<img width="1920" height="1048" alt="ss9" src="https://github.com/user-attachments/assets/39730019-7eff-4096-b309-a06a456b2bb7" />

## How to run it (Windows)

1. You do not need to install the right Python yourself. If your computer has Python 3.11 to 3.13 it is used.
   Otherwise `install_and_run.bat` downloads a private copy of Python 3.12 (about 30 MB, no admin rights, your own
   Python is untouched). It needs internet once.
2. Double-click `install_and_run.bat` the first time. It installs what is needed and starts SayScript.
3. Next time, double-click `run_sayscript.bat`.

To make a normal program (`SayScript.exe`), double-click `build_exe.bat`. The finished program appears in
`dist\SayScript`. You can copy that whole folder anywhere.

## Using it

1. Drop audio or video files on the window (or **Add files...**).
2. Pick a speech model. The first time you press Start, SayScript offers to download it (Small is about 485 MB).
   The download can be stopped and continues where it stopped.
3. Press **Start**. A progress bar shows how far it is.
4. Fix any mistakes in the table if you like, then **Save files now** (or leave "Save automatically" ticked).

### Which model?

| Model | Download | Speed (on a normal computer's processor) | Good for |
|---|---|---|---|
| Tiny | 75 MB | very fast | quick drafts, very clear speech |
| Base | 145 MB | fast | clear speech |
| **Small** | 485 MB | about 4x faster than the audio | **most videos** |
| Medium | 1.5 GB | about as fast as the audio | accents, background noise |
| Turbo | 1.6 GB | about as fast as the audio | near-best accuracy (cannot translate) |
| Large | 3.1 GB | slower than the audio | the best accuracy |

Speeds are rough guesses: they depend on your computer. An NVIDIA graphics card makes it much faster
(a "Use my NVIDIA graphics card" option appears when one is found; it needs the CUDA libraries installed).

## Tips for better results

- If the language guess is wrong, choose the language yourself.
- Keep "Skip silence and noise" ticked for music or noisy videos: it stops invented words in quiet parts.
- Names, brands and unusual words are the most common mistakes: fix them in the table before saving.
- Whisper writes what it hears. It does not know who is speaking (no speaker names).

## Command line (optional)

```
python -m sayscript models
python -m sayscript download small
python -m sayscript transcribe movie.mp4 -m small -l en -f srt,vtt,txt
```

## Project files

- `sayscript/subtitles.py` - turns words with times into subtitles, writes srt / vtt / txt. No window, no AI.
- `sayscript/media.py` - reads the sound out of audio and video files.
- `sayscript/models.py` - the list of speech models and the resumable download.
- `sayscript/engine.py` - the transcriber (sound in, subtitles out) and saving.
- `sayscript/ui.py`, `sayscript/theme.py` - the window and dark mode.
- `sayscript/cli.py` - the command-line version.
- `tests/` - automated tests (`pip install -r requirements-dev.txt`, then `python -m pytest`).

Speech models: Whisper by OpenAI (MIT licence), converted for [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
