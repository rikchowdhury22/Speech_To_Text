import sys
import subprocess
from pathlib import Path
from faster_whisper import WhisperModel


def to_wav_16k_mono(input_path: Path, out_path: Path) -> None:
    """
    Convert any input audio to 16kHz mono WAV + apply light denoise + loudness normalization.
    This improves low-volume Hindi/Hinglish accuracy materially.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Audio cleanup chain:
    # - highpass/lowpass: remove rumble + harsh hiss
    # - afftdn: simple denoise
    # - loudnorm: normalize loudness so quiet speech becomes audible
    audio_filter = "highpass=f=120,lowpass=f=3800,afftdn=nf=-25,dynaudnorm=f=150:g=10,alimiter=limit=0.95"

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-vn",
        "-af",
        audio_filter,
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def format_ts(seconds: float) -> str:
    # HH:MM:SS.mmm
    ms = int((seconds - int(seconds)) * 1000)
    s = int(seconds)
    hh = s // 3600
    mm = (s % 3600) // 60
    ss = s % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}.{ms:03d}"


def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <audio_file_path>")
        sys.exit(1)

    audio_in = Path(sys.argv[1]).resolve()
    if not audio_in.exists():
        print(f"File not found: {audio_in}")
        sys.exit(1)

    wav_path = Path("work") / f"{audio_in.stem}_clean_16k_mono.wav"
    to_wav_16k_mono(audio_in, wav_path)

    # Model size: start with "small" or "medium" depending on GPU.
    # For higher accuracy on Hindi/Hinglish, medium/large-v3 is better.
    model_size = "large-v3"
    model = WhisperModel(model_size, device="cuda", compute_type="float16")

    segments, info = model.transcribe(
        str(wav_path),
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=200,
            speech_pad_ms=500,
        ),
        chunk_length=15,
        beam_size=10,
        best_of=10,
        temperature=[0.0, 0.2, 0.4],
        no_speech_threshold=0.0,
        log_prob_threshold=-5.0,
        compression_ratio_threshold=2.8,
        condition_on_previous_text=False,
        word_timestamps=True,  # debugging accuracy; you can turn off later
    )

    print(f"Detected language: {info.language} (prob={info.language_probability:.2f})")

    out_txt = Path("outputs") / f"{audio_in.stem}.txt"
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    with out_txt.open("w", encoding="utf-8") as f:
        for seg in segments:
            line = (
                f"[{format_ts(seg.start)} --> {format_ts(seg.end)}] {seg.text.strip()}"
            )
            f.write(line + "\n")

    print(f"Saved transcript: {out_txt}")


if __name__ == "__main__":
    main()
