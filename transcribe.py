import sys
import subprocess
from pathlib import Path
from typing import List, Tuple
import re
from collections import Counter

from faster_whisper import WhisperModel

# -----------------------------
# CONFIG (tune here, not everywhere)
# -----------------------------

MIN_GAP_S = 1.0  # detect missing windows >= this
GAP_PAD_S = 0.50  # extraction padding around gaps (keeps context)
STRICT_INSIDE_GAP = True  # prevent overlap duplication

# How many repair candidates to keep per gap after scoring
TOP_REPAIRS_PER_GAP = 3


# -----------------------------
# Utilities
# -----------------------------
def run(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)


def format_ts(seconds: float) -> str:
    ms = int((seconds - int(seconds)) * 1000)
    s = int(seconds)
    hh = s // 3600
    mm = (s % 3600) // 60
    ss = s % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}.{ms:03d}"


def to_wav_16k_mono(input_path: Path, out_path: Path) -> None:
    """
    Telephony-friendly cleanup:
    - band-limit to speech band (120..3800) to reduce shrill transients
    - denoise (afftdn)
    - gentle dynamic norm (dynaudnorm)
    - limiter to avoid clipping
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
    run(cmd)


def extract_wav_segment(
    src_wav: Path, out_wav: Path, start_s: float, end_s: float
) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start_s:.3f}",
        "-to",
        f"{end_s:.3f}",
        "-i",
        str(src_wav),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(out_wav),
    ]
    run(cmd)


# -----------------------------
# Gap logic
# -----------------------------
def find_gaps(segments, min_gap_s: float = MIN_GAP_S) -> List[Tuple[float, float]]:
    segs = sorted(
        [(float(s.start), float(s.end)) for s in segments], key=lambda x: x[0]
    )
    gaps: List[Tuple[float, float]] = []
    for (prev_s, prev_e), (cur_s, cur_e) in zip(segs, segs[1:]):
        gap = cur_s - prev_e
        if gap >= min_gap_s:
            gaps.append((prev_e, cur_s))
    return gaps


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def repetition_score(text: str) -> float:
    """
    1.0 = no repetition, 0.0 = awful repetition
    """
    words = tokenize(text)
    if not words:
        return 0.0
    counts = Counter(words)
    most = counts.most_common(1)[0][1]
    unique_ratio = len(counts) / max(1, len(words))

    # Penalize heavy repetition
    rep_penalty = min(1.0, (most - 1) / 6.0)  # most=1 => 0, most=7 => 1
    # Reward diversity
    diversity = min(1.0, unique_ratio / 0.6)  # unique_ratio 0.6+ is good

    return max(0.0, 0.6 * diversity - 0.4 * rep_penalty)


def ascii_ratio(text: str) -> float:
    if not text:
        return 1.0
    return sum(1 for c in text if ord(c) < 128) / len(text)


def candidate_quality(text: str) -> float:
    """
    Score a candidate repair text.
    Higher = better.
    Blocks obvious hallucination patterns without being too aggressive.
    """
    t = text.strip()
    if not t:
        return -1.0

    # Penalize short ASCII-only fillers (English drift)
    ar = ascii_ratio(t)
    if ar > 0.90 and len(t) < 40:
        return -0.5

    # Penalize extreme repetition, but don’t hard-reject mild repetition
    rep = repetition_score(t)

    # Encourage “non-trivial” content length
    words = tokenize(t)
    length_bonus = min(1.0, len(words) / 10.0)  # saturates at 10 words

    # Final score
    return 0.65 * rep + 0.35 * length_bonus


# -----------------------------
# Whisper passes
# -----------------------------
def transcribe_baseline(model: WhisperModel, wav_path: Path):
    return model.transcribe(
        str(wav_path),
        # language="hi",
        task="transcribe",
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
        word_timestamps=True,
    )


def transcribe_gap_repair(model: WhisperModel, wav_path: Path):
    """
    Repair is conservative to avoid hallucination loops.
    We rely on scoring + top-k selection for coverage.
    """
    return model.transcribe(
        str(wav_path),
        # language="hi",
        task="transcribe",
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=150,
            speech_pad_ms=800,
        ),
        chunk_length=10,
        beam_size=5,
        best_of=1,
        temperature=0.0,
        no_speech_threshold=0.0,
        log_prob_threshold=-5.0,
        compression_ratio_threshold=2.8,
        condition_on_previous_text=False,
        word_timestamps=True,
    )


# -----------------------------
# Main
# -----------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <audio_file_path>")
        sys.exit(1)

    audio_in = Path(sys.argv[1]).resolve()
    if not audio_in.exists():
        print(f"File not found: {audio_in}")
        sys.exit(1)

    work_dir = Path("work")
    out_dir = Path("outputs")
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    wav_path = work_dir / f"{audio_in.stem}_clean_16k_mono.wav"
    to_wav_16k_mono(audio_in, wav_path)

    model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    # ---------- Baseline pass ----------
    segments_iter, info = transcribe_baseline(model, wav_path)
    base_segments = list(segments_iter)

    print(f"Detected language: {info.language} (prob={info.language_probability:.2f})")

    gaps = find_gaps(base_segments, min_gap_s=MIN_GAP_S)

    # ---------- Gap repair with scoring ----------
    repaired_all: List[Tuple[float, float, str, float]] = []

    for i, (gap_start, gap_end) in enumerate(gaps, start=1):
        seg_start = max(0.0, gap_start - GAP_PAD_S)
        seg_end = gap_end + GAP_PAD_S

        raw_gap_wav = (
            work_dir / f"{audio_in.stem}_gap_{i}_{seg_start:.2f}_{seg_end:.2f}.wav"
        )
        extract_wav_segment(wav_path, raw_gap_wav, seg_start, seg_end)

        g_iter, _ = transcribe_gap_repair(model, raw_gap_wav)

        candidates: List[Tuple[float, float, str, float]] = []
        for s in g_iter:
            rs = float(s.start) + seg_start
            re_ = float(s.end) + seg_start
            text = s.text.strip()

            if not text:
                continue

            # Prevent overlap duplication: accept only inside the actual gap
            if STRICT_INSIDE_GAP:
                if rs < gap_start or re_ > gap_end:
                    continue
            else:
                # Soft accept with tiny slack
                if re_ < gap_start - 0.1 or rs > gap_end + 0.1:
                    continue

            score = candidate_quality(text)
            # Don’t hard-reject: just require not awful
            if score > 0.05:
                candidates.append((rs, re_, text, score))

        # Keep top candidates for this gap
        candidates.sort(key=lambda x: x[3], reverse=True)
        candidates = candidates[:TOP_REPAIRS_PER_GAP]

        repaired_all.extend(candidates)

    # ---------- Merge ----------
    base_out = [
        (float(s.start), float(s.end), s.text.strip())
        for s in base_segments
        if s.text.strip()
    ]

    # Remove any base segments that lie fully inside a gap (usually none, but safe)
    def inside_any_gap(s: float, e: float) -> bool:
        for gs, ge in gaps:
            if s >= gs and e <= ge:
                return True
        return False

    merged = [x for x in base_out if not inside_any_gap(x[0], x[1])]
    merged.extend([(s, e, t) for (s, e, t, _sc) in repaired_all])
    merged.sort(key=lambda x: x[0])

    # Optional: light dedupe for exact repeats back-to-back
    deduped = []
    prev_t = None
    for s, e, t in merged:
        if prev_t is not None and t == prev_t:
            continue
        deduped.append((s, e, t))
        prev_t = t

    final_txt = out_dir / f"{audio_in.stem}.txt"
    with final_txt.open("w", encoding="utf-8") as f:
        for s, e, t in deduped:
            f.write(f"[{format_ts(s)} --> {format_ts(e)}] {t}\n")

    print(f"Saved final: {final_txt}")


if __name__ == "__main__":
    main()
