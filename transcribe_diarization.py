import sys
import subprocess
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import re
import os
import json
import dataclasses
from collections import Counter

from faster_whisper import WhisperModel
from pyannote.audio import Pipeline


# -----------------------------
# CONFIG (tune here, not everywhere)
# -----------------------------

# Gap repair
MIN_GAP_S = 1.0  # detect missing windows >= this
GAP_PAD_S = 0.50  # extraction padding around gaps (keeps context)
STRICT_INSIDE_GAP = True  # prevent overlap duplication
TOP_REPAIRS_PER_GAP = 3  # how many repair candidates to keep per gap

# Diarization model (requires HF_TOKEN and access accepted on HF)
DIAR_MODEL = "pyannote/speaker-diarization-3.1"

# Diarization smoothing / stability
MIN_DIAR_SEG_S = 0.12  # drop diar segments shorter than this (too tiny)
MERGE_GAP_S = 0.35  # merge adjacent diar segments of same speaker if gap <= this
PAD_DIAR_S = 0.12  # pad diar segments left/right (helps word assignment)
WORD_CENTER_ASSIGN = (
    False  # False = overlap-based assignment (safer with overlap speech)
)

# Speakerwise text merge
MERGE_TEXT_GAP_S = 0.70  # merge adjacent text rows of same speaker if gap <= this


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
# Diarization (pyannote)
# -----------------------------
def diarize_speakers(wav_path: Path, out_json: Path) -> None:
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is not set. Add export HF_TOKEN='hf_...' in ~/.bashrc and run: source ~/.bashrc"
        )

    pipeline = Pipeline.from_pretrained(DIAR_MODEL, token=hf_token)
    diarize_output = pipeline(str(wav_path))

    # Extract an Annotation-like object that supports itertracks(yield_label=True)
    annotation = None

    # Case A: dict-like output
    if isinstance(diarize_output, dict):
        for key in ("annotation", "diarization", "hypothesis"):
            if key in diarize_output and hasattr(diarize_output[key], "itertracks"):
                annotation = diarize_output[key]
                break

    # Case B: dataclass output (common with recent pyannote)
    if annotation is None and dataclasses.is_dataclass(diarize_output):
        for f in dataclasses.fields(diarize_output):
            val = getattr(diarize_output, f.name, None)
            if val is None:
                continue
            if hasattr(val, "itertracks"):
                annotation = val
                break
            if isinstance(val, dict):
                for key in ("annotation", "diarization", "hypothesis"):
                    if key in val and hasattr(val[key], "itertracks"):
                        annotation = val[key]
                        break
            if annotation is not None:
                break

    # Case C: attribute output (older versions)
    if annotation is None:
        for attr in ("annotation", "diarization", "hypothesis"):
            if hasattr(diarize_output, attr):
                val = getattr(diarize_output, attr)
                if hasattr(val, "itertracks"):
                    annotation = val
                    break

    if annotation is None:
        field_names = (
            [f.name for f in dataclasses.fields(diarize_output)]
            if dataclasses.is_dataclass(diarize_output)
            else []
        )
        raise TypeError(
            f"Could not locate Annotation inside diarization output type={type(diarize_output)}. "
            f"dataclass_fields={field_names}"
        )

    segments = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        segments.append(
            {
                "speaker": str(speaker),
                "start": float(turn.start),
                "end": float(turn.end),
            }
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_diarization_json(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError("Diarization JSON must be a list of segments.")
    # normalize keys
    out = []
    for x in data:
        out.append(
            {
                "speaker": str(x["speaker"]),
                "start": float(x["start"]),
                "end": float(x["end"]),
            }
        )
    out.sort(key=lambda d: (d["start"], d["end"]))
    return out


def smooth_diarization(diar: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    - pad segments slightly to help word assignment
    - drop very tiny segments (often junk)
    - merge same-speaker segments if gap is small
    """
    if not diar:
        return diar

    # pad
    padded = []
    for s in diar:
        st = max(0.0, s["start"] - PAD_DIAR_S)
        en = max(st, s["end"] + PAD_DIAR_S)
        if (en - st) >= MIN_DIAR_SEG_S:
            padded.append({"speaker": s["speaker"], "start": st, "end": en})

    if not padded:
        return []

    # merge
    merged = [padded[0]]
    for cur in padded[1:]:
        prev = merged[-1]
        if (
            cur["speaker"] == prev["speaker"]
            and (cur["start"] - prev["end"]) <= MERGE_GAP_S
        ):
            prev["end"] = max(prev["end"], cur["end"])
        else:
            merged.append(cur)

    return merged


def build_speaker_map(diar: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    Map SPEAKER_00 -> Speaker 1, SPEAKER_01 -> Speaker 2, etc.
    Deterministic: order by first appearance time.
    """
    first_time: Dict[str, float] = {}
    for seg in diar:
        sp = seg["speaker"]
        first_time.setdefault(sp, seg["start"])

    speakers_sorted = sorted(first_time.items(), key=lambda kv: kv[1])
    mapping = {}
    for idx, (spk, _t) in enumerate(speakers_sorted, start=1):
        mapping[spk] = f"Speaker {idx}"
    return mapping


# -----------------------------
# Gap logic + candidate scoring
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


def in_any_gap(t: float, gaps: List[Tuple[float, float]]) -> bool:
    for gs, ge in gaps:
        if gs <= t <= ge:
            return True
    return False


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

    rep_penalty = min(1.0, (most - 1) / 6.0)  # most=1 => 0, most=7 => 1
    diversity = min(1.0, unique_ratio / 0.6)  # 0.6+ is good

    return max(0.0, 0.6 * diversity - 0.4 * rep_penalty)


def ascii_ratio(text: str) -> float:
    if not text:
        return 1.0
    return sum(1 for c in text if ord(c) < 128) / len(text)


def candidate_quality(text: str) -> float:
    """
    Score a candidate repair text.
    Higher = better.
    """
    t = text.strip()
    if not t:
        return -1.0

    # Penalize short ASCII fillers (English drift)
    ar = ascii_ratio(t)
    if ar > 0.90 and len(t) < 40:
        return -0.5

    rep = repetition_score(t)
    words = tokenize(t)
    length_bonus = min(1.0, len(words) / 10.0)

    return 0.65 * rep + 0.35 * length_bonus


# -----------------------------
# Whisper passes
# -----------------------------
def transcribe_baseline(model: WhisperModel, wav_path: Path):
    return model.transcribe(
        str(wav_path),
        language="hi",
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
    return model.transcribe(
        str(wav_path),
        language="hi",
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
# Words + speaker assignment
# -----------------------------
def flatten_words(segments) -> List[Dict[str, Any]]:
    """
    Pull word timestamps from faster-whisper segments into a flat list.
    """
    out: List[Dict[str, Any]] = []
    for seg in segments:
        ws = getattr(seg, "words", None)
        if not ws:
            continue
        for w in ws:
            ww = (w.word or "").strip()
            if not ww:
                continue
            out.append(
                {
                    "start": float(w.start),
                    "end": float(w.end),
                    "word": ww,
                }
            )
    out.sort(key=lambda x: x["start"])
    return out


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    lo = max(a0, b0)
    hi = min(a1, b1)
    return max(0.0, hi - lo)


def pick_speaker_for_word(
    w: Dict[str, Any], diar: List[Dict[str, Any]]
) -> Optional[str]:
    ws, we = w["start"], w["end"]
    center = (ws + we) / 2.0

    if WORD_CENTER_ASSIGN:
        # Assign by center point
        for seg in diar:
            if seg["start"] <= center <= seg["end"]:
                return seg["speaker"]
        return None

    # Assign by maximum overlap
    best_spk = None
    best_ov = 0.0
    for seg in diar:
        ov = overlap(ws, we, seg["start"], seg["end"])
        if ov > best_ov:
            best_ov = ov
            best_spk = seg["speaker"]
    return best_spk


def assign_words_to_speakers(
    words: List[Dict[str, Any]],
    diar: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Returns rows: {speaker, start, end, text}
    """
    rows: List[Dict[str, Any]] = []

    cur_speaker = None
    cur_start = None
    cur_end = None
    cur_text_parts: List[str] = []

    def flush():
        nonlocal cur_speaker, cur_start, cur_end, cur_text_parts
        if cur_speaker is None or cur_start is None or cur_end is None:
            return
        text = " ".join(cur_text_parts).strip()
        if text:
            rows.append(
                {
                    "speaker": cur_speaker,
                    "start": cur_start,
                    "end": cur_end,
                    "text": text,
                }
            )
        cur_speaker = None
        cur_start = None
        cur_end = None
        cur_text_parts = []

    for w in words:
        spk = pick_speaker_for_word(w, diar)
        if spk is None:
            # word not assigned -> treat as separator
            flush()
            continue

        ws, we, ww = w["start"], w["end"], w["word"]

        if cur_speaker is None:
            cur_speaker = spk
            cur_start = ws
            cur_end = we
            cur_text_parts = [ww]
            continue

        # Merge if same speaker and time gap is small
        if spk == cur_speaker and (ws - float(cur_end)) <= MERGE_TEXT_GAP_S:
            cur_end = max(float(cur_end), we)
            cur_text_parts.append(ww)
        else:
            flush()
            cur_speaker = spk
            cur_start = ws
            cur_end = we
            cur_text_parts = [ww]

    flush()
    return rows


# -----------------------------
# Main
# -----------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe_exp.py <audio_file_path>")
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

    # 1) Diarization
    diar_json = out_dir / f"{audio_in.stem}_diarization.json"
    diarize_speakers(wav_path, diar_json)
    print(f"Saved diarization: {diar_json}")

    diar_raw = load_diarization_json(diar_json)
    diar = smooth_diarization(diar_raw)
    speaker_map = build_speaker_map(diar)

    # 2) Whisper model
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")

    # ---------- Baseline pass ----------
    segments_iter, info = transcribe_baseline(model, wav_path)
    base_segments = list(segments_iter)

    print(f"Detected language: {info.language} (prob={info.language_probability:.2f})")

    gaps = find_gaps(base_segments, min_gap_s=MIN_GAP_S)

    # Baseline words
    base_words = flatten_words(base_segments)

    # ---------- Gap repair with scoring (text + words) ----------
    repaired_all: List[Tuple[float, float, str, float]] = []
    repair_words: List[Dict[str, Any]] = []

    for i, (gap_start, gap_end) in enumerate(gaps, start=1):
        seg_start = max(0.0, gap_start - GAP_PAD_S)
        seg_end = gap_end + GAP_PAD_S

        raw_gap_wav = (
            work_dir / f"{audio_in.stem}_gap_{i}_{seg_start:.2f}_{seg_end:.2f}.wav"
        )
        extract_wav_segment(wav_path, raw_gap_wav, seg_start, seg_end)

        g_iter, _ = transcribe_gap_repair(model, raw_gap_wav)

        # collect candidates (text) + collect repair words
        candidates: List[Tuple[float, float, str, float]] = []
        gap_segments = list(g_iter)

        # capture repair words from these gap segments
        for seg in gap_segments:
            ws = getattr(seg, "words", None)
            if not ws:
                continue
            for w in ws:
                ww = (w.word or "").strip()
                if not ww:
                    continue
                rs = float(w.start) + seg_start
                re_ = float(w.end) + seg_start
                center = (rs + re_) / 2.0
                if gap_start <= center <= gap_end:
                    repair_words.append({"start": rs, "end": re_, "word": ww})

        # scoring candidates text
        for seg in gap_segments:
            rs = float(seg.start) + seg_start
            re_ = float(seg.end) + seg_start
            text = seg.text.strip()

            if not text:
                continue

            if STRICT_INSIDE_GAP:
                # keep only segments fully inside gap
                if rs < gap_start or re_ > gap_end:
                    continue
            else:
                # soft overlap
                if re_ < gap_start - 0.1 or rs > gap_end + 0.1:
                    continue

            score = candidate_quality(text)
            if score > 0.05:
                candidates.append((rs, re_, text, score))

        candidates.sort(key=lambda x: x[3], reverse=True)
        candidates = candidates[:TOP_REPAIRS_PER_GAP]
        repaired_all.extend(candidates)

    # ---------- Merge text transcript (baseline + repairs) ----------
    base_out = [
        (float(s.start), float(s.end), s.text.strip())
        for s in base_segments
        if s.text.strip()
    ]

    def inside_any_gap(s: float, e: float) -> bool:
        for gs, ge in gaps:
            if s >= gs and e <= ge:
                return True
        return False

    merged = [x for x in base_out if not inside_any_gap(x[0], x[1])]
    merged.extend([(s, e, t) for (s, e, t, _sc) in repaired_all])
    merged.sort(key=lambda x: x[0])

    # light dedupe exact repeats back-to-back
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
    print(f"Saved final transcript: {final_txt}")

    # ---------- Build speakerwise from baseline words (excluding gaps) + repair words ----------
    filtered_base_words = []
    for w in base_words:
        center = (w["start"] + w["end"]) / 2.0
        if not in_any_gap(center, gaps):
            filtered_base_words.append(w)

    all_words = filtered_base_words + repair_words
    all_words.sort(key=lambda x: x["start"])

    speaker_rows = assign_words_to_speakers(all_words, diar)

    speaker_txt = out_dir / f"{audio_in.stem}_speakerwise.txt"
    with speaker_txt.open("w", encoding="utf-8") as f:
        for row in speaker_rows:
            spk = speaker_map.get(row["speaker"], row["speaker"])
            f.write(
                f"[{format_ts(row['start'])} --> {format_ts(row['end'])}] {spk}: {row['text']}\n"
            )

    print(f"Saved speakerwise: {speaker_txt}")


if __name__ == "__main__":
    main()
