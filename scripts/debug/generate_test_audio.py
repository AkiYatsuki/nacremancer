#!/usr/bin/env python3
"""Generate test clips with the project's Fish Audio settings.

Mirrors the voice path in ``chat.py``/``nacremancer/nacremancer/voice/playback.py``: the same
``REFERENCE_ID`` voice and ``TTS_MODEL``, with inline emotion tags produced by
the tag formatter. Unlike the live pipeline this uses the one-shot ``convert``
endpoint, so each clip is a single self-contained mp3.

Every source line is rendered once per emotion in ``EMOTIONS`` so the clips can
be A/B'd for how strongly the emotion tags change delivery. A pure-silence mp3
is also produced (via ffmpeg) as a negative control for playback/detection.

Output defaults to ``tmp/test_audio/`` (gitignored) deliberately: these are
throwaway fixtures, not part of Ani's real data.

Run with the project venv:

    .venv/bin/python scripts/debug/generate_test_audio.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fishaudio import FishAudio  # noqa: E402
from fishaudio.utils import save  # noqa: E402

from nacremancer.voice.fish_audio.stream import (  # noqa: E402
    REFERENCE_ID,
    TTS_MODEL,
)

# ``(language, slug, text)``. Text is untagged; the emotion tag is prepended at
# synthesis time so each line can be rendered with contrasting delivery.
SAMPLES: list[tuple[str, str, str]] = [
    ("zh", "short_greeting", "你回来啦，今天过得怎么样？"),
    (
        "zh",
        "medium_reflection",
        "我刚刚把那首曲子又听了一遍，忽然觉得，有些事情慢一点也没关系。",
    ),
    (
        "zh",
        "long_soothing",
        "别急，先把手里的事情做完，我一直在这儿。等你忙完了，我们慢慢说。",
    ),
    ("en", "short_greeting", "Oh, you're back! How was your day?"),
    (
        "en",
        "medium_reflection",
        "I listened to that song again just now, and somehow it felt okay to "
        "take things a little slower.",
    ),
    (
        "en",
        "long_soothing",
        "Don't rush. Finish what's in your hands first, I'll be right here. "
        "When you're done, we can talk.",
    ),
]

# Deliberately far apart on the arousal/valence axes so the delivery change is
# obvious rather than a subtle shade.
EMOTIONS: list[tuple[str, str]] = [
    ("happy", "[happy]"),
    ("sad", "[sad]"),
    ("angry", "[angry]"),
]


def load_env(path: Path = ROOT / ".env") -> None:
    """Minimal ``.env`` loader (the project has no python-dotenv dependency)."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def make_silence(target: Path, seconds: float) -> None:
    """Write a silent mono mp3 of ``seconds`` via ffmpeg."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-t",
            f"{seconds:g}",
            "-acodec",
            "libmp3lame",
            "-q:a",
            "9",
            str(target),
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "tmp" / "test_audio",
        help="Output directory (default: tmp/test_audio)",
    )
    parser.add_argument(
        "--silence-seconds",
        type=float,
        default=3.0,
        help="Duration of the silence control clip (default: 3.0)",
    )
    args = parser.parse_args()

    load_env()
    if not os.environ.get("FISH_API_KEY"):
        print("FISH_API_KEY is not set (checked env and .env)", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    client = FishAudio()

    index = 0
    jobs = [
        (lang, slug, text, emo, tag)
        for lang, slug, text in SAMPLES
        for emo, tag in EMOTIONS
    ]
    total = len(jobs)
    for lang, slug, text, emotion, tag in jobs:
        index += 1
        target = args.out / f"{index:02d}_{lang}_{slug}_{emotion}.mp3"
        tagged = f"{tag} {text}"
        print(f"[{index}/{total}] {target.name}: {tagged}")
        audio = client.tts.convert(
            text=tagged,
            reference_id=REFERENCE_ID,
            model=TTS_MODEL,
            latency="balanced",
            format="mp3",
        )
        save(audio, str(target))
        print(f"    written {len(audio)} bytes")

    silence = args.out / f"00_silence_{args.silence_seconds:g}s.mp3"
    make_silence(silence, args.silence_seconds)
    print(f"[silence] {silence.name}: {silence.stat().st_size} bytes")

    print(f"Done -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
