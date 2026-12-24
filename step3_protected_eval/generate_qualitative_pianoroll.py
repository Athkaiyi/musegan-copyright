#!/usr/bin/env python3
"""Generate qualitative piano-roll comparison figure for paper."""

import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pretty_midi
from matplotlib.patches import Rectangle


PROJECT_ROOT = Path("/gpfs/work/int/yuxuanliu2204/Group_1_MuseGAN")
GEN_ROOT = Path(os.environ.get("MUSEGAN_STEP2_ROOT", str(PROJECT_ROOT / "step2_generation_eval"))) / "generated"
OUT_DIR = Path(os.environ.get("MUSEGAN_STEP3_ROOT", str(PROJECT_ROOT / "step3_protected_eval"))) / "figures"
OUT_PDF = OUT_DIR / "qualitative_pianoroll_examples.pdf"
OUT_PNG = OUT_DIR / "qualitative_pianoroll_examples.png"

# Suggested columns: Group 2 / 5 / 10 / 16.
TARGETS = [
    ("Group 2", "exp_db_pc_p0", "clean protected"),
    ("Group 5", "exp_db_pc_pp_p10", "mixed poisoning (default trigger)"),
    ("Group 10", "exp_db_pp_p20", "poison-only high ratio"),
    ("Group 16", "exp_db_pc_pp_p10_t100_n10", "strong trigger variant"),
]

TRACK_COLORS = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e"]


def midi_files(exp_name: str) -> List[Path]:
    midi_dir = GEN_ROOT / exp_name / "midi"
    files = sorted(list(midi_dir.glob("*.mid")) + list(midi_dir.glob("*.midi")))
    return files


def read_note_summary(path: Path) -> Tuple[int, float]:
    try:
        pm = pretty_midi.PrettyMIDI(str(path))
    except Exception:
        return 0, 0.0
    total_notes = sum(len(inst.notes) for inst in pm.instruments)
    duration = float(pm.get_end_time()) if pm.instruments else 0.0
    return total_notes, duration


def select_representative(files: List[Path]) -> Path:
    """Select a median-note-count sample (deterministic)."""
    stats = []
    for p in files:
        n_notes, dur = read_note_summary(p)
        if n_notes > 0 and dur > 0:
            stats.append((n_notes, p))
    if not stats:
        return files[0]
    stats.sort(key=lambda x: x[0])
    return stats[len(stats) // 2][1]


def extract_notes(pm: pretty_midi.PrettyMIDI) -> List[Dict]:
    notes = []
    for t, inst in enumerate(pm.instruments):
        for n in inst.notes:
            notes.append(
                {
                    "track": t,
                    "start": float(n.start),
                    "end": float(n.end),
                    "pitch": int(n.pitch),
                }
            )
    notes.sort(key=lambda x: (x["start"], x["pitch"]))
    return notes


def densest_window(notes: List[Dict], win_sec: float = 2.0) -> Tuple[float, float]:
    if not notes:
        return 0.0, win_sec
    starts = np.array([n["start"] for n in notes], dtype=np.float32)
    end_time = max(n["end"] for n in notes)
    if end_time <= win_sec:
        return 0.0, end_time
    grid = np.arange(0.0, max(0.0, end_time - win_sec), 0.25)
    best_s, best_c = 0.0, -1
    for s in grid:
        e = s + win_sec
        c = int(np.sum((starts >= s) & (starts < e)))
        if c > best_c:
            best_c, best_s = c, float(s)
    return best_s, best_s + win_sec


def make_panel(ax, notes: List[Dict], title: str, subtitle: str, filename: str) -> None:
    if not notes:
        ax.text(0.5, 0.5, "No notes", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    hi_s, hi_e = densest_window(notes, win_sec=2.0)
    # Show an 8-second window around highlight for readability.
    x0 = max(0.0, hi_s - 1.0)
    x1 = x0 + 8.0
    max_end = max(n["end"] for n in notes)
    if x1 > max_end:
        x1 = max_end
        x0 = max(0.0, x1 - 8.0)

    vis = [n for n in notes if n["end"] >= x0 and n["start"] <= x1]
    if not vis:
        vis = notes
        x0, x1 = 0.0, min(8.0, max_end)

    pitches = [n["pitch"] for n in vis]
    y0 = max(21, min(pitches) - 3)
    y1 = min(108, max(pitches) + 3)

    # Highlight region.
    ax.axvspan(max(x0, hi_s), min(x1, hi_e), color="#f4a261", alpha=0.20, lw=0)

    for n in vis:
        s = max(n["start"], x0)
        e = min(n["end"], x1)
        if e <= s:
            continue
        color = TRACK_COLORS[n["track"] % len(TRACK_COLORS)]
        rect = Rectangle((s, n["pitch"] - 0.45), e - s, 0.9, facecolor=color, edgecolor=color, lw=0)
        ax.add_patch(rect)

    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pitch")
    ax.grid(alpha=0.20, axis="x")
    ax.set_title(f"{title}: {subtitle}\n{filename}", fontsize=9)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.6), sharey=False)

    for ax, (group, exp, subtitle) in zip(axes, TARGETS):
        files = midi_files(exp)
        if not files:
            ax.text(0.5, 0.5, f"Missing MIDI\n{exp}", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(group)
            continue
        selected = select_representative(files)
        pm = pretty_midi.PrettyMIDI(str(selected))
        notes = extract_notes(pm)
        make_panel(ax, notes, group, subtitle, selected.name)

    fig.suptitle("Qualitative piano-roll examples from representative groups", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=250)
    plt.close(fig)

    print(f"Wrote: {OUT_PDF}")
    print(f"Wrote: {OUT_PNG}")


if __name__ == "__main__":
    main()
