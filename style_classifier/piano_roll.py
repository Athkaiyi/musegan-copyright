"""把 MIDI 转成与 collect_data 相同网格的五轨钢琴卷。

网格：4 小节、每小节 48 步、音高 24..107、音轨顺序
drum, bass, guitar, string, piano。不修改 collect_data.py，只调用它的乐器族判定。
"""
import sys
from pathlib import Path

import numpy as np
from pypianoroll import Multitrack

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from collect_data import check_which_family  # noqa: E402

BARS = 4
STEPS_PER_BAR = 48
BEAT_RESOLUTION = 12
PITCH_LOW = 24
PITCH_HIGH = 108
N_PITCH = PITCH_HIGH - PITCH_LOW
N_TRACKS = 5
PHRASE_STEPS = BARS * STEPS_PER_BAR


def _family_index(track):
    active = check_which_family(track)
    found = np.where(active)[0]
    if len(found) == 0:
        return None
    return int(found[0])


def _clip_roll(pianoroll, length):
    width = pianoroll.shape[1]
    out = np.zeros((length, width), dtype=bool)
    n = min(length, pianoroll.shape[0])
    if n > 0:
        out[:n] = pianoroll[:n] > 0
    return out


def midi_to_time_roll(path, trust_order=False):
    """返回 (T, 84, 5) 的 bool 钢琴卷，T 为原始分辨率下的步数。

    trust_order 只用于 MuseGAN 生成的固定五轨文件。真实 LMD 即使用好
    五条音轨，也按 collect_data.check_which_family 合并。
    """
    multitrack = Multitrack(str(path), beat_resolution=BEAT_RESOLUTION)
    lengths = [track.pianoroll.shape[0] for track in multitrack.tracks]
    length = max(lengths) if lengths else 0
    if length <= 0:
        return np.zeros((0, N_PITCH, N_TRACKS), dtype=bool)
    rolls = [np.zeros((length, 128), dtype=bool) for _ in range(N_TRACKS)]
    use_order = bool(trust_order) and len(multitrack.tracks) == N_TRACKS
    for index, track in enumerate(multitrack.tracks):
        if use_order:
            family = index
        else:
            family = _family_index(track)
        if family is None or family < 0 or family >= N_TRACKS:
            continue
        piece = _clip_roll(track.pianoroll, length)
        rolls[family] = np.logical_or(rolls[family], piece)
    stacked = np.stack([roll[:, PITCH_LOW:PITCH_HIGH] for roll in rolls], axis=-1)
    return stacked


def phrases_from_midi(path, max_phrases=8, rng=None, trust_order=False):
    """不重叠地切出若干 (4, 48, 84, 5) 片段。空片段丢掉。"""
    roll = midi_to_time_roll(path, trust_order=trust_order)
    n_phrases = roll.shape[0] // PHRASE_STEPS
    if n_phrases <= 0:
        return []
    picks = list(range(n_phrases))
    if max_phrases is not None and len(picks) > max_phrases:
        if rng is None:
            rng = np.random.RandomState(0)
        chosen = rng.choice(len(picks), size=max_phrases, replace=False)
        picks = [picks[int(i)] for i in sorted(chosen)]
    phrases = []
    for index in picks:
        start = index * PHRASE_STEPS
        piece = roll[start:start + PHRASE_STEPS]
        if not np.any(piece):
            continue
        phrases.append(piece.reshape(BARS, STEPS_PER_BAR, N_PITCH, N_TRACKS))
    return phrases


def apply_view(phrase, view):
    """view: all、piano、other。other 去掉钢琴轨，piano 只留钢琴轨。"""
    out = phrase.copy()
    if view == "all":
        return out
    if view == "piano":
        out[..., :4] = False
        return out
    if view == "other":
        out[..., 4] = False
        return out
    raise ValueError("view must be all, piano, or other")


def shuffle_piano_pitches(phrase, rng):
    """打乱钢琴轨音高，保留节奏和其它四轨。用作破坏对照。"""
    out = np.array(phrase, copy=True)
    order = rng.permutation(N_PITCH)
    out[..., 4] = out[:, :, order, 4]
    return out
