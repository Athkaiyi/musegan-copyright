"""对整首 MIDI 做有界限的扰动，用来保护原曲，而不是换成另一首。

旋律音符最多移动 1 个半音，鼓和落在 MuseGAN 音域外的音符只移动 1/12 拍。
指定频率的音符优先掩蔽。音符不增加、不删除，乐器轨保留，文件名保留。
文件名里的 MD5 仍然对应 data/musicbert/midi_genre_map.json 的 MASD 标签。

后续顺序：
1. 用本脚本写出扰动后的 MIDI。
2. 用 scripts/score_protect_style.py 比较同一首的干净版和扰动版。
3. 通过之后，再用 src/collect_data.py 把 MIDI 切成 MuseGAN 的五轨数组。
旧的插入旋律实现在 backup/poison_legacy_insert_motif/。
"""
import argparse
import json
import logging
import math
import os
import shutil

import pretty_midi
from tqdm import tqdm

LOG_FILE = "poison_data.log"
# collect_data 使用 beat_resolution=12。MusicBERT 每拍 16 个位置。
# 1/12 拍在 48 的整数倍 tick 上，两边的量化格子都能看见。
STEPS_PER_BEAT = 12
# collect_data 裁剪后保留 MIDI 音高 24..107。
PITCH_LOW = 24
PITCH_HIGH = 107

logger = logging.getLogger("poison_protect")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(file_handler)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(console_handler)
else:
    file_handler = None
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            file_handler = handler
            break


def pitch_to_hz(pitch):
    """MIDI 音高换成频率。A4 = 69 = 440 Hz。"""
    return 440.0 * (2.0 ** ((int(pitch) - 69) / 12.0))


def hz_to_pitch(hz):
    """频率收成最近的 MIDI 音高。"""
    if hz <= 0:
        raise ValueError("频率必须大于 0")
    return int(round(69.0 + 12.0 * math.log2(float(hz) / 440.0)))


def parse_int_list(text):
    if not text:
        return tuple()
    return tuple(int(piece) for piece in text.split(",") if piece.strip())


def parse_float_list(text):
    if not text:
        return tuple()
    return tuple(float(piece) for piece in text.split(",") if piece.strip())


def mask_pitch_set(mask_pitches, mask_hz):
    """要优先掩蔽的音高。频率先收成 MIDI 音高。"""
    pitches = set(int(pitch) for pitch in mask_pitches)
    for hz in mask_hz:
        pitches.add(hz_to_pitch(hz))
    return pitches


def seconds_per_beat_at(midi_data, time_sec):
    """取音符起点处的拍长，单位是秒。"""
    times, tempos = midi_data.get_tempo_changes()
    tempo = 120.0
    for change_time, bpm in zip(times, tempos):
        if float(change_time) <= float(time_sec) + 1e-9:
            tempo = float(bpm)
        else:
            break
    if tempo <= 0:
        tempo = 120.0
    return 60.0 / tempo


def note_rows(midi_data):
    """按时间、音高、乐器排定顺序。同一个种子会选中同一批音符。"""
    rows = []
    for instrument_index, instrument in enumerate(midi_data.instruments):
        for note in instrument.notes:
            if float(note.end) <= float(note.start):
                continue
            rows.append(
                (
                    float(note.start),
                    int(note.pitch),
                    int(instrument.program),
                    int(bool(instrument.is_drum)),
                    int(instrument_index),
                    note,
                    instrument,
                )
            )
    rows.sort(key=lambda row: row[:5])
    return rows


def evenly_spaced(count, take):
    """在整首曲子上均匀抽取，避免扰动挤在开头。"""
    if take <= 0 or count <= 0:
        return []
    if take >= count:
        return list(range(count))
    picked = []
    seen = set()
    for index in range(take):
        pos = min(count - 1, int((index + 0.5) * count / take))
        if pos not in seen:
            picked.append(pos)
            seen.add(pos)
    if len(picked) < take:
        for pos in range(count):
            if pos not in seen:
                picked.append(pos)
                seen.add(pos)
            if len(picked) >= take:
                break
    return picked


def choose_notes(rows, ratio, mask_pitches):
    """先掩蔽指定频率，剂量不够时再均匀抽其余音符。"""
    total = len(rows)
    budget = int(round(float(ratio) * total))
    budget = max(0, min(total, budget))
    if budget == 0:
        return []
    masked = [index for index, row in enumerate(rows) if row[1] in mask_pitches]
    others = [index for index, row in enumerate(rows) if row[1] not in mask_pitches]
    take_masked = min(budget, len(masked))
    chosen = [masked[index] for index in evenly_spaced(len(masked), take_masked)]
    take_rest = budget - len(chosen)
    chosen.extend(others[index] for index in evenly_spaced(len(others), take_rest))
    return chosen


def can_shift_pitch(pitch):
    return PITCH_LOW <= int(pitch) <= PITCH_HIGH


def shift_pitch(note, sign):
    """移动 1 个半音，并留在 collect_data 仍会保留的 24..107。"""
    pitch = int(note.pitch)
    if pitch <= PITCH_LOW:
        new_pitch = pitch + 1
    elif pitch >= PITCH_HIGH:
        new_pitch = pitch - 1
    else:
        new_pitch = pitch + (1 if sign >= 0 else -1)
    new_pitch = max(0, min(127, int(new_pitch)))
    if abs(new_pitch - pitch) != 1:
        return None
    note.pitch = new_pitch
    return pitch, new_pitch


def shift_time(note, seconds_per_beat_value, sign):
    """起止一起移动 1/12 拍，时值不变。起点已经贴住 0 时改为向后移。"""
    delta = float(seconds_per_beat_value) / STEPS_PER_BEAT
    duration = float(note.end) - float(note.start)
    if duration <= 0 or delta <= 0:
        return None
    old_start = float(note.start)
    first = 1 if sign >= 0 else -1
    for direction in (first, -first):
        new_start = old_start + direction * delta
        if new_start < -1e-8:
            continue
        if new_start < 0.0:
            new_start = 0.0
        if abs(new_start - old_start) < delta * 0.5:
            continue
        note.start = float(new_start)
        note.end = float(new_start + duration)
        return old_start, float(note.start)
    return None


def align_resolution(midi_data):
    """时间移动需要 tick 能被 12 和 16 整除。音符内部按秒保存，这里只改写盘格子。"""
    resolution = int(midi_data.resolution)
    if resolution % 48 == 0:
        return resolution, resolution
    midi_data.resolution = 480
    return resolution, 480


def perturb_midi(midi_data, ratio, mask_pitches, seed, save_edits=False):
    """只改选中的原有音符。鼓和音域外音符改时间，其余音符掩蔽音高。"""
    before_counts = [len(instrument.notes) for instrument in midi_data.instruments]
    rows = note_rows(midi_data)
    chosen = choose_notes(rows, ratio, mask_pitches)
    edits = []
    changed = 0
    masked = 0
    pitch_shifts = 0
    time_shifts = 0
    skipped = 0
    for order, row_index in enumerate(chosen):
        start, pitch, program, is_drum, _instrument_index, note, instrument = rows[row_index]
        sign = 1 if ((int(seed) + order + int(pitch)) % 2 == 0) else -1
        use_time = bool(instrument.is_drum) or (not can_shift_pitch(pitch))
        if use_time:
            moved = shift_time(note, seconds_per_beat_at(midi_data, start), sign)
            kind = "time"
        else:
            moved = shift_pitch(note, sign)
            kind = "pitch"
        if moved is None:
            skipped += 1
            continue
        changed += 1
        is_masked = int(pitch in mask_pitches)
        masked += is_masked
        if kind == "pitch":
            pitch_shifts += 1
        else:
            time_shifts += 1
        if save_edits:
            record = {
                "kind": kind,
                "program": int(program),
                "is_drum": int(is_drum),
                "masked": is_masked,
            }
            if kind == "pitch":
                record.update(
                    {
                        "old_pitch": int(moved[0]),
                        "new_pitch": int(moved[1]),
                        "hz_before": pitch_to_hz(moved[0]),
                        "hz_after": pitch_to_hz(moved[1]),
                        "start": float(note.start),
                    }
                )
            else:
                record.update(
                    {
                        "pitch": int(pitch),
                        "old_start": float(moved[0]),
                        "new_start": float(moved[1]),
                    }
                )
            edits.append(record)
    after_counts = [len(instrument.notes) for instrument in midi_data.instruments]
    if before_counts != after_counts:
        raise RuntimeError("扰动改变了音符个数或乐器轨")
    summary = {
        "notes": len(rows),
        "changed": changed,
        "masked": masked,
        "pitch_shifts": pitch_shifts,
        "time_shifts": time_shifts,
        "skipped": skipped,
        "instrument_note_counts": before_counts,
    }
    if save_edits:
        summary["edits"] = edits
    return summary


def song_id_from_path(path):
    """LMD-full 用文件名里的 MD5 对应 MASD 标签。"""
    return os.path.splitext(os.path.basename(path))[0]


def poison_midi_file(input_path, output_path, ratio, mask_pitches, seed, manifest, save_edits=False):
    """按音符比例扰动一首 MIDI。比例为 0 时原样复制。"""
    if not os.path.exists(input_path):
        logger.error("输入文件不存在: %s", input_path)
        return False
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    if float(ratio) <= 0.0:
        shutil.copy2(input_path, output_path)
        manifest.append(
            {
                "input": input_path,
                "output": output_path,
                "song_id": song_id_from_path(input_path),
                "ratio": 0.0,
                "changed": 0,
            }
        )
        return True
    try:
        midi_data = pretty_midi.PrettyMIDI(input_path)
    except Exception as exc:
        logger.error("无法加载 MIDI %s: %s", input_path, exc)
        return False
    rows = note_rows(midi_data)
    if midi_data.get_end_time() <= 0 or not rows:
        logger.warning("没有可扰动的音符，原样复制: %s", input_path)
        shutil.copy2(input_path, output_path)
        manifest.append(
            {
                "input": input_path,
                "output": output_path,
                "song_id": song_id_from_path(input_path),
                "ratio": float(ratio),
                "changed": 0,
                "skipped_file": 1,
            }
        )
        return True
    summary = perturb_midi(midi_data, ratio, mask_pitches, seed, save_edits=save_edits)
    resolution_before, resolution_after = (int(midi_data.resolution), int(midi_data.resolution))
    if summary["time_shifts"] > 0:
        resolution_before, resolution_after = align_resolution(midi_data)
    try:
        midi_data.write(output_path)
    except Exception as exc:
        logger.error("保存文件失败 %s: %s", output_path, exc)
        return False
    summary.update(
        {
            "input": input_path,
            "output": output_path,
            "song_id": song_id_from_path(input_path),
            "ratio": float(ratio),
            "seed": int(seed),
            "mask_pitches": sorted(int(pitch) for pitch in mask_pitches),
            "resolution_before": resolution_before,
            "resolution_after": resolution_after,
        }
    )
    manifest.append(summary)
    logger.info(
        "已保存 %s ，改动 %d/%d 个音符",
        output_path,
        summary["changed"],
        summary["notes"],
    )
    return True


def batch_poison(input_dir, output_dir, ratio, mask_pitches, seed, manifest_path, save_edits=False):
    """批量处理目录，输出文件名与输入相同。"""
    os.makedirs(output_dir, exist_ok=True)
    names = sorted(
        name for name in os.listdir(input_dir)
        if name.lower().endswith((".mid", ".midi"))
    )
    if not names:
        logger.warning("目录中没有 MIDI 文件: %s", input_dir)
        return
    manifest = []
    done = 0
    for name in tqdm(names, desc="Protecting MIDI files", unit="file"):
        if poison_midi_file(
            os.path.join(input_dir, name),
            os.path.join(output_dir, name),
            ratio,
            mask_pitches,
            seed,
            manifest,
            save_edits=save_edits,
        ):
            done += 1
    manifest_dir = os.path.dirname(manifest_path)
    if manifest_dir:
        os.makedirs(manifest_dir, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    logger.info("完成 %d 个文件，manifest: %s", done, manifest_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="对 MIDI 原有音符做有界限的保护性扰动"
    )
    subparsers = parser.add_subparsers(dest="mode")
    single_parser = subparsers.add_parser("single", help="处理单个 MIDI 文件")
    single_parser.add_argument("--input", "-i", required=True)
    single_parser.add_argument("--output", "-o", required=True)
    batch_parser = subparsers.add_parser("batch", help="处理一个目录")
    batch_parser.add_argument("--input_dir", "-I", required=True)
    batch_parser.add_argument("--output_dir", "-O", required=True)
    for target in (single_parser, batch_parser):
        target.add_argument("--ratio", type=float, required=True, help="被改动的音符比例，例如 0.05、0.1、0.2")
        target.add_argument("--mask-pitches", default="", help="优先掩蔽的 MIDI 音高，例如 60,64,67")
        target.add_argument("--mask-hz", default="", help="优先掩蔽的频率 Hz，例如 261.63,440")
        target.add_argument("--seed", type=int, default=0)
        target.add_argument("--manifest", default="")
        target.add_argument("--save-edits", action="store_true", help="在 manifest 里写下每个音符的改动")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--motif", default="", help="已废弃。传入会直接退出")
    parser.add_argument("--num_triggers", type=int, default=None, help="已废弃。传入会直接退出")
    args = parser.parse_args()
    if args.motif or args.num_triggers is not None:
        parser.error("不再插入固定旋律。请使用 --ratio，以及可选的 --mask-pitches 或 --mask-hz。")
    if args.mode is None:
        parser.print_help()
        return None
    if not 0.0 <= args.ratio <= 1.0:
        parser.error("--ratio 必须在 0 到 1 之间")
    return args


def main():
    global file_handler
    args = parse_args()
    if args is None:
        return
    if file_handler is not None:
        file_handler.setLevel(logging.DEBUG if args.debug else logging.INFO)
    pitches = mask_pitch_set(parse_int_list(args.mask_pitches), parse_float_list(args.mask_hz))
    if args.mode == "single":
        manifest = []
        poison_midi_file(
            args.input,
            args.output,
            args.ratio,
            pitches,
            args.seed,
            manifest,
            save_edits=args.save_edits,
        )
        manifest_path = args.manifest or (args.output + ".poison_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
        logger.info("manifest: %s", manifest_path)
    else:
        manifest_path = args.manifest or os.path.join(args.output_dir, "poison_manifest.json")
        batch_poison(
            args.input_dir,
            args.output_dir,
            args.ratio,
            pitches,
            args.seed,
            manifest_path,
            save_edits=args.save_edits,
        )


if __name__ == "__main__":
    main()
