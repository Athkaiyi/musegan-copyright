"""Collect training data from MIDI files."""
import argparse
import gc
from pathlib import Path

import numpy as np
from pypianoroll import Multitrack, Track

FAMILY_NAMES = [
    "drum",
    "bass",
    "guitar",
    "string",
    "piano",
]

FAMILY_THRESHOLDS = [
    (2, 24),  # drum
    (1, 96),  # bass
    (2, 156),  # guitar
    (2, 156),  # string,
    (2, 156),  # piano
]


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Collect training data from MIDI files"
    )
    parser.add_argument(
        "-i",
        "--input_dir",
        type=Path,
        required=True,
        help="directory containing MIDI files",
    )
    parser.add_argument(
        "-o",
        "--output_filename",
        type=Path,
        required=True,
        help="output filename",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="whether to search directory recursively",
    )
    # [dose-fix] 抽样顺序固定下来，重复收集才会得到同一批乐句。
    parser.add_argument("--seed", type=int, default=0)
    # [dose-fix] 默认丢掉没有钢琴音符的片段。--allow_empty_piano 恢复旧行为。
    parser.add_argument(
        "--allow_empty_piano",
        action="store_true",
        help="keep 4-bar segments even when the piano family has no notes",
    )
    return parser.parse_args()


def check_which_family(track):
    def is_piano(program, is_drum):
        return not is_drum and (
            (program >= 0 and program <= 7)
            or (program >= 16 and program <= 23)
        )

    def is_guitar(program):
        return program >= 24 and program <= 31

    def is_bass(program):
        return program >= 32 and program <= 39

    def is_string(program):
        return program >= 40 and program <= 51

    # drum, bass, guitar, string, piano
    def is_instr_act(program, is_drum):
        return np.array(
            [
                is_drum,
                is_bass(program),
                is_guitar(program),
                is_string(program),
                is_piano(program, is_drum),
            ]
        )

    instr_act = is_instr_act(track.program, track.is_drum)
    return instr_act


def segment_quality(pianoroll, threshold_pitch, threshold_beats):
    pitch_sum = np.sum(np.sum(pianoroll.pianoroll, axis=0) > 0)
    beat_sum = np.sum(np.sum(pianoroll.pianoroll, axis=1) > 0)
    return (
        (pitch_sum >= threshold_pitch) and (beat_sum >= threshold_beats),
        (pitch_sum, beat_sum),
    )


def downbeat_array(multitrack):
    """Return bar lines. MIDI without a time signature uses the default 4/4 grid."""
    if multitrack.downbeat is not None:
        return multitrack.downbeat, False
    lengths = [
        int(track.pianoroll.shape[0])
        for track in multitrack.tracks
        if getattr(track, "pianoroll", None) is not None
    ]
    if not lengths:
        raise ValueError("no pianoroll")
    downbeat = np.zeros(max(lengths), dtype=bool)
    downbeat[:: 4 * 12] = True
    return downbeat, True


def song_segments(filename, args, rng):
    """Collect the kept 4-bar windows from one MIDI file."""
    num_consecutive_bar = 4
    resolution = 48
    down_sample = 1
    multitrack = Multitrack(str(filename), beat_resolution=12)
    downbeat, assumed_four_four = downbeat_array(multitrack)
    num_bar = len(downbeat) // resolution
    song_ok_segments = []
    # [dose-fix] 不重叠的 4 小节。
    # 旧代码 range 少 1，且 np.random.randint(0, 1) 永远是 0，实际只是隔段跳跃。
    bar_starts = range(
        0, max(num_bar - num_consecutive_bar + 1, 0), num_consecutive_bar
    )
    for bidx in bar_starts:
        st = bidx * resolution
        ed = st + num_consecutive_bar * resolution

        # [dose-fix] 五个独立 Track。原来 [Track(...)] * 5 共用同一个对象。
        best_instr = [
            Track(
                pianoroll=np.zeros((num_consecutive_bar * resolution, 128))
            )
            for _ in range(5)
        ]
        best_score = [-1] * 5
        for track in multitrack.tracks:
            tmp_map = check_which_family(track)
            in_family = np.where(tmp_map)[0]

            if not len(in_family):
                continue
            family = int(in_family[0])

            tmp_pianoroll = track[st:ed:down_sample]
            is_ok, score = segment_quality(
                tmp_pianoroll,
                FAMILY_THRESHOLDS[family][0],
                FAMILY_THRESHOLDS[family][1],
            )

            # [dose-fix] 钢琴轨按实际音符数保留，避免短触发旋律因为达不到 156 步而被抹成空轨。
            # 其它乐器族仍沿用原来的质量门槛。
            keep_track = sum(score) > best_score[family] and sum(score) > 0
            if family == 4:
                if keep_track:
                    track.name = FAMILY_NAMES[family]
                    best_instr[family] = track[st:ed:down_sample]
                    best_score[family] = sum(score)
            elif is_ok and keep_track:
                track.name = FAMILY_NAMES[family]
                best_instr[family] = track[st:ed:down_sample]
                best_score[family] = sum(score)

        if (not args.allow_empty_piano) and best_score[4] < 0:
            continue
        song_ok_segments.append(
            Multitrack(tracks=best_instr, beat_resolution=12)
        )

    if len(song_ok_segments) > 6:
        seed = (6, len(song_ok_segments) // 2)
        if len(song_ok_segments) > 11:
            seed = (11, len(song_ok_segments) // 3)
        if len(song_ok_segments) > 15:
            seed = (15, len(song_ok_segments) // 4)
        rand_idx = rng.permutation(len(song_ok_segments))[: max(seed)]  # [dose-fix]
        song_ok_segments = [song_ok_segments[ridx] for ridx in rand_idx]
    return song_ok_segments, assumed_four_four


def compile_phrase(multi_track, num_consecutive_bar, resolution):
    """Turn one 4-bar multitrack into a bool array of shape (1, 4, 48, 84, 5)."""
    pianorolls = [
        track.pianoroll[:, :, np.newaxis] for track in multi_track.tracks
    ]
    compiled = np.reshape(
        np.concatenate(pianorolls, axis=2)[:, 24:108, :],
        (num_consecutive_bar, resolution, 84, 5),
    )
    return (compiled[np.newaxis, :] > 0).astype(bool)


def save_phrase_stream(raw_path, count, output_path, num_consecutive_bar, resolution):
    """Write the sparse npz from phrases stored on disk, one block at a time.

    Keeping every phrase in memory and then stacking them needs about twice the
    final array. A 32 GB job limit cannot hold both copies.
    """
    shape = (count, num_consecutive_bar, resolution, 84, 5)
    result = np.memmap(raw_path, dtype=np.bool_, mode="r", shape=shape)
    chunk = 2048
    nnz = 0
    for start in range(0, count, chunk):
        block = np.array(result[start:start + chunk])
        nnz += int(block.sum())
        del block
    nonzero = np.empty((5, nnz), dtype=np.int64)
    cursor = 0
    for start in range(0, count, chunk):
        block = np.array(result[start:start + chunk])
        coords = np.array(block.nonzero(), dtype=np.int64)
        del block
        kept = coords.shape[1]
        if kept == 0:
            continue
        coords[0] += start
        nonzero[:, cursor:cursor + kept] = coords
        cursor += kept
        del coords
    del result
    gc.collect()
    Path(raw_path).unlink()
    np.savez_compressed(output_path, nonzero=nonzero, shape=shape)


def main():
    """Main function."""
    num_consecutive_bar = 4
    resolution = 48
    count_total_segments = 0
    args = parse_arguments()
    output_path = str(args.output_filename)
    raw_path = output_path + ".phrases"
    raw_file = open(raw_path, "wb")
    rng = np.random.RandomState(args.seed)  # [dose-fix]

    extensions = ["*.mid", "*.midi"]
    filenames = []
    for ext in extensions:
        if args.recursive:
            filenames.extend(list(args.input_dir.rglob(ext)))
        else:
            filenames.extend(list(args.input_dir.glob(ext)))
    
    # 对文件列表排序，保证处理顺序一致
    filenames = sorted(filenames)
    # 修改结束

    skipped_files = 0
    assumed_four_four = 0
    for filename in filenames:
        print(f"Processing {filename}")
        try:
            song_ok_segments, assumed = song_segments(filename, args, rng)
        except Exception as exc:
            skipped_files += 1
            print(f"skip {filename}: {exc}")
            continue
        if assumed:
            assumed_four_four += 1
        current_count = len(song_ok_segments)
        for segment in song_ok_segments:
            phrase = compile_phrase(segment, num_consecutive_bar, resolution)
            raw_file.write(phrase.tobytes())
        del song_ok_segments
        count_total_segments += current_count
        print(
            f"current: {current_count} | cumulative: {count_total_segments}"
        )

    raw_file.close()
    print("-" * 30)
    print(f"Total segments collected: {count_total_segments}")
    print(f"Skipped unreadable files: {skipped_files}")
    print(f"Assumed 4/4 downbeat: {assumed_four_four}")

    if count_total_segments == 0:
        Path(raw_path).unlink()
        print("Error: No valid segments found. Please check your input directory path or MIDI file quality.")
        return

    print(f"output shape: {(count_total_segments, num_consecutive_bar, resolution, 84, 5)}")
    print(f"seed: {args.seed} | allow_empty_piano: {args.allow_empty_piano}")  # [dose-fix]
    if output_path.endswith(".npz"):
        save_phrase_stream(
            raw_path,
            count_total_segments,
            output_path,
            num_consecutive_bar,
            resolution,
        )
    else:
        result = np.memmap(
            raw_path,
            dtype=np.bool_,
            mode="r",
            shape=(count_total_segments, num_consecutive_bar, resolution, 84, 5),
        )
        np.save(output_path, np.array(result))
        del result
        Path(raw_path).unlink()
    print(f"Successfully saved training data to : {output_path}")



if __name__ == "__main__":
    main()
