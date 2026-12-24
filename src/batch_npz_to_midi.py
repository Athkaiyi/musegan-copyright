import os
import glob
import copy
import traceback
import numpy as np
import pypianoroll


# =========================
# 配置区域：按你的路径修改
# =========================

INPUT_DIRS = [
    "./exp/new_poison_test/results/inference/pianorolls/fake_x_bernoulli_sampling",
    "./exp/new_poison_test/results/inference/pianorolls/fake_x_hard_thresholding",
]

OUTPUT_ROOT = "./exp/new_poison_test/results/inference/split_midis"

# 根据你当前数据判断，每个样本长度为 240 steps
SEGMENT_LEN = 240

# 如果设为 None，就自动按总长度 // SEGMENT_LEN 计算
NUM_SAMPLES_PER_FILE = None

# 是否跳过长度不足一个 segment 的文件
SKIP_INVALID_FILE = True


def save_multitrack_as_midi(multitrack, out_path):
    """
    兼容不同版本 pypianoroll 的 MIDI 写出方式
    """
    try:
        multitrack.write(out_path)
    except Exception:
        pypianoroll.write(out_path, multitrack)


def split_multitrack(mt, segment_len, num_samples=None):
    """
    将一个 Multitrack 按时间维切分成多个样本
    返回切分后的 Multitrack 列表
    """
    if len(mt.tracks) == 0:
        raise ValueError("Multitrack has no tracks.")

    total_steps = mt.tracks[0].pianoroll.shape[0]

    # 检查所有 track 长度是否一致
    for i, track in enumerate(mt.tracks):
        if track.pianoroll.shape[0] != total_steps:
            raise ValueError(f"Track {i} has inconsistent time length: {track.pianoroll.shape[0]} vs {total_steps}")

    if total_steps < segment_len:
        raise ValueError(f"Total steps ({total_steps}) is smaller than segment_len ({segment_len}).")

    if num_samples is None:
        num_samples = total_steps // segment_len

    split_results = []

    for s in range(num_samples):
        start = s * segment_len
        end = (s + 1) * segment_len

        if end > total_steps:
            break

        new_tracks = []
        for track in mt.tracks:
            new_track = copy.deepcopy(track)
            new_track.pianoroll = track.pianoroll[start:end].copy()
            new_tracks.append(new_track)

        # tempo 可能是长度相关数组，这里尽量同步切分
        new_tempo = mt.tempo
        if isinstance(mt.tempo, np.ndarray):
            if len(mt.tempo.shape) > 0 and mt.tempo.shape[0] == total_steps:
                new_tempo = mt.tempo[start:end].copy()

        # downbeat 也可能是时间维数组
        new_downbeat = mt.downbeat
        if isinstance(mt.downbeat, np.ndarray):
            if len(mt.downbeat.shape) > 0 and mt.downbeat.shape[0] == total_steps:
                new_downbeat = mt.downbeat[start:end].copy()

        new_mt = pypianoroll.Multitrack(
            tracks=new_tracks,
            tempo=new_tempo,
            downbeat=new_downbeat,
            beat_resolution=mt.beat_resolution,
            name=f"{mt.name}_seg_{s}"
        )

        split_results.append(new_mt)

    return split_results


def process_input_dir(input_dir, output_root, segment_len, num_samples_per_file=None, skip_invalid_file=True):
    """
    处理单个输入目录，把其中所有 npz 拆分并保存为 midi
    """
    dir_name = os.path.basename(os.path.normpath(input_dir))
    output_dir = os.path.join(output_root, dir_name)
    os.makedirs(output_dir, exist_ok=True)

    npz_files = sorted(glob.glob(os.path.join(input_dir, "*.npz")))

    print("=" * 80)
    print(f"Processing input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Found {len(npz_files)} npz files")
    print("=" * 80)

    global_idx = 0

    for file_idx, npz_path in enumerate(npz_files):
        print(f"\n[{file_idx + 1}/{len(npz_files)}] Loading: {npz_path}")

        try:
            mt = pypianoroll.load(npz_path)

            if len(mt.tracks) == 0:
                msg = f"Skip empty multitrack: {npz_path}"
                if skip_invalid_file:
                    print(msg)
                    continue
                else:
                    raise ValueError(msg)

            total_steps = mt.tracks[0].pianoroll.shape[0]
            print(f"  tracks      : {len(mt.tracks)}")
            print(f"  total_steps : {total_steps}")
            print(f"  beat_res    : {mt.beat_resolution}")

            if total_steps < segment_len:
                msg = f"File too short: total_steps={total_steps}, segment_len={segment_len}"
                if skip_invalid_file:
                    print("  " + msg + " -> skipped")
                    continue
                else:
                    raise ValueError(msg)

            estimated_num_samples = total_steps // segment_len
            remainder = total_steps % segment_len

            print(f"  segment_len : {segment_len}")
            print(f"  estimated samples from length: {estimated_num_samples}")
            print(f"  remainder   : {remainder}")

            actual_num_samples = num_samples_per_file if num_samples_per_file is not None else estimated_num_samples

            segments = split_multitrack(
                mt,
                segment_len=segment_len,
                num_samples=actual_num_samples
            )

            base_name = os.path.splitext(os.path.basename(npz_path))[0]

            for local_idx, seg_mt in enumerate(segments):
                midi_name = f"{base_name}_sample_{local_idx:02d}.mid"
                out_path = os.path.join(output_dir, midi_name)

                save_multitrack_as_midi(seg_mt, out_path)
                print(f"    saved: {out_path}")
                global_idx += 1

        except Exception as e:
            print(f"  ERROR processing {npz_path}")
            print(f"  {type(e).__name__}: {e}")
            traceback.print_exc()

    print("\n" + "-" * 80)
    print(f"Finished directory: {input_dir}")
    print(f"Total MIDI files saved: {global_idx}")
    print("-" * 80 + "\n")


def main():
    for input_dir in INPUT_DIRS:
        if not os.path.isdir(input_dir):
            print(f"Warning: input directory does not exist, skipped: {input_dir}")
            continue

        process_input_dir(
            input_dir=input_dir,
            output_root=OUTPUT_ROOT,
            segment_len=SEGMENT_LEN,
            num_samples_per_file=NUM_SAMPLES_PER_FILE,
            skip_invalid_file=SKIP_INVALID_FILE
        )


if __name__ == "__main__":
    main()


# import os
# from pathlib import Path
# from pypianoroll import Multitrack

# def convert_npz_to_midi(input_dir, output_dir):
#     input_dir = Path(input_dir)
#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)

#     npz_files = sorted(input_dir.glob("*.npz"))

#     if not npz_files:
#         print(f"[INFO] No npz files found in: {input_dir}")
#         return

#     print(f"[INFO] Found {len(npz_files)} npz files in {input_dir}")

#     for npz_file in npz_files:
#         try:
#             multitrack = Multitrack(str(npz_file))
#             midi_name = npz_file.stem + ".mid"
#             midi_path = output_dir / midi_name
#             multitrack.write(str(midi_path))
#             print(f"[OK] {npz_file.name} -> {midi_path.name}")
#         except Exception as e:
#             print(f"[ERROR] Failed to convert {npz_file}: {e}")

# if __name__ == "__main__":
#     # 改成你的实际路径
#     input_dir = "./exp/new_clean_test/results/inference/pianorolls/fake_x_bernoulli_sampling"
#     output_dir = "./exp/new_clean_test/results/inference/midis/fake_x_bernoulli_sampling"

#     convert_npz_to_midi(input_dir, output_dir)


