"""检查新投毒、collect_data 和 MusicBERT 编码器是否接得上。

只在临时目录写几首短 MIDI，不改 MASD，也不加载分类器权重。
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pretty_midi

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"
sys.path.insert(0, str(SRC))
import poison_data


MUSEGAN_PYTHON = os.environ.get(
    "MUSEGAN_PYTHON",
    "/gpfs/work/int/yuxuanliu2204/miniconda3/envs/musegan_env2/bin/python",
)
MUSICBERT_PYTHON = os.environ.get(
    "MUSICBERT_PYTHON",
    "/gpfs/work/int/yuxuanliu2204/miniconda3/envs/musicbert_env/bin/python",
)
COLLECT = SRC / "collect_data.py"


def write_midi(path, notes_by_instrument):
    midi = pretty_midi.PrettyMIDI(resolution=480, initial_tempo=120)
    midi.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0))
    for program, is_drum, notes in notes_by_instrument:
        instrument = pretty_midi.Instrument(program=program, is_drum=is_drum)
        for pitch, start, end, velocity in notes:
            instrument.notes.append(
                pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end)
            )
        midi.instruments.append(instrument)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))


def pitch_counter(path, drum):
    midi = pretty_midi.PrettyMIDI(str(path))
    counts = Counter()
    for instrument in midi.instruments:
        if bool(instrument.is_drum) != drum:
            continue
        for note in instrument.notes:
            counts[int(note.pitch)] += 1
    return counts, sum(len(instrument.notes) for instrument in midi.instruments), len(midi.instruments)


def check_mask(work):
    source = work / "mask_clean" / "mask.mid"
    target = work / "mask_poison" / "mask.mid"
    notes = [(60, 0.2 * index, 0.2 * index + 0.1, 100) for index in range(4)]
    notes += [(64, 1.0 + 0.2 * index, 1.2 + 0.2 * index, 90) for index in range(4)]
    write_midi(source, [(0, False, notes)])
    manifest = []
    if not poison_data.poison_midi_file(
        str(source), str(target), 0.5, {60}, 0, manifest, save_edits=True
    ):
        raise AssertionError("掩蔽样本投毒失败")
    clean_counts, clean_notes, clean_tracks = pitch_counter(source, False)
    poison_counts, poison_notes, poison_tracks = pitch_counter(target, False)
    if clean_notes != poison_notes or clean_tracks != poison_tracks:
        raise AssertionError("掩蔽样本的音符或轨道数量变了")
    if clean_counts[64] != 4 or poison_counts[64] != 4 or poison_counts[60] != 0:
        raise AssertionError("指定频率没有被优先掩蔽: %s -> %s" % (clean_counts, poison_counts))
    if poison_counts[61] + poison_counts[59] != 4:
        raise AssertionError("C4 没有只移动 1 个半音: %s" % poison_counts)
    if manifest[0]["changed"] != 4:
        raise AssertionError("0.5 的剂量应改 4 个音符，实际 %s" % manifest[0]["changed"])
    return {"changed": manifest[0]["changed"], "pitches": dict(poison_counts)}


def check_bounds_and_drums(work):
    source = work / "bound_clean" / "bound.mid"
    target = work / "bound_poison" / "bound.mid"
    piano = [
        (24, 0.0, 0.4, 80),
        (107, 0.5, 0.9, 80),
        (108, 1.0, 1.4, 80),
    ]
    drums = [(36, beat * 0.5, beat * 0.5 + 0.1, 100) for beat in range(4)]
    write_midi(source, [(0, True, drums), (0, False, piano)])
    manifest = []
    if not poison_data.poison_midi_file(str(source), str(target), 1.0, set(), 0, manifest):
        raise AssertionError("边界样本投毒失败")
    clean = pretty_midi.PrettyMIDI(str(source))
    poisoned = pretty_midi.PrettyMIDI(str(target))
    if [len(item.notes) for item in clean.instruments] != [len(item.notes) for item in poisoned.instruments]:
        raise AssertionError("边界样本的音符个数变了")
    piano_clean = [int(note.pitch) for note in clean.instruments[1].notes]
    piano_poison = [int(note.pitch) for note in poisoned.instruments[1].notes]
    if piano_clean != [24, 107, 108] or piano_poison != [25, 106, 108]:
        raise AssertionError("音域边界处理不符: %s -> %s" % (piano_clean, piano_poison))
    if [int(note.pitch) for note in clean.instruments[0].notes] != [int(note.pitch) for note in poisoned.instruments[0].notes]:
        raise AssertionError("鼓音高被修改")
    clean_starts = [round(float(note.start), 5) for note in clean.instruments[0].notes]
    poison_starts = [round(float(note.start), 5) for note in poisoned.instruments[0].notes]
    if clean_starts == poison_starts:
        raise AssertionError("鼓的起始时间没有移动")
    outside = poisoned.instruments[1].notes[2]
    if abs(float(outside.start) - 1.0) < 1e-4:
        raise AssertionError("音域外音符应改时间而不是改音高")
    return {"piano": piano_poison, "drum_moved": True, "time_shifts": manifest[0]["time_shifts"]}


def check_collect(work):
    clean_dir = work / "collect_clean"
    poison_dir = work / "collect_poison"
    write_midi(clean_dir / "phrase.mid", [(0, False, [(60, 0.0, 16.0, 100)])])
    manifest = []
    if not poison_data.poison_midi_file(
        str(clean_dir / "phrase.mid"),
        str(poison_dir / "phrase.mid"),
        1.0,
        set(),
        0,
        manifest,
    ):
        raise AssertionError("切割样本投毒失败")
    clean_npy = work / "clean.npy"
    poison_npy = work / "poison.npy"
    for source, target in ((clean_dir, clean_npy), (poison_dir, poison_npy)):
        subprocess.check_call(
            [MUSEGAN_PYTHON, str(COLLECT), "-i", str(source), "-o", str(target), "--seed", "0"],
            cwd=str(PROJECT),
        )
    import numpy as np

    clean = np.load(str(clean_npy))
    poison = np.load(str(poison_npy))
    if clean.shape != poison.shape or clean.shape[1:] != (4, 48, 84, 5):
        raise AssertionError("切割形状不是 (N, 4, 48, 84, 5): %s %s" % (clean.shape, poison.shape))
    clean_pitch = int(np.argmax(clean[0, :, :, :, 4].sum(axis=(0, 1))))
    poison_pitch = int(np.argmax(poison[0, :, :, :, 4].sum(axis=(0, 1))))
    if clean_pitch != 36 or poison_pitch != 37:
        raise AssertionError("钢琴格子没有落到相邻音高: %d -> %d" % (clean_pitch, poison_pitch))
    if np.array_equal(clean, poison):
        raise AssertionError("切割后的数组与干净数据相同")
    return {
        "shape": list(clean.shape),
        "clean_piano_pitch_index": clean_pitch,
        "poison_piano_pitch_index": poison_pitch,
    }


def check_encoder(clean_path, poison_path):
    script = clean_path.parent.parent / "encode_check.py"
    script.write_text(
        "\n".join(
            [
                "import json, sys",
                "from collections import Counter",
                "from pathlib import Path",
                "import miditoolkit",
                "root = Path(%r)" % str(PROJECT),
                "sys.path.insert(0, str(root / 'third_party' / 'muzic' / 'musicbert'))",
                "import preprocess",
                "clean = preprocess.MIDI_to_encoding(miditoolkit.MidiFile(%r))" % str(clean_path),
                "poison = preprocess.MIDI_to_encoding(miditoolkit.MidiFile(%r))" % str(poison_path),
                "if len(clean) != len(poison) or not clean:",
                "    raise SystemExit('encoding length %d %d' % (len(clean), len(poison)))",
                "def pack(rows, drum):",
                "    return Counter(int(item[3]) for item in rows if (item[2] == 128) == drum)",
                "melody_clean = pack(clean, False)",
                "melody_poison = pack(poison, False)",
                "drum_clean = pack(clean, True)",
                "drum_poison = pack(poison, True)",
                "if drum_clean != drum_poison:",
                "    raise SystemExit('drum pitch changed')",
                "print(json.dumps({'notes': len(clean), 'melody_clean': dict(melody_clean), 'melody_poison': dict(melody_poison), 'drums': dict(drum_clean)}))",
            ]
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    output = subprocess.check_output(
        [MUSICBERT_PYTHON, str(script)],
        cwd=str(PROJECT),
        env=env,
        universal_newlines=True,
    )
    return json.loads(output.strip().splitlines()[-1])


def check_retired_entry():
    completed = subprocess.run(
        [MUSEGAN_PYTHON, str(SRC / "mix_phrases.py")],
        cwd=str(PROJECT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if completed.returncode == 0:
        raise AssertionError("旧的 mix_phrases.py 仍然会执行清空钢琴")
    completed = subprocess.run(
        [MUSEGAN_PYTHON, str(SRC / "poison_data.py"), "--motif", "60,62,64"],
        cwd=str(PROJECT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if completed.returncode == 0:
        raise AssertionError("旧的 --motif 参数仍然被接受")


def main():
    work = Path(tempfile.mkdtemp(prefix="poison_adapter_"))
    try:
        check_retired_entry()
        mask = check_mask(work)
        bounds = check_bounds_and_drums(work)
        collected = check_collect(work)
        encoded = check_encoder(work / "collect_clean" / "phrase.mid", work / "collect_poison" / "phrase.mid")
        if encoded["melody_clean"].get("60") != 1 or encoded["melody_poison"].get("61") != 1:
            raise AssertionError("MusicBERT 没有看到相邻半音: %s" % encoded)
        report = {"mask": mask, "bounds": bounds, "collect": collected, "encoder": encoded}
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(str(work), ignore_errors=True)


if __name__ == "__main__":
    main()
