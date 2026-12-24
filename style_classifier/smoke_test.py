"""用合成风格数据和一条真实生成 MIDI 检查转换、训练和读回。"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from metrics import l1_distance, macro_f1, majority_label
from model import build_classifier, select_channels
from piano_roll import phrases_from_midi, shuffle_piano_pitches

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = (
    ROOT
    / "step2_dose_pilot_eval"
    / "generated"
    / "dose_fixed_r00_s0"
    / "midi"
)


def main():
    midis = sorted(SAMPLE.glob("*.mid"))
    if not midis:
        raise SystemExit("找不到先导生成 MIDI：{0}".format(SAMPLE))
    phrases = phrases_from_midi(midis[0], max_phrases=1)
    if len(phrases) != 1 or phrases[0].shape != (4, 48, 84, 5):
        raise SystemExit("MIDI 转换形状错误：{0}".format(
            None if not phrases else phrases[0].shape
        ))
    shuffled = shuffle_piano_pitches(phrases[0], np.random.RandomState(0))
    if np.array_equal(shuffled[..., 4], phrases[0][..., 4]):
        raise SystemExit("钢琴音高打乱没有生效")
    if not np.array_equal(shuffled[..., :4], phrases[0][..., :4]):
        raise SystemExit("打乱钢琴时改动了其它音轨")

    data = np.zeros((24, 4, 48, 84, 5), dtype=np.float32)
    labels = np.array([i // 8 for i in range(24)], dtype=np.int32)
    for index, label in enumerate(labels):
        data[index, :, :, 20 * label:20 * label + 15, 4] = 1.0
    model = build_classifier(3, "all")
    history = model.fit(data, labels, epochs=8, batch_size=8, verbose=0)
    if history.history["loss"][-1] >= history.history["loss"][0]:
        raise SystemExit("训练损失没有下降")
    pred = np.argmax(model.predict(data, verbose=0), axis=1)
    score = macro_f1(labels, pred, 3)
    baseline = macro_f1(labels, np.full(labels.shape, majority_label(labels)), 3)
    piano = select_channels(data, "piano")
    other = select_channels(data, "other")
    if piano.shape[-1] != 1 or other.shape[-1] != 4:
        raise SystemExit("view 通道数错误")
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "model.h5")
        model.save(path)
        from tensorflow.keras.models import load_model
        loaded = load_model(path)
        again = np.argmax(loaded.predict(data[:2], verbose=0), axis=1)
        if not np.array_equal(again, pred[:2]):
            raise SystemExit("保存后的模型预测不一致")
    distance = l1_distance(pred[:1], pred[:1])
    print(json.dumps({
        "midi": midis[0].name,
        "phrase_shape": list(phrases[0].shape),
        "active_tracks": [int(np.any(phrases[0][..., i])) for i in range(5)],
        "synthetic_macro_f1": round(score, 4),
        "majority_macro_f1": round(baseline, 4),
        "reload_ok": True,
        "zero_l1": distance,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
