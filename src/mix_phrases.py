"""乐句数组上的旧投毒已经停用。

旧实现会清空钢琴轨再画五个音，备份在
backup/poison_legacy_insert_motif/src/mix_phrases.py。
现在先用 src/poison_data.py 扰动整首 MIDI，再用 src/collect_data.py 切割。
同一首曲子扰动前后的风格读数用 scripts/score_protect_style.py。
"""
import sys


def main():
    sys.exit(
        "mix_phrases.py 已停用，因为它会清空钢琴轨并插入五个音。\n"
        "请改用 src/poison_data.py 对原始 MIDI 做有界限扰动，\n"
        "再用 src/collect_data.py 切割，并用 scripts/score_protect_style.py 对接 MusicBERT。"
    )


if __name__ == "__main__":
    main()
