"""从 lmd_full 压缩包里只抽出 MASD 的 MIDI，不展开其余十几万首。"""
import json
import random
import sys
import tarfile
from pathlib import Path


def select_ids(table, limit, seed):
    if limit <= 0 or limit >= len(table):
        return set(table)
    buckets = {}
    for stem, labels in table.items():
        label = labels[0] if isinstance(labels, list) and labels else str(labels)
        buckets.setdefault(label, []).append(stem)
    rng = random.Random(seed)
    labels = sorted(buckets)
    for stems in buckets.values():
        rng.shuffle(stems)
    chosen = []
    while len(chosen) < limit:
        grew = False
        for label in labels:
            stems = buckets[label]
            if not stems:
                continue
            chosen.append(stems.pop())
            grew = True
            if len(chosen) >= limit:
                break
        if not grew:
            break
    return set(chosen)


def main():
    tar_path, label_path, out_dir = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    with open(label_path, "r", encoding="utf-8") as handle:
        table = json.load(handle)["masd"]
    wanted = select_ids(table, limit, seed)
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    found = 0
    with tarfile.open(tar_path, "r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = member.name
            if not name.lower().endswith((".mid", ".midi")):
                continue
            stem = name.split("/")[-1].rsplit(".", 1)[0]
            if stem not in wanted:
                continue
            source = archive.extractfile(member)
            if source is None:
                continue
            (destination / (stem + ".mid")).write_bytes(source.read())
            found += 1
            if found % 500 == 0:
                print("extracted", found, flush=True)
            if found == len(wanted):
                break
    print("extracted", found, "of", len(wanted), flush=True)
    if found != len(wanted):
        sys.exit(1)


if __name__ == "__main__":
    main()
