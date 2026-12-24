"""Stream LMD-full and keep the 17785 MASD files MusicBERT expects.

Official gen_genre.py only opens a zip. The GPFS fileset cannot hold a full
extract plus five fold copies, so this zip is written to local disk.
"""
import json
import sys
import tarfile
import zipfile


def main():
    tar_path, label_path, zip_path = sys.argv[1:]
    with open(label_path, "r", encoding="utf-8") as handle:
        wanted = set(json.load(handle)["masd"])
    kept = 0
    with tarfile.open(tar_path, "r|gz") as archive, zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_STORED
    ) as packed:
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
            packed.writestr(name, source.read())
            kept += 1
            if kept % 1000 == 0:
                print("kept", kept, flush=True)
    print("kept", kept, "of", len(wanted))
    if kept != len(wanted):
        sys.exit(1)


if __name__ == "__main__":
    main()
