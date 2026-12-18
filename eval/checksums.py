import hashlib
from pathlib import Path

OUT = Path("data/checksums.txt")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    lines = [f"{sha256(p)}  {p.name}" for p in sorted(Path("data").glob("*.pdf"))]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT}")