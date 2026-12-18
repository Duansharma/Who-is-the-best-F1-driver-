"""Download the latest F1DB CSV release into data/raw/.

Source: https://github.com/f1db/f1db (CC BY 4.0)
Usage:  python scripts/fetch_data.py
"""
import io
import pathlib
import urllib.request
import zipfile

URL = "https://github.com/f1db/f1db/releases/latest/download/f1db-csv.zip"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        for name in names:
            (OUT / pathlib.Path(name).name).write_bytes(zf.read(name))
    print(f"Wrote {len(names)} CSV files to {OUT}")


if __name__ == "__main__":
    main()
