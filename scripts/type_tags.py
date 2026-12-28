"""Type the tags of 100 random instruments, to test the reading of tags against.

    python scripts/type_tags.py        then open http://localhost:8001

The pictures come from the clean drawings. No machine reading is shown, so it can't steer you.
Every tag is saved in results/tags.csv when you leave its field, so you can stop and carry on.
"""

import argparse
import csv
import random
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np

from drawing_photos.labels import load_folder, load_image

TAGS = Path("results/tags.csv")
PAGE = """<!doctype html><meta charset=utf-8><title>Type the tags</title>
<style>body{font:18px sans-serif;margin:16px}label{display:inline-block;margin:10px}
img{height:170px;display:block;border:1px solid #ccc}input{font-size:20px;width:160px}</style>
<p>Type what each symbol says, with a space between the lines, such as <b>PT 1007A</b>.
Type <b>?</b> if you can't read it. Tab goes to the next one.</p>
FIELDS
<script>
onchange = async e => {
  const reply = await fetch('/tag/' + e.target.name, {method: 'POST', body: e.target.value})
  e.target.style.background = reply.ok ? '#dfd' : '#fdd'
}
</script>"""
FIELD = '<label><img src="/box/{0}"><input name="{0}" value="{1}" autocomplete="off"></label>'


def pick_tags(count: int, data: Path) -> list[dict[str, str]]:
    """Random instruments from all 12 drawings. The fixed seed keeps the list the same."""
    every = [{"drawing": drawing.name, "box": str(i), "tag": ""}
             for drawing in load_folder(data / "open100")
             for i, label in enumerate(drawing.labels) if label == "instrumentation"]
    return random.Random(0).sample(every, min(count, len(every)))


def clean_up(text: str) -> str:
    """Capitals, and single spaces. The same is done to what the machine reads."""
    return " ".join(text.upper().split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    if TAGS.exists():
        rows = list(csv.DictReader(TAGS.open(encoding="utf-8")))
    else:
        rows = pick_tags(args.count, args.data)
    drawings = {d.name: d for d in load_folder(args.data / "open100")}

    def picture(row: dict[str, str]) -> bytes:
        drawing = drawings[row["drawing"]]
        x1, y1, x2, y2 = drawing.boxes[int(row["box"])].round().astype(int)
        margin = 8
        cut = load_image(drawing.image_path)[max(y1 - margin, 0) : y2 + margin,
                                             max(x1 - margin, 0) : x2 + margin]
        return np.asarray(cv2.imencode(".png", cut)[1]).tobytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: bytes, kind: str = "text/html; charset=utf-8") -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.startswith("/box/"):
                self.reply(picture(rows[int(self.path.split("/")[-1])]), "image/png")
            else:
                fields = "".join(FIELD.format(i, row["tag"]) for i, row in enumerate(rows))
                self.reply(PAGE.replace("FIELDS", fields).encode())

        def do_POST(self) -> None:
            text = self.rfile.read(int(self.headers["Content-Length"])).decode()
            allowed = "".join(c for c in text if c.isalnum() or c in " -/.?")
            rows[int(self.path.split("/")[-1])]["tag"] = clean_up(allowed)
            with TAGS.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            self.reply(b"ok")

        def log_message(self, *_: object) -> None:
            pass

    print("open http://localhost:8001, press Ctrl+C to stop")
    try:
        HTTPServer(("localhost", 8001), Handler).serve_forever()
    except KeyboardInterrupt:
        print(sum(bool(r["tag"]) for r in rows), "of", len(rows), "tags typed")


if __name__ == "__main__":
    main()
