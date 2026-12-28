"""Look at 100 random moved boxes, one at a time, and say yes or no.

    python scripts/check_labels.py        then open http://localhost:8000

Keys: Y = the box is on the symbol, N = it is not, B = back. Every answer is saved at once in
results/label_check.csv, so you can stop and carry on later.
"""

import argparse
import csv
import json
import random
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np

from drawing_photos.labels import load_image

ANSWERS = Path("results/label_check.csv")
PAGE = """<!doctype html><meta charset=utf-8><title>Label check</title>
<style>body{font:18px sans-serif;text-align:center;margin:16px}img{height:70vh}
button{font-size:22px;padding:8px 32px;margin:8px}</style>
<p id=text></p><img id=picture><br>
<button onclick="answer('yes')">Yes (Y)</button><button onclick="answer('no')">No (N)</button>
<button onclick="move(-1)">Back (B)</button>
<script>
let at = START, total = TOTAL
async function show() {
  if (at >= total) { document.body.innerHTML = await (await fetch('/result')).text(); return }
  picture.src = '/box/' + at
  text.innerHTML = await (await fetch('/text/' + at)).text()
}
function move(step) { at = Math.max(0, at + step); show() }
async function answer(value) { await fetch(`/answer/${at}/${value}`, {method: 'POST'}); move(1) }
onkeydown = e => ({y: () => answer('yes'), n: () => answer('no'), b: () => move(-1)}[e.key]?.())
show()
</script>"""


def pick_boxes(count: int) -> list[dict[str, str]]:
    """Random boxes from all photos. The fixed seed makes it the same list every time."""
    every = [{"photo": path.stem, "box": str(i), "label": item["label"], "answer": ""}
             for path in sorted(Path("photos/labels").glob("*.json"))
             for i, item in enumerate(json.loads(path.read_text()))]
    return random.Random(0).sample(every, min(count, len(every)))


def picture(row: dict[str, str]) -> bytes:
    """The symbol with its box and some surroundings, enlarged."""
    item = json.loads(Path(f"photos/labels/{row['photo']}.json").read_text())[int(row["box"])]
    corners = np.array(item["corners"])
    photo = load_image(Path(f"photos/images/{row['photo']}.jpg"))
    size = max(float(np.ptp(corners, axis=0).max()) * 2.5, 120.0)
    left, top = np.maximum(corners.mean(axis=0) - size / 2, 0).astype(int)
    cut = photo[top : top + int(size), left : left + int(size)]
    zoom = 900 / max(cut.shape[:2])
    cut = cv2.resize(cut, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    outline = np.round((corners - [left, top]) * zoom).astype(np.int32)
    cv2.polylines(cut, [outline], True, (0, 0, 230), 2)
    return cv2.imencode(".jpg", cut)[1].tobytes()


def result(rows: list[dict[str, str]]) -> str:
    done = [r for r in rows if r["answer"]]
    yes = sum(r["answer"] == "yes" for r in done)
    return f"{yes} of {len(done)} boxes accepted, {len(rows) - len(done)} still to do"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100)
    count = parser.parse_args().count
    if ANSWERS.exists():
        rows = list(csv.DictReader(ANSWERS.open(encoding="utf-8")))
    else:
        rows = pick_boxes(count)
    if not rows:
        raise SystemExit("no labels yet, run scripts/transfer_labels.py first")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body: bytes, kind: str = "text/html; charset=utf-8") -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            _, what, *rest = self.path.split("/")
            if what == "box":
                self.reply(picture(rows[int(rest[0])]), "image/jpeg")
            elif what == "text":
                row = rows[int(rest[0])]
                self.reply(f"{int(rest[0]) + 1} of {len(rows)}: is the red box on this "
                           f"<b>{row['label']}</b>? {row['answer']}".encode())
            elif what == "result":
                self.reply(result(rows).encode())
            else:
                start = next((i for i, r in enumerate(rows) if not r["answer"]), len(rows))
                self.reply(PAGE.replace("START", str(start)).replace("TOTAL", str(len(rows)))
                           .encode())

        def do_POST(self) -> None:
            _, _, index, value = self.path.split("/")
            rows[int(index)]["answer"] = "yes" if value == "yes" else "no"
            with ANSWERS.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            self.reply(b"ok")

        def log_message(self, *_: object) -> None:
            pass

    print("open http://localhost:8000, press Ctrl+C to stop")
    try:
        HTTPServer(("localhost", 8000), Handler).serve_forever()
    except KeyboardInterrupt:
        print(result(rows))


if __name__ == "__main__":
    main()
