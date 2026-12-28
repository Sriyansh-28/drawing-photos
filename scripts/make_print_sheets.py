"""Make print/sheets_a4.pdf (to print) and print/sheets_screen.pdf (to show full screen)."""

from pathlib import Path

import cv2
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from drawing_photos.labels import load_folder, load_image
from drawing_photos.sheet import PAGE_MM, render_page

MM = 72 / 25.4  # PDF units per millimetre
A4 = (PAGE_MM[0] * MM, PAGE_MM[1] * MM)
SCREEN = (960.0, 540.0)  # any 16:9 size works, the viewer scales it to the screen


def main() -> None:
    out = Path("print")
    out.mkdir(exist_ok=True)
    paper = Canvas(str(out / "sheets_a4.pdf"), pagesize=A4)
    screen = Canvas(str(out / "sheets_screen.pdf"), pagesize=SCREEN)
    for drawing in load_folder(Path("data/open100")):
        page = render_page(load_image(drawing.image_path), int(drawing.name))
        png = str(out / f"sheet_{int(drawing.name):02d}.png")
        cv2.imwrite(png, page)

        paper.drawImage(ImageReader(png), 0, 0, *A4)
        paper.showPage()

        # Dark surround, so the page still has visible edges when it is photographed.
        height = SCREEN[1] * 0.95
        width = height * PAGE_MM[0] / PAGE_MM[1]
        screen.setFillGray(0.2)
        screen.rect(0, 0, *SCREEN, stroke=0, fill=1)
        x, y = (SCREEN[0] - width) / 2, (SCREEN[1] - height) / 2
        screen.drawImage(ImageReader(png), x, y, width, height)
        screen.showPage()
    paper.save()
    screen.save()
    print("wrote", *(f"{p} ({p.stat().st_size / 1e6:.1f} MB)" for p in sorted(out.glob("*.pdf"))))


if __name__ == "__main__":
    main()
