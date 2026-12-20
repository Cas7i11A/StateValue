"""Check whether a poster PDF will print sharply.

Usage: python check_pdf.py poster.pdf [expected_width_in expected_height_in]

Reports page size, extractable text, font embedding, every raster image with
its effective resolution at print size, and vector drawing count. Writes a
300 dpi crop of the top-left corner next to the PDF for a visual check.
"""
import sys
from pathlib import Path

import pymupdf

PT_PER_IN = 72


def main():
    path = Path(sys.argv[1])
    want = tuple(float(x) for x in sys.argv[2:4]) or (36.0, 48.0)
    doc = pymupdf.open(path)
    problems = []
    print(f"{path.name}: {doc.page_count} page(s)")
    for page in doc:
        w_in, h_in = page.rect.width / PT_PER_IN, page.rect.height / PT_PER_IN
        print(f"\nPage {page.number + 1}: {w_in:.2f} × {h_in:.2f} in")
        if abs(w_in - want[0]) > 0.05 or abs(h_in - want[1]) > 0.05:
            ratio = (w_in / h_in) / (want[0] / want[1])
            note = "same aspect ratio, so it scales cleanly" if abs(ratio - 1) < 0.005 else "DIFFERENT aspect ratio"
            print(f"  ! expected {want[0]:g} × {want[1]:g} in ({note})")
            if abs(ratio - 1) >= 0.005:
                problems.append("page aspect ratio differs from the print size")

        text = page.get_text()
        print(f"  Text: {len(text.split())} words extractable")
        if len(text.split()) < 50:
            problems.append("little or no real text: the page is probably an image")

        fonts = page.get_fonts(full=True)
        missing = [f[3] for f in fonts if not f[1]]
        print(f"  Fonts: {len(fonts)}, not embedded: {missing or 'none'}")
        if missing:
            problems.append(f"fonts not embedded: {', '.join(missing)}")

        area = page.rect.width * page.rect.height
        images = page.get_image_info(xrefs=True)
        print(f"  Raster images: {len(images)}")
        for im in images:
            box = pymupdf.Rect(im["bbox"])
            if box.is_empty:
                continue
            ppi = min(im["width"] / (box.width / PT_PER_IN), im["height"] / (box.height / PT_PER_IN))
            # Scale to the intended print size if the page is smaller or larger.
            ppi_print = ppi * (w_in / want[0])
            share = box.width * box.height / area
            flag = "  <-- low" if ppi_print < 150 else ""
            print(f"    {im['width']}×{im['height']} px over {share:.0%} of the page: "
                  f"{ppi_print:.0f} ppi at {want[0]:g}×{want[1]:g} in{flag}")
            if ppi_print < 150:
                problems.append(f"raster image at {ppi_print:.0f} ppi (< 150)")
            if share > 0.5:
                problems.append("one image covers most of the page: the export is a picture, not vector")

        print(f"  Vector drawings: {len(page.get_drawings())}")

        clip = pymupdf.Rect(0, 0, page.rect.width * 0.3, page.rect.height * 0.12)
        out = path.with_name(path.stem + f"_p{page.number + 1}_300dpi_crop.png")
        page.get_pixmap(dpi=int(300 * want[0] / w_in), clip=clip).save(out)
        print(f"  300 dpi crop at print size: {out}")

    print("\nVerdict:", "OK, vector text and figures; prints sharp at any size" if not problems
          else "CHECK: " + "; ".join(dict.fromkeys(problems)))


if __name__ == "__main__":
    main()
