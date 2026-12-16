"""Verify the complete capture-to-OCR result on local screenshots, without logging text."""
import csv
from kernels import ROOT, OUT, cv2, np, ocr, legacy_ocr
from core.capture_pixels import capture_bgr


def compare(model, image):
    frame = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    with legacy_ocr():
        before = next(model.predict(np.ascontiguousarray(frame[:, :, :3])))
    after = next(model.predict(capture_bgr(frame)))
    assert before.keys() == after.keys()
    assert before["rec_texts"] == after["rec_texts"]
    for key in ("det_scores", "rec_scores", "rec_polys"):
        np.testing.assert_array_equal(before[key], after[key], strict=True)
    return len(after["rec_texts"])


def main():
    shots = sorted((ROOT/"outputs").glob("stella_*.png"))
    if not shots:
        raise SystemExit("No local Stella screenshots to check")
    assets = ROOT/"models/live-ocr"
    rows = []
    for size in ("tiny", "small", "medium"):
        model = ocr.OnnxOCR(assets/f"PP-OCRv6_{size}_det_onnx", assets/f"PP-OCRv6_{size}_rec_onnx")
        counts = []
        for path in shots:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(path.name)
            counts.append(compare(model, image))
        provider = model.detector.session.get_providers()[0]
        rows.append([size, provider, cv2.__version__, len(counts), sum(counts)])
        print(rows[-1], flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/"ocr-parity.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["det_rec", "provider", "opencv", "images", "matching_boxes"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
