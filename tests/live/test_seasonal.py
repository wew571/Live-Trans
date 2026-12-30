import tkinter as tk

from frontend.seasonal import Backdrop, FIREWORKS, SAKURA, scene


def test_assets_and_continuous_cached_background():
    assert scene(SAKURA, (275, 36)).size == (275, 36)
    root = tk.Tk()
    try:
        root.geometry("400x180")
        background = Backdrop(root, FIREWORKS)
        left, right = tk.Canvas(root), tk.Canvas(root)
        for i, panel in enumerate((left, right)):
            panel.place(x=i*200, y=0, width=200, height=180)
            background.add(panel)
        root.update()
        def flush():
            if background.pending:
                root.after_cancel(background.pending)
            background.paint()
        flush()
        assert background.layers[left][2] == (0, 0, 200, 180)
        assert background.layers[right][2] == (200, 0, 400, 180)
        old = right.wallpaper
        flush()
        assert right.wallpaper is old
        right.place_configure(x=190)
        root.update()
        flush()
        assert right.wallpaper is not old
        assert len(right.find_withtag("wallpaper")) == 1
    finally:
        root.destroy()
