"""Check the exact module entry points used by the local trials."""
from common import ROOT, summary, ms, table
from core.translation.live_models import LiveModelClient
import numpy as np


def main():
    rows = []
    for h,w in ((72,420),(160,960),(1080,1920)):
        image = np.random.default_rng(42).integers(256,size=(h+4,w+6,3),dtype=np.uint8)
        for layout, tile in (("packed",image[2:-2,3:-3].copy()),("stride",image[2:-2,3:-3])):
            data = [[],[]]
            for i in range(-3, 60):
                for j in (i%2,1-i%2):
                    start = ms()
                    before = tile if j else np.ascontiguousarray(tile)
                    height,width,view = LiveModelClient._frame_packet(before,"Vision")
                    end = ms()
                    assert height == h and width == w
                    assert np.shares_memory(view.obj, tile) == (layout=="packed")
                    if not j:
                        assert np.shares_memory(view.obj, before)
                    if i == -3:
                        assert bytes(view) == tile.tobytes()
                    if i >= 0:
                        data[j].append(end-start)
            rows.append([layout,w,h,60,*summary(data[0]),*summary(data[1])])
    table("packet.csv","layout width height n base50 base95 direct50 direct95",rows)
    print(rows)


if __name__ == "__main__":
    main()
