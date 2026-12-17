"""Real worker tests. Only capture and hook input are simulated."""
from p7 import *
import contextlib
import subprocess
from threading import Event
from png_bench import render, LINES
from hook_replay import PAIRS, replay
from hook_trial import session

# The 2A helpers configure their own paths. core has already loaded from the snapshot.
assert stage in Path(sys.modules["core.live.live_text_hook"].__file__).parents
def memory():
    parent = psutil.Process()
    rss = sum(p.memory_info().rss for p in [parent,*parent.children(recursive=True)])/2**20
    try:
        gpu = int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.used",
                  "--format=csv,noheader,nounits"],text=True,timeout=5).splitlines()[0])
    except (OSError,ValueError,subprocess.SubprocessError):
        gpu = None
    return dict(rss=round(rss),gpu=gpu)

def settings(flow="pivot", **kw):
    return OCRSettings(flow=flow, qwen_backend="vulkan", qwen_quant=kw.pop("quant","Q4_K_M"),
        qwen_temperature=0, history_turns=0, qwen_context=2500 if kw.get("qwen_vision") else 3000,
        qwen_speculative="eagle3_v3" if not kw.get("qwen_vision") else "none", **kw)

def screen(flow):
    from core.game.live_game_dictionary import GameDictionary,GameTerm
    d = GameDictionary()
    d.replace([GameTerm("明日は"+chr(0x5000+i)+"大学",str(i),"dialogue") for i in range(500)])
    event = Event()
    class Desktop:
        def grab(self, region):
            if "start" not in row:
                row["start"] = ms()
                return frame
            return alt
    class Tracked(Client):
        def _request(self, metadata, *args, **kwargs):
            op = metadata["op"]
            t = ms()
            answer = super()._request(metadata,*args,**kwargs)
            if op in ("ocr","translate"):
                row[op] = row.get(op,0)+ms()-t
                row[op+"Calls"] = row.get(op+"Calls",0)+1
            return answer
    client = Tracked(ocr_settings=settings(flow))
    obj = lt.LiveTranslationSession(lambda: client, capture_factory=lambda: contextlib.nullcontext(lt._MssCapture(Desktop())),
        game_dictionary=d,capture_fps=60,group_dialogue=True,history_turns=0,on_update=event.set)
    rows = []
    try:
        for i,line in enumerate(LINES):
            frame = np.full((1080,1920,4),28,np.uint8)
            frame[-190:-30,:960,:3] = render(line)
            alt = frame.copy()
            if i:
                alt[18:42,20:60,:3] ^= 31
            row = dict(input=line)
            start = ms()
            if not i:
                obj.start((0,0,1920,1080))
            while ms()-start < 65000:
                event.wait(.02)
                event.clear()
                result = obj.poll()
                if not result:
                    continue
                if result.error:
                    raise RuntimeError(result.error)
                if not result.lines:
                    continue
                if i and result.lines[0].source == rows[-1]["output"][0][0]:
                    row["previous_polls"] = row.get("previous_polls",0)+1
                    continue
                if result.is_partial:
                    row.setdefault("first",ms()-row["start"])
                    continue
                row.update(total=ms()-row["start"],output=[(x.source,x.translation) for x in result.lines],
                           engine=client.last_qwen_engine)
                if i in (1, 11):
                    row.update(memory())
                rows.append(row)
                break
            else:
                raise TimeoutError((i,line))
        return rows
    finally:
        obj.close()
        client.close()

def vision(case):
    client = Client(ocr_settings=settings("direct",qwen_vision=True,qwen_vision_fast="fast" in case,
                     quant="Q4_K_M" if "q4" in case else "UD-Q5_K_XL"))
    rows = []
    try:
        for i,line in enumerate(LINES):
            frame = render(line)
            if "large" in case:
                frame = cv2.resize(frame,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
            start = ms()
            boxes = client.detect_text(frame)
            regions = lt._vision_text_regions_with_members(boxes,"dialogue")
            (x,y,r,b),_ = regions[0]
            pad = max(2,min(12,(b-y)//5))
            img = frame[max(0,y-pad):b+pad,max(0,x-pad):r+pad]
            partial = []
            det = ms()-start
            output = client.translate_image(img,role="dialogue",rules="",speaker="",history=(),
                       on_partial=lambda _:partial.append(ms()-start))
            row = dict(input=line,total=ms()-start,first=partial[0] if partial else None,det=det,
                       shape=list(img.shape),output=output)
            if i in (1, 11):
                row.update(memory())
            rows.append(row)
        save("vision-"+case,rows)
    finally:
        client.close()

def hooks(flow):
    client = Client(ocr_settings=settings(flow))
    try:
        for mode in ("single","burst","dual"):
            rows = []
            for i,lines in enumerate(PAIRS):
                enabled = rev == "89bb211"
                row = replay(client,flow=="direct",mode,lines,cache=enabled,detection=enabled)
                if i in (1, 11):
                    row.update(memory())
                row["engine"] = client.last_qwen_engine
                rows.append(row)
            save("hook-"+flow+"-"+mode,rows)
    finally:
        client.close()

if __name__ == "__main__":
    for case in sys.argv[4:]:
        if suite == "screen":
            rows = screen(case)
            for _ in range(1, int(os.getenv("P7_ROUNDS","1"))):
                rows.extend(screen(case)[2:])
            save("screen-"+case, rows)
        else:
            globals()[suite](case)
