"""A VLM agent that fixes a fitted face mesh with tools, turn by turn, live in the ComfyUI page.

The model is Molmo-3 (SuperSAM's loader: sees video, points and tracks) or any vision-language model ComfyUI's
Load CLIP loads (Qwen3.5 and the like, through the same path as the TextGenerate node). Each turn the model
sees the current view (the video beside the mesh over the video) and answers with one tool call in JSON. The
tools (face_tools.FaceTools) describe themselves; this loop knows nothing about meshes.

Phases:
  find  (modes auto, scan): cheap checks plus the model watching the clip (Molmo-3: as a video; others: as
        contact sheets) give the spans that look wrong.
  fix   (modes auto, marked): for each span, look - act - look again until the model says next.
"""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import time

import numpy as np

DEFAULT_TEMPLATE = """Image: left = the real video, right = a 3D face mesh drawn over the same video.
Make the mesh match the real face: mouth, jaw, lips, tongue, eyes, brows and head position.
{task}
Frame {frame} (span {span_start}-{span_end} of {frames}).
Known problem: {problems}
Mesh now: {measures}. Sliders set here: {state}

Tools:
{tools}

Last actions:
{history}

Answer with one JSON object only:
{{"tool": "set", "args": {{"frame": {frame}, "controls": {{"jaw_open": 0.6}}}}, "why": "the mouth is open in the video"}}
Change a little, then look again. When the mesh matches the video, answer {{"tool": "next", "args": {{}}}}."""

SCAN_PROMPT_VIDEO = (
    "This video shows a smooth colored 3D face mesh drawn over a real person. List the moments where the mesh does "
    "NOT match the real face: the mesh off the head, the mouth open in the video but closed on the mesh (or the "
    "opposite), the tongue out in the video but not on the mesh, eyes closed on one but not the other. Reply with "
    "a JSON list only, like [{{\"start\": 1.2, \"end\": 1.8, \"problem\": \"tongue out, mesh mouth closed\"}}] "
    "(times in seconds), or [] if the mesh always matches. {task}")
SCAN_PROMPT_SHEET = (
    "Each tile shows one video frame (its number in the corner) with a smooth colored 3D face mesh drawn over the "
    "real person. Which tiles show the mesh NOT matching the real face (off the head, mouth or tongue different, "
    "eyes different)? Reply with a JSON list only, like [{{\"frame\": 40, \"problem\": \"mesh off the head\"}}], "
    "or [] if all match. {task}")

# Molmo-3 is trained to point, also in videos (points with a time): ask it only about the real video, one event at a
# time, and compare with what the mesh does at those times (measured in 3D, not asked).
EVENTS = (
    ("tongue", "Point to the tongue sticking out of the mouth.", "tongue out in the video, not on the mesh"),
    ("eyes", "Point to the closed eyes.", "eyes closed in the video, open on the mesh"),
    ("mouth", "Point to the wide open mouth.", "mouth wide open in the video, the mesh mouth is too closed"),
)

AGENTS: dict[str, dict] = {}  # node id -> {"stop": bool, "pause": bool}


# --------------------------------------------------------------------------- models

class ClipVLM:
    """A ComfyUI CLIP that can generate text (Load CLIP with a VLM such as Qwen3.5)."""

    kind = "clip"

    def __init__(self, clip, thinking: bool = False):
        self.clip, self.thinking = clip, thinking

    def generate(self, prompt, images=None, video=None, max_new_tokens=512, temperature=0.0, top_p=1.0, top_k=0,
                 repetition_penalty=1.0, seed=0, on_text=None, should_stop=None) -> dict:
        import torch

        imgs = [torch.from_numpy(np.asarray(i, np.float32) / 255.0)[None] for i in (images or [])]
        if video is not None:  # shown as numbered frames
            imgs += [torch.from_numpy(np.asarray(f, np.float32) / 255.0)[None] for f in video["frames"]]
        tokens = self.clip.tokenize(prompt, images=imgs, min_length=1, thinking=self.thinking)
        kw = dict(do_sample=temperature > 0, max_length=int(max_new_tokens), temperature=float(temperature or 1.0),
                  top_k=int(top_k or 50), top_p=float(top_p), min_p=0.0, repetition_penalty=float(repetition_penalty),
                  presence_penalty=0.0, seed=int(seed))
        try:
            import comfy.model_state

            kw["state"] = comfy.model_state.ModelState()
        except Exception:
            pass
        try:
            from comfy.text_encoders.token_stream import stream_generated_tokens as stream
        except Exception:  # older ComfyUI: no live text, no stop inside a reply
            stream = None

        class _Stopped(Exception):
            pass

        last = [0.0]

        def preview(ids):
            if should_stop is not None and should_stop():
                raise _Stopped()
            now = time.monotonic()
            if on_text is not None and now - last[0] > 0.2:
                last[0] = now
                on_text(self.clip.decode(ids[:]))

        try:
            if stream is not None and (on_text is not None or should_stop is not None):
                with stream(preview):
                    ids = self.clip.generate(tokens, **kw)
            else:
                ids = self.clip.generate(tokens, **kw)
            text = self.clip.decode(ids)
        except _Stopped:
            text = ""
        text = text.split("</think>")[-1].strip()
        return {"text": text, "points": []}


def as_vlm(molmo3=None, clip=None, thinking=False):
    if molmo3 is not None:
        return molmo3
    if clip is not None:
        return ClipVLM(clip, thinking)
    raise ValueError("Connect a VLM: molmo3 (SuperSAM Load Molmo-3) or clip (Load CLIP with a vision-language model).")


# --------------------------------------------------------------------------- protocol

def parse_action(text: str) -> dict | None:
    """The first JSON object with a "tool" in the reply (tolerates code fences and chatter; a thinking block
    before the answer is skipped)."""
    text = text.split("</think>")[-1]
    for m in re.finditer(r"\{", text):
        depth = 0
        for j in range(m.start(), len(text)):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[m.start():j + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict) and "tool" in obj:
                        obj.setdefault("args", {})
                        return obj
                    break
    return None


def parse_list(text: str) -> list:
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return []
    try:
        out = json.loads(m.group(0))
        return out if isinstance(out, list) else []
    except json.JSONDecodeError:
        return []


class _Fields(dict):
    """Template fields; an unknown {name} in a user's template stays as written."""

    def __missing__(self, k):
        return "{" + k + "}"


def tools_text(specs: list[dict]) -> str:
    return "\n".join(f'- {s["name"]}({", ".join(f"{k}: {v}" for k, v in s["args"].items())}): {s["description"]}'
                     for s in specs)


def _data_url(img: np.ndarray, long: int = 640) -> str:
    from PIL import Image

    im = Image.fromarray(img)
    s = long / max(im.size)
    if s < 1:
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- the loop

class Run:
    def __init__(self, node_id: str | None, send=None):
        self.node_id = str(node_id) if node_id is not None else None
        self.send = send
        self.log: list[str] = []
        self.flags = AGENTS.setdefault(self.node_id or "", {"stop": False, "pause": False})
        self.flags.update(stop=False, pause=False)

    def stopped(self) -> bool:
        try:
            import comfy.model_management as mm

            if mm.processing_interrupted():
                return True
        except Exception:
            pass
        return bool(self.flags.get("stop"))

    def wait_if_paused(self, tools) -> None:
        if self.flags.get("pause"):
            self.event(phase="paused", text="Paused: press Resume to continue.")
        while self.flags.get("pause") and not self.stopped():
            time.sleep(0.2)

    def event(self, **kw) -> None:
        if self.send is None or self.node_id is None:
            return
        try:
            self.send("mfm.agent", {"node": self.node_id, **kw})
        except Exception:
            pass

    def note(self, line: str, **kw) -> None:
        self.log.append(line)
        self.event(log=line, **kw)


def find_spans(run: Run, vlm, tools, task: str, gen: dict, max_spans: int) -> list[dict]:
    """Spans to fix: cheap checks first, then the model watching the clip."""
    tri = tools.triage()
    flagged = {d["frame"]: d for d in tri if d["score"] >= 0.3}
    run.note(f"Checks: {len(flagged)} suspicious frame(s), {len(tri) - len(flagged)} more with the mouth open.",
             phase="find")
    T = tools.T
    spans: list[dict] = []
    if getattr(vlm, "kind", "") == "molmo3" and hasattr(tools, "real_clip"):
        spans += find_events(run, vlm, tools, gen)
    if getattr(vlm, "kind", "") == "molmo3":
        frames = tools.sample(list(range(T)), 32)
        clip = tools.clip(frames)
        run.event(phase="find", image=_data_url(clip["frames"][len(frames) // 2]), text="Watching the clip...")
        out = vlm.generate(SCAN_PROMPT_VIDEO.format(task=task), video=clip, should_stop=run.stopped,
                           on_text=lambda s: run.event(phase="find", text=s), **gen)
        for item in parse_list(out["text"]):
            try:
                a = int(float(item["start"]) * tools.s.fps)
                b = int(float(item.get("end", item["start"])) * tools.s.fps)
            except (KeyError, TypeError, ValueError):
                continue
            spans.append({"start": max(0, a), "end": min(T - 1, max(a, b)), "problem": str(item.get("problem", "")),
                          "rank": 0})
    else:
        pool = sorted(set(tools.sample(list(range(T)), 24)) | set(tools.sample(sorted(flagged), 12)))
        for i, sheet in enumerate(tools.contact_sheets(pool)):
            if run.stopped():
                break
            run.event(phase="find", image=_data_url(sheet), text=f"Contact sheet {i + 1}...")
            out = vlm.generate(SCAN_PROMPT_SHEET.format(task=task), images=[sheet], should_stop=run.stopped,
                               on_text=lambda s: run.event(phase="find", text=s), **gen)
            for item in parse_list(out["text"]):
                try:
                    f = int(item["frame"])
                except (KeyError, TypeError, ValueError):
                    continue
                spans.append({"start": max(0, f - 3), "end": min(T - 1, f + 3), "problem": str(item.get("problem", "")),
                              "rank": 0})
    # strong cheap-check hits count even when the model missed them
    from .face_tools import to_ranges

    for a, b in to_ranges([f for f, d in flagged.items() if d["score"] >= 0.6]):
        worst = max(flagged[f]["score"] for f in range(a, b + 1) if f in flagged)
        spans.append({"start": a, "end": b, "problem": "; ".join(flagged[a]["reasons"]), "rank": 2 - worst})
    spans.sort(key=lambda s: s["start"])
    merged: list[dict] = []
    for s in spans:
        if merged and s["start"] <= merged[-1]["end"] + 2:
            merged[-1]["end"] = max(merged[-1]["end"], s["end"])
            merged[-1]["rank"] = min(merged[-1]["rank"], s["rank"])
            if s["problem"] and s["problem"] not in merged[-1]["problem"]:
                merged[-1]["problem"] += "; " + s["problem"]
        else:
            merged.append(dict(s))
    # what the model saw first, then the worst cheap-check spans; fixed in time order
    keep = sorted(merged, key=lambda s: s["rank"])[:max_spans]
    return [{k: v for k, v in s.items() if k != "rank"} for s in sorted(keep, key=lambda s: s["start"])]


def find_events(run: Run, vlm, tools, gen: dict) -> list[dict]:
    """Molmo-3 points to events in the real video; frames where the mesh disagrees become spans."""
    T, fps = tools.T, max(1e-3, tools.s.fps)
    frames = tools.sample(list(range(T)), 48)
    clip = tools.real_clip(frames)
    if clip is None:
        return []
    m = tools.mesh_measures()
    wrong = {"tongue": m["tongue_out_mm"] <= 4, "eyes": m["eyes_open"] >= 0.35, "mouth": m["mouth_mm"] < 8}
    out = []
    for name, ask, problem in EVENTS:
        if run.stopped():
            break
        run.event(phase="find", image=_data_url(clip["frames"][len(frames) // 2]), text=ask)
        res = vlm.generate(ask, video=clip, should_stop=run.stopped, **{**gen, "max_new_tokens": max(256, gen.get("max_new_tokens", 0))})
        times = sorted({float(p["time"]) for p in res.get("points", []) if "time" in p})
        hits = sorted({int(round(tm * fps)) for tm in times})
        bad = [f for f in hits if 0 <= f < T and wrong[name][f]]
        run.note(f"Video: '{ask}' at frames {hits or 'none'}; mesh disagrees at {bad or 'none'}.", phase="find")
        from .face_tools import to_ranges

        for a, b in to_ranges(bad, gap=max(2, int(fps * 0.3))):
            out.append({"start": max(0, a - 2), "end": min(T - 1, b + 2), "problem": problem, "rank": 0})
    return out


def generate_action(vlm, prompt, images, gen, run, on_text):
    """One turn; a reply cut by the token limit (no closing brace) is asked again once with twice the tokens."""
    out = vlm.generate(prompt, images=images, should_stop=run.stopped, on_text=on_text, **gen)
    act = parse_action(out["text"])
    if act is None and not run.stopped() and "{" in out["text"] and out["text"].count("{") > out["text"].count("}"):
        out = vlm.generate(prompt, images=images, should_stop=run.stopped, on_text=on_text,
                           **{**gen, "max_new_tokens": int(gen.get("max_new_tokens", 512)) * 2})
        act = parse_action(out["text"])
    return out, act


def fix_span(run: Run, vlm, tools, span: dict, task: str, template: str, gen: dict, steps: int,
             pointer, budget: list[int]) -> None:
    a, b = span["start"], span["end"]
    tools.range = (a, b)
    t = (a + b) // 2
    history: list[str] = []
    specs = tools.specs(pointer is not None)
    for _ in range(steps):
        if run.stopped() or budget[0] <= 0 or tools.done:
            return
        run.wait_if_paused(tools)
        budget[0] -= 1
        view = tools.view(t)
        measures = tools.measures_text(t) if hasattr(tools, "measures_text") else "not measured"
        prompt = template.format_map(_Fields(task=task, span_start=a, span_end=b, frames=tools.T, frame=t,
                                             state=tools.state_at(t) or "none", problems=span.get("problem") or "not given",
                                             measures=measures, tools=tools_text(specs),
                                             history="\n".join(history[-6:]) or "none"))
        run.event(phase="fix", frame=t, span=[a, b], image=_data_url(view), text="")
        out, act = generate_action(vlm, prompt, [view], gen, run, lambda s: run.event(phase="fix", frame=t, text=s))
        if act is None:
            history.append(f'(reply was not one JSON tool call: "{out["text"][:80]}")')
            run.note(f"[{t}] unreadable reply", frame=t)
            continue
        name, args = str(act.get("tool")), act.get("args") or {}
        res = tools.call(name, args, pointer=pointer)
        line = f'{name} {json.dumps(args)} -> {res["text"]}' + (f' ({act["why"]})' if act.get("why") else "")
        history.append(line)
        run.note(f"[{t}] {line}", frame=t, keys=len(tools.keys), edits=tools.edits_json())
        t = int(res.get("frame", t))
        if name in ("next", "finish"):
            return


def run_agent(vlm, tools, *, mode: str, task: str, template: str, gen: dict, max_steps: int, steps_per_span: int,
              max_spans: int, pointer=None, node_id=None, send=None) -> tuple[str, str, list[dict]]:
    run = Run(node_id, send)
    tools = tools.fork() if hasattr(tools, "fork") else tools
    task_line = f"Extra instructions: {task}" if task.strip() else ""
    hold = getattr(vlm, "hold", None)
    if hold:
        hold()
    try:
        if mode == "marked":
            from .face_tools import to_ranges

            spans = [{"start": a, "end": b, "problem": "marked by the user"} for a, b in to_ranges(tools.marks)]
            if not spans:
                run.note("No marked frames: mark frames in the Face Editor (M) or in marked_frames.")
        else:
            spans = find_spans(run, vlm, tools, task_line, gen, max_spans)
        run.note("Spans: " + (", ".join(f'{s["start"]}-{s["end"]} ({s["problem"]})' for s in spans) or "none"),
                 phase="spans", spans=spans)
        if mode != "scan":
            budget = [int(max_steps)]
            for i, span in enumerate(spans):
                if run.stopped() or budget[0] <= 0 or tools.done:
                    break
                run.note(f"Span {i + 1}/{len(spans)}: frames {span['start']}-{span['end']}", phase="fix")
                fix_span(run, vlm, tools, span, task_line, template, gen, steps_per_span, pointer, budget)
        else:
            tools.marks = sorted(set(tools.marks) | {f for s in spans for f in range(s["start"], s["end"] + 1)})
        state = "stopped" if run.stopped() else "done"
        run.note(f"Agent {state}: {len(tools.keys)} key(s).", phase=state, edits=tools.edits_json())
    finally:
        rel = getattr(vlm, "release", None)
        if rel:
            rel()
    return tools.edits_json(), "\n".join(run.log), spans


def register_routes() -> None:
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    routes = PromptServer.instance.routes

    @routes.post("/mfm/agent/{nid}/{action}")
    async def control(request):
        nid, action = request.match_info["nid"], request.match_info["action"]
        flags = AGENTS.setdefault(nid, {"stop": False, "pause": False})
        if action == "stop":
            flags.update(stop=True, pause=False)
        elif action == "pause":
            flags["pause"] = True
        elif action == "resume":
            flags["pause"] = False
        else:
            raise web.HTTPBadRequest(text="action: stop, pause or resume")
        return web.json_response(flags)
