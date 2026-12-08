"""A tiny fake ComfyUI server: accepts uploads and prompts, 'renders' frames, serves /history and /view."""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np


class MockComfy:
    def __init__(self, fail_prompts: int = 0, missing_nodes: tuple = ()):
        self.missing_nodes = set(missing_nodes)
        self.prompts: dict[str, dict] = {}
        self.files: dict[str, bytes] = {}
        self.history: dict[str, dict] = {}
        self.uploads = 0
        self.fail_prompts = fail_prompts
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == "/system_stats":
                    return self._json({"system": {}})
                if u.path.startswith("/object_info/"):
                    cls = u.path.split("/")[-1]
                    return self._json({} if cls in srv.missing_nodes else {cls: {"input": {}}})
                if u.path.startswith("/history/"):
                    pid = u.path.split("/")[-1]
                    return self._json({pid: srv.history[pid]} if pid in srv.history else {})
                if u.path == "/view":
                    q = parse_qs(u.query)
                    key = f"{q['subfolder'][0]}/{q['filename'][0]}"
                    b = srv.files[key]
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
                self._json({"error": "not found"}, 404)

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path == "/upload/image":
                    srv.uploads += 1
                    return self._json({"name": f"up{srv.uploads}.png", "subfolder": "animate", "type": "input"})
                if self.path == "/prompt":
                    prompt = json.loads(body)["prompt"]
                    pid = uuid.uuid4().hex
                    srv.prompts[pid] = prompt
                    srv._render(pid, prompt)
                    return self._json({"prompt_id": pid, "number": 0, "node_errors": {}})
                self._json({"error": "not found"}, 404)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def _node(self, prompt, title):
        for nid, n in prompt.items():
            if n["_meta"]["title"] == title:
                return nid, n
        raise KeyError(title)

    def _render(self, pid, prompt):
        if self.fail_prompts > 0:
            self.fail_prompts -= 1
            self.history[pid] = {"outputs": {}, "status": {"status_str": "error", "completed": False,
                                 "messages": [["execution_error", {"exception_message": "boom"}]]}}
            return
        if not any(n["_meta"]["title"] == "Save Frames" for n in prompt.values()):   # e.g. encode-only graphs
            outputs = {}
            for lid, lnode in prompt.items():
                if lnode["class_type"] == "SaveLatent":
                    lsub, lbase = lnode["inputs"]["filename_prefix"].rsplit("/", 1)
                    name = f"{lbase}_00001_.latent"
                    self.files[f"{lsub}/{name}"] = b"fake latent"
                    outputs[lid] = {"latents": [{"filename": name, "subfolder": lsub, "type": "output"}]}
            self.history[pid] = {"outputs": outputs,
                                 "status": {"status_str": "success", "completed": True, "messages": []}}
            return
        try:
            _, i2v = self._node(prompt, "Image To Video")
        except KeyError:  # official template (replay): find it by class
            i2v = next(n for n in prompt.values() if n["class_type"] == "WanImageToVideo")
        sid, save = self._node(prompt, "Save Frames")
        size = i2v["inputs"] if "width" in i2v["inputs"] else self._node(prompt, "Anchor Resize")[1]["inputs"]  # SVI
        w, h, n = size["width"], size["height"], i2v["inputs"]["length"]
        n = n if isinstance(n, int) else 9  # a link (template's duration*fps expression)
        prefix = save["inputs"]["filename_prefix"]
        sub, base = prefix.rsplit("/", 1)
        files = []
        for t in range(n):
            img = np.full((h, w, 3), 255, np.uint8)
            cv2.circle(img, (w // 2 + t, h // 2), 30, (0, 0, 0), 2)
            name = f"{base}_{t + 1:05d}_.png"
            self.files[f"{sub}/{name}"] = cv2.imencode(".png", img)[1].tobytes()
            files.append({"filename": name, "subfolder": sub, "type": "output"})
        outputs = {sid: {"images": files}}
        latent = [(nid, nd) for nid, nd in prompt.items() if nd["class_type"] == "SaveLatent"]
        if latent:
            lid, lnode = latent[0]
            lsub, lbase = lnode["inputs"]["filename_prefix"].rsplit("/", 1)
            name = f"{lbase}_00001_.latent"
            self.files[f"{lsub}/{name}"] = b"fake latent"
            outputs[lid] = {"latents": [{"filename": name, "subfolder": lsub, "type": "output"}]}
        self.history[pid] = {"outputs": outputs,
                             "status": {"status_str": "success", "completed": True, "messages": []}}

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
