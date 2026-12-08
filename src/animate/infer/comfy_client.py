"""Minimal ComfyUI HTTP client: upload, queue, wait, download."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import requests


class ComfyError(RuntimeError):
    pass


class ComfyClient:
    def __init__(self, server: str = "http://127.0.0.1:8188", timeout: float = 30.0):
        self.server = server.rstrip("/")
        self.timeout = timeout
        self.client_id = uuid.uuid4().hex
        self.session = requests.Session()

    def _url(self, path: str) -> str:
        return f"{self.server}{path}"

    def wait_ready(self, max_wait: float = 600.0, poll: float = 3.0) -> dict:
        """Block until the server answers (model folders scanned, custom nodes loaded)."""
        deadline = time.time() + max_wait
        last: Exception | None = None
        while time.time() < deadline:
            try:
                r = self.session.get(self._url("/system_stats"), timeout=self.timeout)
                if r.ok:
                    return r.json()
            except requests.RequestException as e:
                last = e
            time.sleep(poll)
        raise ComfyError(f"ComfyUI at {self.server} not ready after {max_wait}s: {last}")

    def has_node(self, class_type: str) -> bool:
        """Is this node type installed (custom nodes load at startup; a missing pack fails here, not mid-run)?"""
        r = self.session.get(self._url(f"/object_info/{class_type}"), timeout=self.timeout)
        return r.ok and class_type in (r.json() or {})

    def upload_image(self, path: str | Path, subfolder: str = "animate") -> str:
        path = Path(path)
        with open(path, "rb") as f:
            r = self.session.post(
                self._url("/upload/image"),
                files={"image": (path.name, f, "image/png")},
                data={"subfolder": subfolder, "type": "input", "overwrite": "true"},
                timeout=self.timeout,
            )
        if not r.ok:
            raise ComfyError(f"upload failed ({r.status_code}): {r.text[:500]}")
        j = r.json()
        return f"{j['subfolder']}/{j['name']}" if j.get("subfolder") else j["name"]

    def queue(self, prompt: dict) -> str:
        r = self.session.post(self._url("/prompt"), json={"prompt": prompt, "client_id": self.client_id},
                              timeout=self.timeout)
        if not r.ok:
            raise ComfyError(f"queue rejected ({r.status_code}): {r.text[:2000]}")
        j = r.json()
        if j.get("node_errors"):
            raise ComfyError(f"node errors: {j['node_errors']}")
        return j["prompt_id"]

    def wait(self, prompt_id: str, timeout: float = 3600.0, poll: float = 2.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            r = self.session.get(self._url(f"/history/{prompt_id}"), timeout=self.timeout)
            r.raise_for_status()
            hist = r.json().get(prompt_id)
            if hist:
                status = hist.get("status", {})
                if status.get("status_str") == "error":
                    msgs = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
                    raise ComfyError(f"execution error: {msgs[-1][1] if msgs else status}")
                if status.get("completed", True):
                    return hist
            time.sleep(poll)
        raise ComfyError(f"timed out after {timeout}s waiting for {prompt_id}")

    def output_files(self, hist: dict, node_id: str | None = None) -> list[dict]:
        files = []
        for nid, out in hist.get("outputs", {}).items():
            if node_id is not None and nid != node_id:
                continue
            for items in out.values():
                if isinstance(items, list):
                    files += [f for f in items if isinstance(f, dict) and "filename" in f]
        return files

    def download(self, file: dict, dest: str | Path) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = self.session.get(self._url("/view"), params={
            "filename": file["filename"], "subfolder": file.get("subfolder", ""), "type": file.get("type", "output"),
        }, timeout=max(self.timeout, 120))
        r.raise_for_status()
        dest.write_bytes(r.content)
        return dest
