"""Start the AIC retrieval workspace on http://127.0.0.1:8765."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import re
import shutil
import subprocess
from urllib.parse import parse_qs, urlsplit
import webbrowser
from query_vi import plan_query
from llm_query import rewrite_query

from retrieval import MODEL, MODEL_FILES, ROOT, RUNTIME, Search, dataset_file, frame_dict, millis, open_index


WEB = ROOT / "web"
MAX_REQUEST = 16_000_000


def media_command(arguments):
    try:
        return subprocess.run(arguments, check=True, capture_output=True, timeout=30).stdout
    except (FileNotFoundError, subprocess.SubprocessError) as error:
        raise ValueError("Không đọc được khung hình từ MP4. Kiểm tra FFmpeg và thử mở lại đoạn.") from error


class Player:
    def __init__(self, search):
        self.search = search

    def video(self, number):
        if number not in self.search.videos:
            raise ValueError("Video không có trong kho.")
        return self.search.videos[number]

    def window(self, number, frame):
        video = self.video(number)
        with self.search.db() as db:
            references = db.execute("SELECT frame_no,pts,sec FROM frames WHERE video=? ORDER BY frame_no", (number,)).fetchall()
        if frame < 0:
            raise ValueError("Số frame không hợp lệ.")
        anchor = min(references, key=lambda row: abs(row["frame_no"] - frame))
        frames = self.probe(number, anchor["frame_no"], anchor["sec"])
        if frame not in frames:
            raise ValueError("Frame nằm ngoài khoảng video có thể giải mã.")
        return video, frames

    def window_at(self, number, seconds):
        video = self.video(number)
        if not 0 <= seconds <= video["duration"] + 1:
            raise ValueError("Mốc thời gian nằm ngoài video.")
        with self.search.db() as db:
            anchor = db.execute("SELECT frame_no,sec FROM frames WHERE video=? ORDER BY abs(sec-?) LIMIT 1",
                                (number, seconds)).fetchone()
        return video, self.probe(number, anchor["frame_no"], anchor["sec"])

    @lru_cache(maxsize=40)
    def probe(self, number, anchor, center):
        video = self.video(number)
        movie = dataset_file(video["path"], ".mp4")
        with self.search.db() as db:
            anchors = {row["pts"]: row["frame_no"] for row in db.execute(
                "SELECT pts,frame_no FROM frames WHERE video=? AND sec BETWEEN ? AND ?",
                (number, max(0, center - 28), center + 25))}
        for lookback, period in [(6, 22), (24, 58)]:
            position = max(0, center - lookback)
            data = json.loads(media_command(["ffprobe", "-v", "error", "-select_streams", str(video["stream"]),
                "-read_intervals", f"{position:.6f}%+{period}", "-show_frames",
                "-show_entries", "frame=pts,best_effort_timestamp,best_effort_timestamp_time",
                "-of", "json", str(movie)]))
            sequence = []
            offsets = {}
            for row in data["frames"]:
                if "best_effort_timestamp_time" not in row:
                    continue
                pts = int(row.get("pts", row["best_effort_timestamp"]))
                absolute = float(row["best_effort_timestamp_time"])
                if pts in anchors:
                    offset = anchors[pts] - len(sequence)
                    offsets[offset] = offsets.get(offset, 0) + 1
                sequence.append((pts, absolute))
            if not offsets:
                continue
            offset = max(offsets, key=offsets.get)
            frames = {}
            for i, (pts, absolute) in enumerate(sequence, offset):
                elapsed = max(0.0, absolute - video["origin"])
                if i >= 0 and center - 8 <= elapsed <= center + 8:
                    frames[i] = {"frame": i, "pts": pts, "time": elapsed, "ms": millis(elapsed)}
            if anchor in frames:
                return frames
        raise ValueError("Không đồng bộ được PTS của video với metadata.")

    @lru_cache(maxsize=32)
    def still(self, number, frame):
        video, frames = self.window(number, frame)
        target = frames[frame]
        seek = max(0.0, target["time"] - 2.0)
        image = media_command(["ffmpeg", "-v", "error", "-ss", f"{seek:.6f}", "-copyts",
            "-i", str(dataset_file(video["path"], ".mp4")), "-map", f"0:{video['stream']}", "-an",
            "-vf", f"select=eq(pts\\,{target['pts']}),scale=1280:720:force_original_aspect_ratio=decrease",
            "-frames:v", "1", "-c:v", "mjpeg", "-q:v", "3", "-f", "image2pipe", "-"])
        if not image.startswith(b"\xff\xd8"):
            raise ValueError("Không trích được ảnh đúng PTS của frame này.")
        return image


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def json(self, status, value):
        self.reply(status, json.dumps(value, ensure_ascii=False).encode("utf-8"))

    def same_origin(self):
        host = self.headers.get("Host", "")
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        if host not in allowed or (origin and origin != f"http://{host}"):
            return False
        return self.headers.get("Sec-Fetch-Site", "") != "cross-site"

    def send_video(self, path):
        size = path.stat().st_size
        start, end = 0, size - 1
        chunk = self.headers.get("Range")
        if chunk:
            found = re.fullmatch(r"bytes=(\d*)-(\d*)", chunk)
            try:
                if not found or not any(found.groups()):
                    raise ValueError
                if not found[1]:
                    start = max(0, size - int(found[2]))
                else:
                    start = int(found[1])
                    end = min(end, int(found[2])) if found[2] else end
                if not 0 <= start <= end < size:
                    raise ValueError
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if chunk else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        remaining = end - start + 1
        self.send_header("Content-Length", str(remaining))
        if chunk:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command != "HEAD":
            with path.open("rb") as source:
                source.seek(start)
                while remaining > 0:
                    block = source.read(min(remaining, 512 * 1024))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)

    def handle_route(self):
        if not self.same_origin():
            return self.json(403, {"error": "Chỉ mở ứng dụng qua localhost."})
        request = urlsplit(self.path)
        path = request.path
        query = parse_qs(request.query)
        search = self.server.search
        player = self.server.player

        def number(name):
            return int(query.get(name, ["-1"])[0])

        if self.command == "POST":
            if path not in ("/api/search", "/api/plan", "/api/rewrite"):
                return self.json(404, {"error": "Không tìm thấy."})
            if self.headers.get_content_type() != "application/json":
                return self.json(415, {"error": "Yêu cầu phải có định dạng JSON."})
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST:
                return self.json(413, {"error": "Yêu cầu tìm kiếm quá lớn."})
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Yêu cầu tìm kiếm không hợp lệ.")
            if path == "/api/plan":
                return self.json(200, {"hints": plan_query(body.get("query"))})
            if path == "/api/rewrite":
                return self.json(200, {"hints": rewrite_query(body.get("query"))})
            return self.json(200, search.search(body))
        if path in ("/", "/style.css", "/app.js"):
            asset = WEB / ("index.html" if path == "/" else path[1:])
            return self.reply(200, asset.read_bytes(), mimetypes.guess_type(asset)[0] + "; charset=utf-8")
        if path == "/api/status":
            return self.json(200, {"videos": len(search.videos), "frames": len(search.matrix)})
        if path == "/api/browse":
            scope = search.scope(query.get("video", [""])[0])
            single = bool(scope) and len(scope) == 1
            if scope:
                videos = [search.videos[video_id] for video_id in scope]
                videos = videos if single else videos[::max(1, len(videos) // 12)][:12]
            else:
                videos = list(search.videos.values())[::75][:9]
            items = []
            with search.db() as db:
                for video in videos:
                    start, end = video["first_row"], video["end_row"]
                    indexes = range(start, end, max(1, (end - start) // 12)) if single else [start + (end - start) // 3]
                    for index in list(indexes)[:12]:
                        frame = frame_dict(db.execute("SELECT * FROM frames WHERE id=?", (index,)).fetchone())
                        items.append({"video": video["media"], "video_id": video["id"], "duration": video["duration"],
                                      "frame": frame, "events": [frame]})
            return self.json(200, {"results": items})
        if path == "/api/thumb":
            with search.db() as db:
                row = db.execute("SELECT image FROM frames WHERE id=?", (number("id"),)).fetchone()
            if not row:
                return self.json(404, {"error": "Không tìm thấy keyframe."})
            return self.reply(200, dataset_file(row["image"], ".jpg").read_bytes(), "image/jpeg")
        if path == "/api/video":
            return self.send_video(dataset_file(player.video(number("id"))["path"], ".mp4"))
        if path == "/api/still":
            return self.reply(200, player.still(number("id"), number("frame")), "image/jpeg")
        if path == "/api/window":
            if "time" in query:
                video, frames = player.window_at(number("id"), float(query["time"][0]))
            else:
                video, frames = player.window(number("id"), number("frame"))
            return self.json(200, {"video": video["media"], "frames": list(frames.values())})
        if path == "/api/evidence":
            video = player.video(number("id"))
            seconds = [float(sec) for sec in query.get("t", [])[:8]]
            if not all(0 <= sec <= video["duration"] + 1 for sec in seconds):
                raise ValueError("Mốc thời gian bằng chứng không hợp lệ.")
            return self.json(200, search.evidence(video["id"], seconds))
        return self.json(404, {"error": "Không tìm thấy."})

    def do_GET(self):
        try:
            self.handle_route()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except (ValueError, TypeError, KeyError, OverflowError, OSError) as error:
            self.json(400, {"error": str(error)})
        except RuntimeError as error:
            self.json(503, {"error": str(error)})

    do_HEAD = do_GET
    do_POST = do_GET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Mở trình duyệt khi máy chủ sẵn sàng.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Thiết bị dùng để chạy encoder SigLIP2.")
    parser.add_argument("--download-model", action="store_true")
    args = parser.parse_args()
    if args.download_model:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL["model_id"], revision=MODEL["model_revision_resolved"],
                          cache_dir=RUNTIME / "huggingface",
                          allow_patterns=MODEL_FILES)
        return
    if not all(shutil.which(name) for name in ("ffprobe", "ffmpeg")):
        parser.error("Cần FFmpeg và ffprobe trong PATH để xem từng frame.")
    search = Search(open_index(), device=args.device)
    if args.device == "cuda":
        try:
            search.encoder.resolve_device()
        except RuntimeError as error:
            parser.error(str(error))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.search = search
        server.player = Player(search)
        print(f"Local http://127.0.0.1:{server.server_port}", flush=True)
        if args.open:
            webbrowser.open(f"http://127.0.0.1:{server.server_port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
