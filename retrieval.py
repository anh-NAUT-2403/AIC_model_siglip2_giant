"""Local multimodal retrieval over the existing AIC exports."""
import base64
from collections import Counter, deque
from contextlib import closing
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from threading import Lock
import unicodedata
import uuid

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np
from query_vi import plan_query


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNTIME = ROOT / ".aic-runtime"
jetbot_packages = RUNTIME / "jetbot-packages"
if Path(sys.prefix).name.casefold() == "jetbot" and jetbot_packages.is_dir():
    sys.path.append(str(jetbot_packages))
# Vector set in use. Each one lives in data/features_v2/<model>/ with the same relative
# feature paths as the metadata, plus a run_config.json naming its model and image processor.
# The original base-224 vectors stay in data/features (index .aic-runtime/v1).
FEATURE_ROOT = DATA / "features_v2" / "siglip2-giant-opt-patch16-384"
FEATURE_PREFIX = FEATURE_ROOT.relative_to(DATA).as_posix()
MODEL = json.loads((FEATURE_ROOT / "run_config.json").read_text(encoding="utf-8"))
DIM = MODEL["feature_dim"]
TEXT_LENGTH = MODEL["text_preprocessing"]["max_length"]
INDEX_VERSION = "v2"
MODEL_FILES = ["*.json", "*.model", "*.safetensors", "*.txt"]
VISUAL_RANK_SCALE = 600
VISUAL_CANDIDATE_COUNT = 5000
VISUAL_CANDIDATE_FLOOR = 1 / (1 + (VISUAL_CANDIDATE_COUNT - 1) / VISUAL_RANK_SCALE)
EXPLICIT_WORD_WEIGHT = 1.4


def rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def dataset_file(relative, suffix):
    path = (DATA / relative).resolve()
    if not path.is_relative_to(DATA) or path.suffix.lower() != suffix:
        raise ValueError("Đường dẫn dữ liệu không hợp lệ.")
    return path


def fold(text):
    text = text.lower().replace("đ", "d")
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


TOKEN = re.compile(r"[^\W_]+")
STOP = set("va la cua tai trong nhung cac mot duoc voi thi ma o cho dang tren".split())


def spellings(term, vocabulary):
    """One missing, added, swapped or mistyped letter in a Vietnamese syllable."""
    if not 4 <= len(term) <= 14 or not term.isascii() or not term.isalpha():
        return []
    variants = set()
    for i in range(len(term) + 1):
        a, b = term[:i], term[i:]
        if b:
            variants.add(a + b[1:])
        if len(b) >= 2:
            variants.add(a + b[1] + b[0] + b[2:])
        for c in "abcdefghijklmnopqrstuvwxyz":
            variants.add(a + c + b)
            if b:
                variants.add(a + c + b[1:])
    variants.discard(term)
    return sorted((v for v in variants if vocabulary.get(v, 0) >= 2),
                  key=lambda v: (-vocabulary[v], v))[:3]


def match_words(text, phrase, aliases, wanted):
    tokens = list(TOKEN.finditer(text))
    terms = [fold(t[0]) for t in tokens]
    positions = [(i, aliases[t]) for i, t in enumerate(terms) if t in aliases]
    found = {key for _, key in positions}
    if not found:
        return None
    # Smallest excerpt containing all the distinct matched terms.
    counts = Counter()
    left = 0
    best = (len(tokens) + 1, 0, 0)
    for index, key in positions:
        counts[key] += 1
        while len(counts) == len(found):
            first, drop = positions[left]
            best = min(best, (index - first + 1, first, index))
            counts[drop] -= 1
            if not counts[drop]:
                del counts[drop]
            left += 1
    width, first, last = best
    padded = " " + " ".join(terms) + " "
    exact_at = padded.find(" " + " ".join(phrase) + " ")
    if exact_at >= 0:
        first = padded.count(" ", 0, exact_at)
        last = first + len(phrase) - 1
        quality = 1.0
    else:
        original = found.intersection(terms)
        coverage = (len(original) + 0.75 * (len(found) - len(original))) / len(wanted)
        if coverage < 0.4:
            return None
        quality = coverage * (0.55 + 0.35 * len(found) / width)
    start = tokens[max(0, first - 4)].start()
    end = tokens[min(len(tokens) - 1, last + 5)].end()
    return quality, text[start:end], sorted(set(terms[first:last + 1]).intersection(aliases))


def millis(seconds):
    return round(float(seconds) * 1000)


def top_indices(scores, count):
    count = min(count, len(scores))
    if count == 0:
        return np.empty(0, dtype=np.int32)
    ids = np.argpartition(-scores, count - 1)[:count]
    return ids[np.argsort(-scores[ids], kind="stable")]


def temporal_paths(times, event_scores, gap):
    """Best path ending at each frame, with strictly ascending timestamps."""
    previous = np.where(event_scores[0] > 0, event_scores[0], -np.inf)
    parents = []
    for current in event_scores[1:]:
        queue = deque()
        add = 0
        parent = np.full(len(times), -1, dtype=np.int32)
        values = np.full(len(times), -np.inf, dtype=np.float32)
        for i, time in enumerate(times):
            while add < i and times[add] < time:
                if np.isfinite(previous[add]):
                    while queue and previous[queue[-1]] <= previous[add]:
                        queue.pop()
                    queue.append(add)
                add += 1
            while queue and times[queue[0]] < time - gap:
                queue.popleft()
            if queue and current[i] > 0:
                parent[i] = queue[0]
                values[i] = previous[queue[0]] + current[i]
        parents.append(parent)
        previous = values
    return previous, parents


def build_index(directory):
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    video_keys = sorted(manifest)
    total = sum(job["num_keyframes"] for job in manifest.values())
    shot_dir = FEATURE_ROOT / "shot_additions" / "features"
    total += sum(np.load(path, mmap_mode="r", allow_pickle=False).shape[0] for path in shot_dir.glob("batch*/*.npy"))
    matrix = np.lib.format.open_memmap(directory / "vectors.npy", mode="w+", dtype=np.float32, shape=(total, DIM))
    with closing(sqlite3.connect(directory / "index.sqlite")) as db:
        db.executescript("""
            PRAGMA synchronous=OFF;
            CREATE TABLE videos (
                id INTEGER PRIMARY KEY, media TEXT UNIQUE, path TEXT, first_row INTEGER, end_row INTEGER,
                duration REAL, origin REAL, stream INTEGER
            );
            CREATE TABLE frames (
                id INTEGER PRIMARY KEY, video INTEGER, frame_no INTEGER, sec REAL, pts INTEGER, image TEXT
            );
            CREATE INDEX frames_video_number ON frames(video, frame_no);
            CREATE TABLE ocr (id INTEGER PRIMARY KEY, video INTEGER, sec REAL, text TEXT);
            CREATE TABLE asr (id INTEGER PRIMARY KEY, video INTEGER, start REAL, end REAL, text TEXT);
            CREATE INDEX ocr_time ON ocr(video, sec);
            CREATE INDEX asr_time ON asr(video, start);
            CREATE VIRTUAL TABLE ocr_fts USING fts5(text);
            CREATE VIRTUAL TABLE asr_fts USING fts5(text);
        """)
        position = 0
        for video_id, key in enumerate(video_keys, 1):
            job = manifest[key]
            base = list(rows(DATA / job["metadata_path"]))
            shot = list(rows(DATA / f"shot_additions/metadata/{key}.jsonl"))
            documents = sorted(base + shot, key=lambda row: (row["timestamp_sec"], row["frame_index"]))
            source_vectors = {}
            frame_records = []
            for offset, row in enumerate(documents):
                relative = row["feature_path"]
                if relative not in source_vectors:
                    vectors = np.load(dataset_file(f"{FEATURE_PREFIX}/{relative}", ".npy"), allow_pickle=False)
                    if vectors.ndim != 2 or vectors.shape[1] != DIM:
                        raise ValueError(f"Vector {relative} có kích thước {vectors.shape}, cần {DIM} chiều")
                    source_vectors[relative] = vectors
                number = position + offset
                matrix[number] = source_vectors[relative][row["feature_row"]]
                frame_records.append((number, video_id, row["frame_index"], row["timestamp_sec"],
                                      row["frame_pts"], row["keyframe_path"]))
            origin = base[0]["frame_pts"] * base[0]["time_base_num"] / base[0]["time_base_den"] - base[0]["timestamp_sec"]
            video = job["video"]
            name = Path(job["video_relative_path"]).name
            batch = key.split("/", 1)[0]
            db.execute("INSERT INTO videos VALUES (?,?,?,?,?,?,?,?)", (
                video_id, Path(name).stem, f"videos/{batch}/{name}", position,
                position + len(documents), video["duration_sec"], origin, video["video_stream_index"],
            ))
            db.executemany("INSERT INTO frames VALUES (?,?,?,?,?,?)", frame_records)
            position += len(documents)
            for row in rows(DATA / f"ocr/results/{key}.jsonl"):
                text = "\n".join(line["text"].strip() for line in row["lines"]
                                 if line.get("text") and line.get("conf", 1) >= 0.5)
                if text:
                    id_ = db.execute("INSERT INTO ocr(video,sec,text) VALUES (?,?,?)",
                                     (video_id, row["timestamp_sec"], text)).lastrowid
                    db.execute("INSERT INTO ocr_fts(rowid,text) VALUES (?,?)", (id_, fold(text)))
            for row in rows(DATA / f"asr/segments/{key}.jsonl"):
                text = row["text"].strip()
                if text:
                    id_ = db.execute("INSERT INTO asr(video,start,end,text) VALUES (?,?,?,?)",
                                     (video_id, row["start_sec"], row["end_sec"], text)).lastrowid
                    db.execute("INSERT INTO asr_fts(rowid,text) VALUES (?,?)", (id_, fold(text)))
            if video_id % 100 == 0 or video_id == len(video_keys):
                print(f"Chỉ mục dữ liệu: {video_id}/{len(video_keys)} video", flush=True)
        if position != total:
            raise ValueError(f"Vector và metadata lệch số dòng: {position}/{total}")
        matrix.flush()
        db.commit()
    del matrix


def open_index():
    RUNTIME.mkdir(exist_ok=True)
    final = RUNTIME / INDEX_VERSION
    if not final.exists():
        building = RUNTIME / f"building-{uuid.uuid4().hex}"
        building.mkdir()
        build_index(building)
        building.rename(final)
    return final


class Encoder:
    def __init__(self, device="auto"):
        self.models = {}
        self.lock = Lock()
        self.requested_device = device
        self.device = None

    def resolve_device(self):
        import torch
        if self.device is None:
            cuda_available = self.requested_device != "cpu" and torch.cuda.is_available()
            if self.requested_device == "cuda" and not cuda_available:
                raise RuntimeError("PyTorch không thấy CUDA. Mở bằng START-AIC-GPU.cmd trong môi trường jetbot.")
            self.device = torch.device("cuda" if cuda_available else "cpu")
            name = torch.cuda.get_device_name(self.device) if cuda_available else "CPU"
            print(f"SigLIP2: {name}", flush=True)
        return self.device

    def location(self):
        from huggingface_hub import snapshot_download
        try:
            return snapshot_download(MODEL["model_id"], revision=MODEL["model_revision_resolved"],
                                     cache_dir=RUNTIME / "huggingface", local_files_only=True,
                                     allow_patterns=MODEL_FILES)
        except Exception as error:
            raise RuntimeError(f"Thiếu checkpoint {MODEL['model_id']}. Chạy python app.py --download-model rồi thử lại.") from error

    def embedding(self, text=None, image=None):
        import torch
        from PIL import Image
        from tokenizers import Tokenizer
        from transformers import SiglipImageProcessor, SiglipTextModel, SiglipVisionModel
        kind = "image" if image else "text"
        with self.lock, torch.inference_mode():
            if kind not in self.models:
                device = self.resolve_device()
                dtype = torch.float32
                if device.type == "cpu":
                    torch.set_num_threads(min(6, os.cpu_count() or 1))
                elif torch.cuda.is_bf16_supported():
                    dtype = torch.bfloat16
                path = self.location()
                # Load straight in the target dtype: the giant checkpoint is ~7.5 GB in float32.
                options = {"local_files_only": True, "dtype": dtype}
                if kind == "image":
                    model = SiglipVisionModel.from_pretrained(path, **options)
                    processor = SiglipImageProcessor.from_dict(MODEL["image_processor"])
                else:
                    model = SiglipTextModel.from_pretrained(path, **options)
                    processor = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
                    processor.enable_truncation(max_length=TEXT_LENGTH)
                    processor.enable_padding(length=TEXT_LENGTH, pad_id=processor.token_to_id("<pad>"),
                                             pad_token="<pad>")
                model.to(device=device).eval()
                self.models[kind] = (model, processor)
            model, processor = self.models[kind]
            if kind == "image":
                with Image.open(BytesIO(image)) as picture:
                    if picture.width * picture.height > 12_000_000:
                        raise ValueError("Ảnh truy vấn vượt quá 12 megapixel.")
                    inputs = processor(images=picture.convert("RGB"), return_tensors="pt")
            else:
                tokens = processor.encode(" ".join(text.lower().split())).ids
                inputs = {"input_ids": torch.tensor([tokens], dtype=torch.long)}
            parameter = next(model.parameters())
            inputs = {key: tensor.to(device=parameter.device, dtype=parameter.dtype if tensor.is_floating_point() else tensor.dtype)
                      for key, tensor in inputs.items()}
            result = model(**inputs).pooler_output[0].float().cpu().numpy()
            norm = np.linalg.norm(result)
            if result.shape != (DIM,) or not np.isfinite(norm) or norm == 0:
                raise ValueError("Encoder trả vector không hợp lệ.")
            return result / norm


class Search:
    def __init__(self, directory, device="auto"):
        self.db_path = directory / "index.sqlite"
        self.matrix = np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
        self.encoder = Encoder(device)
        with self.db() as db:
            self.videos = {row["id"]: dict(row) for row in db.execute("SELECT * FROM videos ORDER BY id")}
            self.times = np.fromiter((row[0] for row in db.execute("SELECT sec FROM frames ORDER BY id")),
                                    dtype=np.float64, count=len(self.matrix))
        self.video_by_name = {video["media"]: video for video in self.videos.values()}
        self.video_ends = np.array([video["end_row"] for video in self.videos.values()])
        self.video_ids = np.array(list(self.videos))

    def db(self):
        db = sqlite3.connect(self.db_path)
        db.row_factory = sqlite3.Row
        return closing(db)

    @lru_cache(maxsize=24)
    def visual(self, text, image):
        scores = self.matrix @ self.encoder.embedding(text, image)
        estimate = np.empty(len(scores), dtype=np.float32)
        order = np.argsort(-scores, kind="stable")
        estimate[order] = 1 / (1 + np.arange(len(scores), dtype=np.float32) / VISUAL_RANK_SCALE)
        leaders = []
        for index in order[:VISUAL_CANDIDATE_COUNT]:
            video = int(self.video_ids[np.searchsorted(self.video_ends, index, side="right")])
            if video not in leaders:
                leaders.append(video)
                if len(leaders) == 50:
                    break
        return estimate, leaders

    @lru_cache(maxsize=2)
    def vocabulary(self, channel):
        with self.db() as db:
            db.execute(f"CREATE VIRTUAL TABLE temp.vocab USING fts5vocab(main, {channel}_fts, row)")
            return dict(db.execute("SELECT term,doc FROM vocab WHERE length(term) BETWEEN 3 AND 15"))

    def scope(self, text):
        """Video ids named by a filter such as "L01_V001", "L24" or "L23, L24_V005"; None means all."""
        tokens = [token for token in re.split(r"[\s,;]+", clean(text).upper()) if token]
        if not tokens:
            return None
        ids = set()
        for token in tokens:
            group = re.fullmatch(r"L(\d{1,3})_?", token)
            if token in self.video_by_name:
                ids.add(self.video_by_name[token]["id"])
            elif group:
                prefix = f"L{int(group[1]):02d}_"
                found = [video["id"] for name, video in self.video_by_name.items() if name.startswith(prefix)]
                if not found:
                    raise ValueError(f"Không tìm thấy cụm video {prefix[:-1]}.")
                ids.update(found)
            else:
                raise ValueError(f"Không tìm thấy video hoặc cụm “{token}”. Nhập dạng L01_V001 hoặc L24.")
        return tuple(sorted(ids))

    @lru_cache(maxsize=64)
    def words(self, channel, query, video_ids):
        if isinstance(video_ids, int):
            video_ids = (video_ids,)
        phrase = TOKEN.findall(fold(query))[:40]
        if not phrase:
            return []
        wanted = list(dict.fromkeys(t for t in phrase if t not in STOP)) or list(dict.fromkeys(phrase))
        aliases = {term: term for term in wanted}
        vocab = self.vocabulary(channel)
        for term in wanted:
            if vocab.get(term, 0) < 3:
                for variant in spellings(term, vocab):
                    aliases.setdefault(variant, term)
        times = "sec-1.2 AS start, sec+1.2 AS end" if channel == "ocr" else "start,end"
        condition = f" AND d.video IN ({','.join('?' * len(video_ids))})" if video_ids else ""
        scope = tuple(video_ids) if video_ids else ()
        full = '"' + " ".join(phrase) + '"'
        loose = " OR ".join(f'"{term}"' for term in aliases)
        hits = []
        with self.db() as db:
            candidates = {}
            for expression in dict.fromkeys([full, loose]):
                for row in db.execute(f"""SELECT d.id,d.video,{times},d.text FROM {channel}_fts AS f
                        JOIN {channel} AS d ON d.id=f.rowid
                        WHERE {channel}_fts MATCH ? {condition} ORDER BY rank LIMIT 450""", (expression, *scope)):
                    candidates.setdefault(row["id"], row)

            def record(row, match, start, end):
                quality, excerpt, terms = match
                hits.append(dict(video=row["video"], start=start, end=end, quality=quality,
                                 channel=channel, text=excerpt, terms=terms))

            boundaries = set()
            for number, row in candidates.items():
                match = match_words(row["text"], phrase, aliases, wanted)
                if match:
                    record(row, match, row["start"], row["end"])
                if len(wanted) < 2 or (match and match[0] == 1):
                    continue
                for neighbor in (number - 1, number + 1):
                    boundary = min(number, neighbor)
                    if boundary in boundaries:
                        continue
                    boundaries.add(boundary)
                    other = candidates.get(neighbor) or db.execute(
                        f"SELECT video,{times},text FROM {channel} WHERE id=?", (neighbor,)).fetchone()
                    if not other or other["video"] != row["video"]:
                        continue
                    a, b = (row, other) if number < neighbor else (other, row)
                    if b["start"] - a["end"] > 4:
                        continue
                    take = max(8, len(phrase) + 2)
                    lhs = " ".join(a["text"].split()[-take:])
                    rhs = " ".join(b["text"].split()[:take])
                    combined = match_words(lhs + " " + rhs, phrase, aliases, wanted)
                    if combined and all(combined[0] > (m[0] if m else 0) for m in
                                        (match_words(lhs, phrase, aliases, wanted),
                                         match_words(rhs, phrase, aliases, wanted))):
                        record(row, combined, min(a["end"], b["start"]) - 1.2,
                               max(a["end"], b["start"]) + 1.2)
        hits.sort(key=lambda hit: -hit["quality"])
        return hits[:450]

    def hint(self, hint, fixed_video, mode, warnings):
        query = clean(hint.get("text"))
        vector = clean(hint.get("vector"))
        ocr = clean(hint.get("ocr"))
        asr = clean(hint.get("asr"))
        words = clean(hint.get("words"))
        encoded = hint.get("image")
        sources = []
        if encoded and (not isinstance(encoded, str) or len(encoded) > 2_000_000):
            raise ValueError("Ảnh truy vấn quá lớn hoặc không hợp lệ.")
        image = base64.b64decode(encoded, validate=True) if encoded else None
        for text_input, image_input in [(vector or query, None), ("", image)]:
            if not text_input and not image_input:
                continue
            try:
                strength, leaders = self.visual(text_input, image_input)
                sources.append((strength, None, leaders, 1.25 if image_input else 1.0))
            except RuntimeError as error:
                if image_input or (vector and not (ocr or asr or words)):
                    raise
                warnings.add(str(error))
        hits = []
        for channel, specific in (("ocr", ocr), ("asr", asr)):
            term = specific or words or (query if not (ocr or asr) else "")
            if term:
                channel_hits = self.words(channel, term, fixed_video)
                if "vector" in hint and specific:
                    leaders = list(dict.fromkeys(hit["video"] for hit in channel_hits))[:100]
                    sources.append((None, channel_hits, leaders, EXPLICIT_WORD_WEIGHT))
                else:
                    hits.extend(channel_hits)
        if hits or words or query or ((ocr or asr) and "vector" not in hint):
            hits.sort(key=lambda hit: -hit["quality"])
            weight = EXPLICIT_WORD_WEIGHT if words or ocr or asr or len(query.split()) <= 4 else (1.0 if mode == "qa" else 0.85)
            sources.append((None, hits, list(dict.fromkeys(hit["video"] for hit in hits))[:100], weight))
        if not sources:
            raise ValueError("Nhập mô tả, chữ trên màn hình, lời thoại hoặc ảnh.")
        return sources

    def search(self, body):
        events = body.get("events")
        if events is None and "query" in body:
            events = [[hint] for hint in plan_query(body["query"])]
        if not isinstance(events, list) or not 1 <= len(events) <= 8 or any(
            not isinstance(event, list) or not 1 <= len(event) <= 6 or
            any(not isinstance(hint, dict) for hint in event) for event in events
        ):
            raise ValueError("Thêm từ 1 đến 8 sự kiện có gợi ý.")
        fixed = self.scope(body.get("video"))
        target = int(body.get("target", len(events) - 1))
        gap = float(body.get("gap", 45))
        if not 0 <= target < len(events) or not 0.2 <= gap <= 600:
            raise ValueError("Sự kiện hoặc khoảng cách thời gian không hợp lệ.")
        warnings = set()
        sections = [[source for hint in event for source in self.hint(hint, fixed, body.get("mode"), warnings)]
                    for event in events]
        candidates = set(fixed) if fixed else {video_id for sources in sections for _, _, leaders, _ in sources for video_id in leaders}
        per_video = 12 if fixed and len(fixed) == 1 else 3
        results = []
        for video_id in candidates:
            video = self.videos[video_id]
            first, end = video["first_row"], video["end_row"]
            times = self.times[first:end]
            event_scores = []
            event_matches = []
            for sources in sections:
                score = np.zeros(len(times), dtype=np.float32)
                supported = np.zeros(len(times), dtype=bool)
                matches = {}
                has_visual = any(visual is not None for visual, _, _, _ in sources)
                for visual, hits, _, weight in sources:
                    if visual is not None:
                        strength = visual[first:end]
                        score += strength * weight
                        supported |= strength >= VISUAL_CANDIDATE_FLOOR
                    elif hits:
                        lexical = np.zeros(len(times), dtype=np.float32)
                        for rank, hit in enumerate(hits):
                            if hit["video"] != video_id:
                                continue
                            left = np.searchsorted(times, hit["start"])
                            right = np.searchsorted(times, hit["end"], side="right")
                            if left == right:
                                near = [i for i in (left - 1, left) if 0 <= i < len(times)]
                                center = (hit["start"] + hit["end"]) / 2
                                match = min(near, key=lambda i: abs(times[i] - center))
                                if abs(times[match] - center) <= 2:
                                    left, right = match, match + 1
                            value = weight * hit["quality"] / (1 + rank / 5000)
                            for pos in range(left, right):
                                if value > lexical[pos]:
                                    lexical[pos] = value
                                if pos not in matches or value > matches[pos][0]:
                                    matches[pos] = (value, hit)
                        score += lexical
                        supported |= lexical > (0.45 * weight if has_visual else 0)
                if len(sections) > 1:
                    score[~supported] = 0
                event_scores.append(score / sum(source[3] for source in sources))
                event_matches.append(matches)
            score, parents = temporal_paths(times, event_scores, gap)
            picked = []
            for ending in top_indices(score, 32):
                if not np.isfinite(score[ending]) or score[ending] <= 0:
                    continue
                chain = [int(ending)]
                for parent in reversed(parents):
                    chain.append(int(parent[chain[-1]]))
                chain.reverse()
                if any(event_scores[i][pos] <= 0 for i, pos in enumerate(chain)):
                    continue
                time = times[ending]
                if any(abs(time - other) < 4 for other in picked):
                    continue
                picked.append(time)
                evidence = [matches[pos][1] if pos in matches else None for matches, pos in zip(event_matches, chain)]
                results.append((float(score[ending]) / len(events), video, [first + pos for pos in chain], evidence))
                if len(picked) >= per_video:
                    break
        results.sort(key=lambda row: (-row[0], row[1]["id"], row[2]))
        with self.db() as db:
            output = []
            for score, video, chain, evidence in results[:36]:
                moments = [frame_dict(db.execute("SELECT * FROM frames WHERE id=?", (number,)).fetchone())
                           for number in chain]
                output.append({
                    "video": video["media"], "video_id": video["id"], "duration": video["duration"], "score": round(score, 4),
                    "frame": moments[target], "events": moments, "matches": evidence,
                })
        return {"results": output, "warnings": sorted(warnings)}

    def evidence(self, video_id, times):
        evidence = {}
        with self.db() as db:
            for channel in ("ocr", "asr"):
                records = {}
                for sec in times:
                    if channel == "ocr":
                        sql = "SELECT sec AS start, sec AS end, text FROM ocr WHERE video=? AND sec BETWEEN ? AND ? ORDER BY abs(sec-?) LIMIT 8"
                    else:
                        sql = "SELECT start,end,text FROM asr WHERE video=? AND end>=? AND start<=? ORDER BY abs((start+end)/2-?) LIMIT 8"
                    for row in db.execute(sql, (video_id, sec - 5, sec + 5, sec)):
                        records.setdefault(row["text"], dict(row))
                evidence[channel] = list(records.values())[:12]
        return evidence


def clean(value):
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > 4000:
        raise ValueError("Văn bản truy vấn tối đa 4.000 ký tự.")
    return value.strip()


def frame_dict(row):
    return {"id": row["id"], "frame": row["frame_no"], "time": row["sec"], "ms": millis(row["sec"])}
