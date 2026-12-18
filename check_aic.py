"""Smoke checks using the actual local corpus."""
import base64
import json
import os
import sys
from io import BytesIO
from unittest.mock import patch

import numpy as np

from app import Player
from query_vi import plan_query
from llm_query import rewrite_query
from retrieval import DATA, Search, open_index, temporal_paths


times = np.array([0., 1., 5., 7.])
score, parents = temporal_paths(times, np.array([[1., 0., 5., 0.], [0., 3., 0., 4.]]), 3)
assert int(np.argmax(score)) == 3 and parents[0][3] == 2

search = Search(open_index(), device="cuda" if "--cuda" in sys.argv else "auto")
assert len(search.videos) == 726 and len(search.matrix) == 315_801
player = Player(search)
video = search.video_by_name["L01_V001"]
_, frames = player.window(video["id"], 310)
assert frames[300]["ms"] == 12000 and frames[310]["ms"] == 12400
assert player.still(video["id"], 310).startswith(b"\xff\xd8")
assert search.search({"events": [[{"ocr": "Bến Thành"}]]})["results"]
assert plan_query("Một người đẩy xe. Sau đó phóng viên nhắc đến triều cường. Đoạn này quay ở đâu?") == [
    {"text": "Một người đẩy xe", "words": "triều cường"}]
assert len(plan_query("Con lân parkour lên cột rồi đứng thẳng.\nTiếp theo khán giả vỗ tay")) == 1
assert plan_query('Có chữ “trước rồi sau”')[0]["words"] == "trước rồi sau"
assert plan_query("Người mặc áo đỏ đang làm gì?")[0]["text"] == "Người mặc áo đỏ"
assert search.search({"query": "Phóng viên nhắc đến đáng chú ý sau đây các tỉnh miền trung",
                      "video": video["media"]})["results"][0]["matches"][0]["quality"] == 1
typo_hits = search.words("asr", "hamburrg", video["id"])
assert typo_hits and "hamburg" in typo_hits[0]["terms"]
assert search.scope("l24") == search.scope("L24_") and len(search.scope("L24")) > 1
assert search.scope("L01_V001, L1") == search.scope("L01") and search.scope("") is None
try:
    search.scope("L99")
except ValueError:
    pass
else:
    raise AssertionError("Unknown cluster was accepted")
clustered = search.search({"events": [[{"words": "triều cường"}]], "video": "L01, L02"})["results"]
assert clustered and all(row["video"][:4] in ("L01_", "L02_") for row in clustered)
partial = search.search({"events": [[{"words": "triều cường tại Cần Thơ"}]]})["results"]
assert any({"trieu", "cuong", "can", "tho"}.issubset(row["matches"][0]["terms"]) for row in partial[:5])

# Exercise the provider response boundary without charging for routine checks.
prompt = "Phóng viên nhắc đến triều cường."
hints = [{"vector": "", "ocr": "", "asr": "triều cường"}]
response = {"status": "completed", "output": [{"type": "message", "content": [
    {"type": "output_text", "text": json.dumps({"hints": hints})}]}]}
with patch.dict(os.environ, {"OPENAI_API_KEY": "test"}), patch("llm_query.urlopen") as provider:
    provider.return_value = BytesIO(json.dumps(response).encode())
    assert rewrite_query(prompt) == hints
    outbound = json.loads(provider.call_args.args[0].data)
    assert outbound["input"] == prompt and outbound["store"] is False
    provider.return_value = BytesIO(b'{"status":"incomplete","output":[]}')
    try:
        rewrite_query(prompt)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Incomplete model output was accepted")

with patch.object(search, "visual", return_value=(None, [])) as visual, patch.object(search, "words", return_value=[]) as lexical:
    for key in ("vector", "ocr", "asr"):
        hint = dict.fromkeys(("vector", "ocr", "asr"), "")
        hint[key] = "manh mối"
        assert len(search.hint(hint, None, "kis", set())) == 1
        if key == "vector":
            visual.assert_called_once_with("manh mối", None)
            lexical.assert_not_called()
        else:
            visual.assert_not_called()
            lexical.assert_called_once_with(key, "manh mối", None)
        visual.reset_mock()
        lexical.reset_mock()
    assert len(search.hint(dict.fromkeys(hint, "manh mối"), None, "kis", set())) == 3

first, end = video["first_row"], video["end_row"]
anchor, next_scene, later_scene = first + np.searchsorted(search.times[first:end], [0., 9., 18.])
early = np.full(len(search.matrix), 0.01, dtype=np.float32)
late = early.copy()
early[anchor] = 0.9
late[next_scene], late[later_scene] = 0.8, 0.7
query = {"events": [[{"text": "cảnh đầu"}], [{"text": "cảnh tiếp theo"}]], "video": video["media"]}
with patch.object(search, "visual", side_effect=lambda text, _: (
    early if text == "cảnh đầu" else late, [video["id"]]
)), patch.object(search, "words", return_value=[]):
    first_target = search.search({**query, "target": 0})["results"]
    last_target = search.search({**query, "target": 1})["results"]
    assert len(first_target) == len(last_target) == 2
    assert [(row["events"], row["score"]) for row in first_target] == [
        (row["events"], row["score"]) for row in last_target
    ]
    assert first_target[0]["frame"]["id"] == anchor and last_target[0]["frame"]["id"] == next_scene
    late[:] = 0.01
    assert not search.search(query)["results"]

if "--encoder" in sys.argv:
    with search.db() as db:
        frame = db.execute("SELECT * FROM frames WHERE video=? AND frame_no=300", (video["id"],)).fetchone()
    image = base64.b64encode((DATA / frame["image"]).read_bytes()).decode()
    results = search.search({"events": [[{"image": image}]]})["results"]
    assert results[0]["video"] == video["media"] and results[0]["frame"]["frame"] == 300
    results = search.search({"events": [[{"text": "người đang đi bộ trên đường"}]], "video": video["media"]})
    assert results["results"] and not results["warnings"]
    if "--cuda" in sys.argv:
        assert set(search.encoder.models) == {"image", "text"}
        assert all(next(model.parameters()).is_cuda for model, _ in search.encoder.models.values())
print("AIC smoke checks passed")
