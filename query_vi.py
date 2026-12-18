"""Turn a Vietnamese prompt into one scene hint (visual text plus on-screen/spoken words).

The prompt is never split into several events: the user adds later events themselves.
"""
import re
import unicodedata


QUOTED = re.compile(r'“([^”]+)”|"([^"]+)"|‘([^’]+)’')
# Leading connectives carry no visual meaning once the prompt is one scene.
LEADING_THEN = re.compile(r"^(?:sau đó|tiếp theo|kế tiếp|tiếp đến|rồi)\b[\s,:]*", re.I)
CUE = re.compile(
    r"\b(?:(?:(?:người dẫn(?: chương trình)?|phóng viên|nhân vật)\s+)?"
    r"(?:nhắc (?:đến|tới)|đề cập (?:đến|tới)|nói rằng|nói về|đọc rằng|nói(?=\s*[:：]))|"
    r"(?:trên màn hình\s+)?(?:xuất hiện dòng chữ|có (?:dòng |biển )?chữ|hiện (?:dòng )?chữ|"
    r"dòng chữ|phụ đề ghi|(?:trên )?biển (?:hiệu |báo )?(?:có )?(?:ghi|viết)))\s*[:：]?\s*", re.I)
QUESTION = re.compile(r"\b(?:ở đâu|là ai|là gì|là bao nhiêu|là nơi nào|đang làm gì|màu gì|"
                      r"tên gì|lúc nào|khi nào|địa (?:điểm|danh) nào|gì|nào)\s*[?!.]*$", re.I)
GENERIC = re.compile(r"(?:(?:đoạn|cảnh|video|địa điểm|nơi|sự kiện|nhân vật|người|đây|đó|này|"
                     r"trên|trong|được|quay|diễn ra|xảy ra|vậy|tên|của|là)\s*)+[?!.]*", re.I)


def plan_query(raw):
    if not isinstance(raw, str) or len(raw) > 4000:
        raise ValueError("Đề bài tối đa 4.000 ký tự.")
    raw = unicodedata.normalize("NFC", raw.strip())
    quotes = []

    def protect(match):
        quotes.append(next(value for value in match.groups() if value is not None))
        return f" \x00{len(quotes) - 1}\x00 "

    protected = QUOTED.sub(protect, raw.replace("\x00", " "))
    events = []
    for part in [protected]:
        scenes, words = [], []
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", part.strip()):
            sentence = re.sub(r"^(?:hãy |vui lòng )?(?:tìm (?:đoạn video|đoạn phim|khoảnh khắc|cảnh)|"
                              r"cho biết)\s*[:：]?\s+", "", sentence.strip(), flags=re.I)
            sentence = LEADING_THEN.sub("", sentence)
            question = QUESTION.search(sentence) if "?" in sentence else None
            if question:
                sentence = sentence[:question.start()].strip()
                if GENERIC.fullmatch(sentence):
                    continue
            phrases = [quotes[int(i)] for i in re.findall(r"\x00(\d+)\x00", sentence)]
            cue = CUE.search(sentence)
            if cue:
                tail = sentence[cue.end():].strip(" ,.:;!?")
                if tail and "\x00" not in tail:
                    phrases.append(tail)
                sentence = sentence[:cue.start()]
            scene = re.sub(r"\x00\d+\x00", "", sentence).strip(" ,.:;!?")
            if scene and not (cue and re.fullmatch(r"trên màn hình|người ta|trong video", scene, re.I)):
                scenes.append(scene)
            words.extend(phrases)
        if scenes or words:
            events.append({"text": " ".join(scenes), "words": " ".join(words)})
    if not events and raw:
        events.append({"text": raw, "words": ""})
    if len(events) > 8:
        raise ValueError("Một lần tìm hỗ trợ tối đa 8 sự kiện.")
    return events
