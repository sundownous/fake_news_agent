import re


_TRAILING_SUFFIX_PATTERN = re.compile(
    r"(?:"
    r"(?:이|가|라는\s*게|한다는\s*게|라는\s*말이|한다는\s*소문이|라는\s*소문이|라는\s*얘기가|라는\s*데|다는데)?\s*"
    r"(?:진짜야|진짜냐|진짜임|진짜인가요|진짜인가|진짜인지|"
    r"사실이야|사실이냐|사실임|사실인가요|사실인가|사실인지|"
    r"맞아|맞냐|맞음|맞나요|맞는지|"
    r"실화야|실화냐|실화임|실화인가요|"
    r"거짓말이야|거짓이야|가짜야|가짜인가요|"
    r"알려줘|알려주세요|확인해줘|확인해주세요|팩트체크\s*해줘|팩트체크\s*해주세요)"
    r")$"
)


def normalize_query(text: str) -> str:
    """
    말투·문장부호 변화('?', '!', '~', 'ㅋㅋ', '진짜야?' 등)에 결과가 흔들리지 않도록
    핵심 주장 텍스트를 표준 형태로 정규화합니다.
    숫자 소수점(3.5%)이나 날짜(2026.12.11) 내부의 마침표는 보존합니다.
    """
    if not text:
        return ""

    # 1. 말투용 특수기호 및 웃음 표현 제거 (마침표/숫자/한글/영문 보존)
    cleaned = str(text).strip()
    cleaned = re.sub(r"[?!~…ㅋㅎㅠㅜ]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    base_text = cleaned

    # 2. 문장 끝에 반복적으로 붙는 질문·구어체 어미 및 말미 마침표 제거
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = re.sub(r"[\s.,;:'\"`]+$", "", cleaned).strip()
        cleaned = _TRAILING_SUFFIX_PATTERN.sub("", cleaned).strip()

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if len(cleaned) >= 4 else base_text