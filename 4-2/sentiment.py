"""자체 구축한 일반·쇼핑 어휘와 국소 부정 및 강조 규칙."""

from pathlib import Path
import re

LEX = {}
DOMAIN = set()
for line in Path(__file__).with_name("lexicon.txt").read_text(encoding="utf8").splitlines():
    if not line or line.startswith("#"):
        continue
    weight, domain, *words = line.split()
    for word in words:
        if word in LEX:
            raise ValueError(word)
        LEX[word] = int(weight)
        if domain == "쇼핑":
            DOMAIN.add(word)

# 한글 어절과 절 경계를 분리한다. 문장부호 너머로 부정을 전파하지 않는다.
TOKEN = re.compile(r"[가-힣]+|[.,!?;]")
# 기본형 어간 뒤에 붙을 수 있는 빈도 높은 활용과 조사를 제한한다.
ENDING = re.compile(
    r"(?:다|다니|아|어|요|아요|어요|습니다|네요|네|군요|고|지만|아서|어서|았어요|었어요|았다|었다|았고|었고|은|는|이|가|도|만|던|한|하게|한데|한건|게|지|음|점|하다|해|해요|합니다|했어요|했다|이에요|예요|이다|입니다|인|으로|이라|라|고요)?"
)
# 뒤따르는 부정 보조 용언만 한 어절 범위에서 검사한다.
NEG_END = re.compile(r"^(않|못하|못했|아니|아닌|없)")
BOOST = {
    "아주": 1.5,
    "정말": 1.5,
    "매우": 1.5,
    "너무": 1.5,
    "진짜": 1.5,
    "엄청": 2,
    "완전": 2,
    "굉장히": 2,
}
FORMS = {}
for word in LEX:
    stem = word[:-1] if word.endswith("다") else word
    FORMS[stem] = word
    if stem.endswith("하"):
        for form in ("해", "했", "합", "한", "할"):
            FORMS[stem[:-1] + form] = word
FORMS.update(
    {
        "빨라": "빠르다",
        "빨랐": "빠르다",
        "나빠": "나쁘다",
        "나빴": "나쁘다",
        "예뻐": "예쁘다",
        "비싸": "비싸다",
        "아쉬워": "아쉽다",
        "기뻐": "기쁘다",
        "느려": "느리다",
        "쉬워": "쉽다",
        "어려워": "어렵다",
        "부드러워": "부드럽다",
        "귀여워": "귀엽다",
        "고마워": "고맙다",
        "저렴해": "저렴하다",
        "만족스러워": "만족스럽다",
    }
)
STEMS = sorted(FORMS, key=len, reverse=True)


def match(token):
    if token in LEX:
        return token
    for stem in STEMS:
        if token.startswith(stem) and ENDING.fullmatch(token[len(stem) :]):
            return FORMS[stem]


def analyze(text, rules=True):
    """부정어 수의 홀짝으로 부호를 정한 뒤 인접한 강조어를 곱한다."""
    tokens = TOKEN.findall(text)
    hits = []
    for i, t in enumerate(tokens):
        word = match(t)
        if not word:
            continue
        left = tokens[max(0, i - 2) : i]
        right = tokens[i + 1 : i + 3]
        prefix = bool(left and left[-1] in {"안", "못"})
        suffix = bool(right and NEG_END.match(right[0]))
        # '좋지 않은 것은 아니다'의 두 부정은 서로 상쇄한다.
        double = (
            suffix
            and len(right) > 1
            and right[1] in {"건", "것은", "게"}
            and tokens[i + 3 : i + 4]
            and tokens[i + 3].startswith("아니")
        )
        neg = (int(prefix) + int(suffix) + int(bool(double))) if rules else 0
        before = left[:-1] if prefix else left
        factor = BOOST.get(before[-1], 1.0) if before and rules else 1.0
        value = LEX[word] * (-1) ** neg * factor
        hits.append(
            dict(token=t, word=word, base=LEX[word], negations=neg, weight=factor, score=value)
        )
    score = sum(h["score"] for h in hits)
    return dict(
        score=score, label="긍정" if score > 0 else "부정" if score < 0 else "중립", hits=hits
    )
