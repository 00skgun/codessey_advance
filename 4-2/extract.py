"""한국어 문장에서 문자열을 찾고 의미가 같은 표기를 통일한다."""

from datetime import date
import re
from urllib.parse import urlsplit, urlunsplit

# 로컬의 점·더하기와 여러 단계의 영문 도메인을 허용한다.
EMAIL = re.compile(
    r"(?<![\w.+-])([a-zA-Z0-9_%+-]+(?:\.[a-zA-Z0-9_%+-]+)*@(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,})(?![a-zA-Z0-9_-])"
)
# 02, 01x, 지역번호와 070을 3~4자리 국번 및 4자리 끝 번호와 결합한다.
PHONE = re.compile(r"(?<!\d)(02|01[016789]|0[3-6][1-5]|070)[. -]?(\d{3,4})[. -]?(\d{4})(?!\d)")
# 연월일 표기 또는 같은 구분자가 반복되는 네 자리 연도 양력 날짜만 허용한다.
DATE = re.compile(
    r"(?<!\d)(\d{4})(?:년\s*(\d{1,2})월\s*(\d{1,2})일|([./-])(\d{1,2})\4(\d{1,2}))(?!\d)"
)
# 원화는 억·만 단위와 천/백/십을 결합한다. 달러는 $ 정수로 제한한다.
NUM = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
GROUP = rf"(?:(?:{NUM})?천\s*)?(?:(?:{NUM})?백\s*)?(?:(?:{NUM})?십\s*)?(?:{NUM})?"
MONEY = re.compile(
    rf"(?<![\d,.$])(?:\$\s*{NUM}(?!\d|[.,]\d)|(?=[0-9천백십])(?:{GROUP}\s*억\s*)?(?:{GROUP}\s*만\s*)?{GROUP}\s*원)"
)
# HTTP(S)와 www 주소를 인식하고 문장 끝의 구두점은 후처리한다.
URL = re.compile(
    r"""(?<![a-zA-Z0-9])(?:https?://|www\.)(?:[a-z0-9-]+\.)+[a-z]{2,}(?::[0-9]+)?(?:[/?#][a-z0-9._~:/?#\[\]@!$&'()*+,;=%-]*)?""",
    re.I,
)
# 억·만 사이의 묶음에서 생략된 1(예: 천)을 복원한다.
PARTS = re.compile(r"(\d*)([천백십])|(\d+)")


def money(raw):
    clean = raw.replace(",", "").replace(" ", "").replace("원", "").replace("$", "")
    total = 0
    for unit, scale in [("억", 10**8), ("만", 10**4), ("", 1)]:
        if unit and unit not in clean:
            continue
        group, clean = clean.split(unit, 1) if unit else (clean, "")
        part = sum(
            int(n or 1) * {"천": 1000, "백": 100, "십": 10}[u] if u else int(end)
            for n, u, end in PARTS.findall(group)
        )
        total += part * scale
    return total


def extract(text):
    """동일 종류 안에서 원문 순서와 중복을 보존하고 금액에는 통화도 붙인다."""
    result = {"email": [], "phone": [], "date": [], "money": [], "url": []}
    for m in URL.finditer(text):
        addr = m[0].rstrip(".,;!?)")
        u = urlsplit(addr if "://" in addr else "https://" + addr)
        result["url"].append(
            urlunsplit((u.scheme.lower(), u.netloc.lower(), u.path, u.query, u.fragment))
        )
    text = URL.sub(" ", text)
    for addr in EMAIL.findall(text):
        local, domain = addr.rsplit("@", 1)
        result["email"].append(local + "@" + domain.lower())
    for parts in PHONE.findall(text):
        result["phone"].append("-".join(parts))
    for year, m1, d1, sep, m2, d2 in DATE.findall(text):
        try:
            result["date"].append(date(int(year), int(m1 or m2), int(d1 or d2)).isoformat())
        except ValueError:
            continue
    for m in MONEY.finditer(text):
        result["money"].append(
            {"amount": money(m[0]), "currency": "USD" if m[0].startswith("$") else "KRW"}
        )
    return result
