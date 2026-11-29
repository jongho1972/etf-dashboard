"""목적별 ETF 추천 생성 (주 1회, GitHub Actions). 순위는 코드, AI는 제외 검토·문구만 (2026-11-29 개편).

흐름
  1. 후보(코드): 시총·상장기간·레버리지 필터 + 같은 상품 중복 제거 → 묶음 자격(`자격` 열)
  2. 1차 명단(코드): 묶음마다 목적 순위(`RANKERS`) 상위 SHORTLIST_N개. 한 종목은 앞 묶음 하나에만
  3. 제외 검토(AI 3명, 병렬): 웹 검색으로 구조 위험을 확인해 종목마다 keep/exclude/unsure + 근거
  4. 최종 선정(코드): 근거 있는 exclude가 MIN_EXCLUDE표 이상이면 제외, 나머지를 순위대로 MAX_PICKS개.
     직전 추천 종목은 순위 HOLD_RANK 안이면 우선 유지(주간 교체 완화)
  5. 문구: 카드 이유·유의·소수 의견만 AI가 작성
  6. 검증 통과 시 expert_picks.json 저장, 실패 시 기존 파일 유지 + 종료코드 1

카드의 수치(배당률·수익률·시총)는 json에 넣지 않고 app.py가 스냅샷에서 직접 읽는다.
이전 구조(AI 제안 → 찬반 투표로 선정)는 목적(예: 월배당 최대)보다 투표 성향이 결과를 정해 바꿨다.

사용: python expert_picks.py [--dry-run | --shortlist]   (--shortlist는 API 없이 1차 명단만 출력)
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import anthropic
import pandas as pd

BASE = Path(__file__).resolve().parent
PARQUET = BASE / "etf_data.parquet"
WEEKLY = BASE / "etf_weekly.parquet"   # build_snapshot.py가 저장하는 1년 주간 총수익률(열=Symbol)
OUT = BASE / "expert_picks.json"

MODEL = "claude-opus-5-5"
KST = timezone(timedelta(hours=9))
MIN_CAP = 1000          # 시총(억원)
MAX_PICKS = 3           # 묶음당 최대 종목 수
SHORTLIST_N = 6         # 묶음당 AI 검토에 올리는 순위 상위 수
MIN_EXCLUDE = 2         # 3명 중 근거 있는 제외 판정이 이 수 이상이면 제외
HOLD_RANK = 5           # 직전 추천 종목은 순위가 이 안이면 우선 유지
HISTORY_KEEP = 26       # 이력 보관 주 수
PRICE_IN, PRICE_OUT, PRICE_SEARCH = 4, 20, 0.01   # $/1M 토큰, $/검색 (비용 로그용)
# select_default.MONTHLY_LABELS와 같은 값. 그 모듈은 yfinance를 import해 생성 워크플로에 쓰지 않는다
MONTHLY_LABELS = ["월초", "월중"]

# 묶음 자격 조건(코드로 강제). 프롬프트 지시만으로는 원금 잠식형 고분배 상품을 막지 못했다
# 월배당(2026-11-29 A안, 목적 = 원금 유지 안에서 월배당 최대). 원금은 분배금을 꺼내 쓴다고 보고 실제 종가로 판정한다
INCOME_MIN_YIELD = 4.0     # 1Y배당률 하한(%)
INCOME_YOUNG_MAX_YIELD = 15  # 상장 2년 미만은 2Y 원금을 확인할 수 없어 배당률 상한으로 대신(%)
INCOME_MIN_KEEP = 90       # 1Y보유원금유지율 하한(%) — 시작일 하나의 운에 기대지 않게
INCOME_MIN_TREND = -20     # 분배추세 하한(%) — 분배금 삭감 중인 상품 제외
INCOME_MAX_DD = -25        # 1Y최대낙폭 하한(%) — 최근 1년 안에 산 사람의 원금 손실 폭 제한
# 단일종목 기초 상품(주로 단일종목 커버드콜)은 분배 재원이 한 종목 변동성에 달려 제외
SINGLE_STOCK_PAT = (r"팔란티어|테슬라|엔비디아|애플|마이크로소프트|아마존|메타|알파벳|구글|브로드컴|"
                    r"코인베이스|스트래티지|삼성전자|SK하이닉스|현대차")
DEF_ELIG_CORR, DEF_ELIG_VOL, DEF_ELIG_DD = 0.3, 10, -15   # 방어: 주식상관 이하·1Y변동성 이하·1Y최대낙폭 초과
# 장기 성장(2026-11-29 A안): 광범위 시장 지수형만. 2년 수익률 순위는 테마 급등(기간 효과)이 그대로 1위가 돼
# 10년 보유 목적과 어긋났다. 이름 끝이 시장 대표 지수명인 상품만 받고 커버드콜·채권혼합·액티브(종목 선택형)는 뺀다
GROWTH_BROAD_PAT = (r"200(?:TR)?$|200 ?TR$|코스피$|코스닥150$|S&P500(?:TR)?(?:\(H\))?$|나스닥100(?:\(H\))?$|"
                    r"MSCI ?선진국|전세계|토탈월드|다우존스30$")   # 미국배당다우존스는 배당 100종목 팩터 지수라 제외(11-29 검토)
GROWTH_EXCLUDE_PAT = r"커버드콜|채권|혼합|액티브"
MIN_WEEKS_CORR = 26  # 상관 최소 표본(build_snapshot.MIN_WEEKS와 같은 값, 그 모듈은 yfinance를 import해 쓰지 않는다)
# 주간 수익률 상관이 이 이상이면 사실상 같은 지수로 보고 시총 1위만 남긴다. 0.9면 S&P500·나스닥100(0.92)까지
# 묶여 0.95(KODEX 200·코스피 0.99, S&P500·MSCI선진국 0.97은 묶이고 나스닥100은 따로, 2026-11-29 실측)
CLUSTER_CORR = 0.95


def _income_ok(d: pd.DataFrame) -> pd.Series:
    """월배당 + 배당률 하한 + 1Y·2Y 주가 원금 유지(상장 2년 미만은 배당률 상한) + 1년 보유 원금 유지율
    + 분배금 삭감 없음 + 낙폭 제한 + 단일종목 제외. 지표가 NaN이면(이력 부족) 그 조건은 통과로 본다."""
    two_y = d["2Y수익률"].notna()
    principal = (d["1Y수익률"] >= 0) & ((two_y & (d["2Y수익률"] >= 0))
                                        | (~two_y & (d["1Y배당률"] <= INCOME_YOUNG_MAX_YIELD)))
    return (d["배당일"].isin(MONTHLY_LABELS) & (d["1Y배당률"] >= INCOME_MIN_YIELD) & principal
            & (d["1Y보유원금유지율"].fillna(100) >= INCOME_MIN_KEEP)
            & (d["분배추세"].fillna(0) >= INCOME_MIN_TREND)
            & (d["1Y최대낙폭"] > INCOME_MAX_DD)
            & ~d["Name"].str.contains(SINGLE_STOCK_PAT, regex=True))


def _growth_ok(d: pd.DataFrame) -> pd.Series:
    return (d["Name"].str.contains(GROWTH_BROAD_PAT, regex=True)
            & ~d["Name"].str.contains(GROWTH_EXCLUDE_PAT, regex=True))


def _defense_ok(d: pd.DataFrame) -> pd.Series:
    return (d["주식상관"] <= DEF_ELIG_CORR) & (d["1Y변동성"] <= DEF_ELIG_VOL) & (d["1Y최대낙폭"] > DEF_ELIG_DD)


BUNDLES = [
    {"key": "income", "title": "월배당 현금흐름",
     "target": "매달 생활비·현금흐름이 필요한 분",
     "criteria": f"월배당 중 1·2년 주가 원금 이상, 1년 보유 원금 유지율 {INCOME_MIN_KEEP}% 이상, 1년 낙폭 {INCOME_MAX_DD}% 이내 → 배당률 높은 순",
     "brief": f"매달 분배금이 나오고 분배금을 꺼내 써도 원금(주가)이 유지되는 상품 중 배당률이 높은 것. 자격(코드 확인): 배당주기 월초·월중, "
              f"1Y배당률 {INCOME_MIN_YIELD:g}% 이상, 1Y·2Y 주가 원금 이상(상장 2년 미만은 배당률 {INCOME_YOUNG_MAX_YIELD}% 이하), "
              f"1Y보유원금유지율 {INCOME_MIN_KEEP}% 이상, 분배추세 {INCOME_MIN_TREND}% 이상, 1Y최대낙폭 {INCOME_MAX_DD}%보다 얕음, 단일종목 기초 제외. "
              "자격 종목 중에서는 배당률이 높을수록 목적에 맞는다. 상장 2년 미만 상품은 같은 전략의 오래된 상품이 2년 원금을 지켰는지 확인한다.",
     "ok": _income_ok},
    {"key": "growth", "title": "장기 성장",
     "target": "10년 이상 길게 모아갈 분",
     "criteria": "광범위 시장 지수형(같은 지수는 시총 1위만) → 2년 연환산 총수익 높은 순",
     "brief": "총수익(가격+배당) 최대. 자격(코드 확인): 광범위 시장 지수형(KOSPI200·코스피·코스닥150·S&P500·나스닥100·"
              "선진국·전세계·다우존스30)만, 커버드콜·채권혼합·액티브 제외. 같은 시장(주간 상관 0.9 이상)은 시총 1위만 남기고 "
              "2년 연환산 총수익률 순으로 줄 세운다. 높은 변동성은 장기 보유 전제라 제외 사유가 아니다.",
     "ok": _growth_ok},
    {"key": "defense", "title": "안정·방어",
     "target": "변동성을 줄이거나 대기 자금을 둘 분",
     "criteria": f"주식과 따로 움직이고 1년 변동성 {DEF_ELIG_VOL}% 이하 중 변동성 대비 수익이 가장 효율적인 상품 → 1년 총수익 높은 순",
     "brief": f"하락장 완충·현금성·채권 등 주식과 다르게 움직이는 상품. 자격(코드 확인): 주식상관 {DEF_ELIG_CORR} 이하, "
              f"1Y변동성 {DEF_ELIG_VOL}% 이하, 1Y최대낙폭 {DEF_ELIG_DD}%보다 얕음. 목적은 변동성 최소 + 총수익 최대라 "
              "자기보다 변동성이 낮으면서 1Y 총수익도 높은 상품이 있으면 뺀다(효율적 경계). 남은 상품을 1Y 총수익 순으로 줄 세운다.",
     "ok": _defense_ok},
]
BUNDLE_KEYS = [b["key"] for b in BUNDLES]
# 1차 명단을 뽑는 순서. 앞 묶음에 들어간 종목은 뒤 묶음에서 뺀다(성장은 자격 조건이 없어 마지막)
SHORTLIST_ORDER = ["income", "defense", "growth"]

EXPERTS = [
    {"key": "macro", "name": "거시·자산배분",
     "lens": "금리·환율·경기 사이클·자산 간 상대 매력도. 지금 어떤 자산군 비중이 유리한지 본다."},
    {"key": "income", "name": "배당·인컴",
     "lens": "분배금의 지속 가능성, 커버드콜 구조(상승 여력 제한·원금 잠식), 배당 성장성, 세후 분배율을 본다."},
    {"key": "risk", "name": "위험관리",
     "lens": "최대 하락폭, 쏠림·중복 노출, 환헤지 여부, 총보수·규모·유동성, 상품 구조의 숨은 위험을 본다."},
]

# 레버리지·인버스·단기 트레이딩용 상품은 일반 방문자 추천 대상에서 제외
EXCLUDE_PAT = r"레버리지|인버스|2X|3X|선물인버스|곱버스|울트라"

GUARDRAIL = (
    "이 결과는 공개 웹사이트에 '정보 제공용'으로 게시된다. "
    "'매수하세요', '지금 사야 한다', '수익 보장' 같은 권유·단정 표현을 쓰지 말고 "
    "'~에 적합합니다', '~점이 강점입니다', '~위험이 있습니다'처럼 서술한다. 개인 상황을 단정하지 않는다."
)


# ── 1. 후보 ────────────────────────────────────────────────
# 후보는 기본 필터를 통과한 전체. 아래 기준은 거르지 않고 표의 '주목' 열로만 표시한다
N_INCOME, N_GROWTH, N_PER_CATEGORY = 30, 30, 5
# 방어: 주식과 따로 움직이면서 변동이 과하지 않거나(금·장기채·리츠), 변동 자체가 작은 상품(채권·현금성)
DEF_MAX_CORR, DEF_MAX_VOL, LOW_VOL_MAX = 0.3, 35, 8
# 최근 부진: 3M 총수익률이 같은 분류 중앙값보다 이만큼(%p) 이상 낮으면 표시. 가산점이 아니라 원인 확인용 경고
WEAK_GAP = -10


def _same_product(name: pd.Series) -> pd.Series:
    """운용사명(첫 단어)을 뗀 이름. 'KODEX 머니마켓액티브'와 'TIGER 머니마켓액티브'를 같은 상품으로 본다."""
    return name.str.split(n=1).str[1].fillna(name).str.replace(" ", "")


def _growth_score(d: pd.DataFrame) -> pd.Series:
    """1년·2년(연환산) 총수익률과 위험 대비 1년 총수익률의 백분위 평균. 상장 2년 미만은 2년 항목을 빼고 평균."""
    ranks = pd.concat([
        d["1Y총수익률"].rank(pct=True),
        d["2Y연환산총수익률"].rank(pct=True),
        (d["1Y총수익률"] / d["1Y변동성"].clip(lower=1)).rank(pct=True),
    ], axis=1)
    return ranks.mean(axis=1)


def build_candidates(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df["시총"] >= MIN_CAP) & (~df["상장1Y미만"])]
    d = d[~d["Name"].str.contains(EXCLUDE_PAT, regex=True)]
    # 운용사만 다른 같은 상품은 시총 1위만 남긴다(표 길이 절약, 전문가는 대표 상품으로 판단)
    d = d.sort_values("시총", ascending=False)
    d = d[~_same_product(d["Name"]).duplicated()].copy()
    vol = d["1Y변동성"]
    tags = {
        "배당": d[d["배당일"].isin(MONTHLY_LABELS)].nlargest(N_INCOME, "1Y배당률").index,
        "성장": _growth_score(d).nlargest(N_GROWTH).index,
        "대표": d.groupby("분류").head(N_PER_CATEGORY).index,   # d는 시총순
        "방어": d.index[((d["주식상관"] <= DEF_MAX_CORR) & (vol <= DEF_MAX_VOL)) | (vol <= LOW_VOL_MAX)],
    }
    d["주목"] = ["·".join(t for t, idx in tags.items() if i in idx) or "-" for i in d.index]
    gap = d["3M총수익률"] - d.groupby("분류")["3M총수익률"].transform("median")
    d["최근"] = (gap <= WEAK_GAP).map({True: "부진", False: "-"})
    ok = {b["key"]: b["ok"](d) for b in BUNDLES}
    d["자격"] = ["·".join(k for k, m in ok.items() if m[i]) or "-" for i in d.index]
    return d.sort_values(["분류", "시총"], ascending=[True, False])


# 후보 표 열 → 머리글. 값 없음은 "-"
TABLE_COLS = {"Symbol": "코드", "Name": "상품명", "분류": "분류", "시총": "시총(억원)", "1Y배당률": "1Y배당률",
              "1Y총수익률": "1Y총수익", "2Y연환산총수익률": "2Y연환산총수익(상장 2년 미만 -)",
              "3M총수익률": "3M총수익", "1Y변동성": "1Y변동성", "1Y최대낙폭": "1Y최대낙폭",
              "1Y수익률": "1Y주가", "2Y수익률": "2Y주가(상장 2년 미만 -)",
              "1Y보유원금유지율": "1Y보유원금유지율(월배당 자격용, 분배락으로 주가가 빠지는 채권·현금형은 해석 안 함)",
              "분배추세": "분배추세(월배당 최근3회/12회 평균-1)",
              "주식상관": "주식상관(KOSPI200·S&P500 중 큰 값)", "배당일": "배당주기",
              "주목": "주목(배당=월배당 배당률 상위·성장=1Y·2Y·위험조정 상위·대표=분류별 시총 상위·방어=저상관·저변동)",
              "최근": f"최근(부진=3M총수익이 같은 분류 중앙값보다 {-WEAK_GAP}%p 이상 낮음)",
              "자격": "자격(이 종목을 넣을 수 있는 묶음키)"}


def _cell(col, v) -> str:
    if isinstance(v, float):
        return "-" if pd.isna(v) else f"{v:.2f}" if col == "주식상관" else f"{v:.1f}"
    return str(v)


def candidates_table(c: pd.DataFrame, extra: dict | None = None) -> str:
    cols = {**TABLE_COLS, **(extra or {})}
    lines = ["(수치 단위는 %, 시총은 억원, 주식상관은 -1~1)", " | ".join(cols.values())]
    for r in c[list(cols)].itertuples(index=False):
        lines.append(" | ".join(_cell(col, v) for col, v in zip(cols, r)))
    return "\n".join(lines)


# ── API 공통 ───────────────────────────────────────────────
client = None


def _text(resp) -> str:
    return "".join(b.text for b in resp.content if b.type == "text")


def _sources(resp) -> list:
    return [{"title": r.title, "url": r.url} for b in resp.content
            if b.type == "web_search_tool_result" and isinstance(b.content, list) for r in b.content]


def call(system, user, *, tools=None, schema=None, effort="medium"):
    """pause_turn(서버 도구 반복 한도)을 이어 받으며 최종 응답과 출처를 돌려준다."""
    messages = [{"role": "user", "content": user}]
    kw = {"model": MODEL, "max_tokens": 16000, "system": system,
          "output_config": {"effort": effort}}
    if tools:
        kw["tools"] = tools
    if schema:
        kw["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    sources = []
    for _ in range(5):
        resp = client.messages.create(messages=messages, **kw)
        usage.append(resp.usage)   # pause_turn 이어받기도 각각 과금된다
        sources += _sources(resp)
        if resp.stop_reason != "pause_turn":
            break
        messages.append({"role": "assistant", "content": resp.content})
    if resp.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"응답 비정상 종료: {resp.stop_reason}")
    return resp, list({s["url"]: s for s in sources}.values())   # URL 중복 제거


usage = []


# ── 2. 1차 명단 (코드) ─────────────────────────────────────
# 묶음키 → 점수(클수록 목적에 맞음)
RANKERS = {
    "income": lambda d: d["1Y배당률"],                    # 원금 유지 자격 안에서 배당률 최대
    "growth": lambda d: d["2Y연환산총수익률"].fillna(-1e9),  # 광범위 지수 군집 대표 중 총수익 최대(상장 2년 미만은 맨 뒤)
    "defense": lambda d: d["1Y총수익률"],                 # 효율적 경계 위에서 총수익 최대
}


def _corr_representatives(d: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """시총 큰 순으로 훑어, 이미 고른 대표와 주간 상관 CLUSTER_CORR 이상이면 건너뛴다.
    환헤지(H)형은 같은 지수여도 환율 때문에 상관이 낮게 나와 이름으로 한 번 더 묶는다."""
    d = d.sort_values("시총", ascending=False)
    d = d[~_same_product(d["Name"]).str.replace("(H)", "", regex=False).duplicated()]
    corr = weekly.reindex(columns=d["Symbol"]).corr(min_periods=MIN_WEEKS_CORR)
    reps = []
    for sym in d["Symbol"]:
        if all(not (corr.at[sym, r] >= CLUSTER_CORR) for r in reps):   # 상관 NaN(표본 부족)은 다른 시장으로 본다
            reps.append(sym)
    return d[d["Symbol"].isin(reps)]


def _efficient_frontier(d: pd.DataFrame) -> pd.DataFrame:
    """변동성 낮은 순으로 훑어 1Y 총수익이 지금까지의 최고보다 높은 상품만 남긴다."""
    d = d.sort_values(["1Y변동성", "1Y총수익률"], ascending=[True, False])
    return d[d["1Y총수익률"] > d["1Y총수익률"].cummax().shift(fill_value=float("-inf"))]


PREFILTERS = {"growth": _corr_representatives, "defense": lambda d, _w: _efficient_frontier(d)}


def shortlist(cand: pd.DataFrame, weekly: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """묶음키 → 자격 종목을 점수순으로 정렬한 표(열 '순위'·'묶음' 추가, 상위 SHORTLIST_N개)."""
    used, out = set(), {}
    for key in SHORTLIST_ORDER:
        d = cand[cand["자격"].str.contains(key) & ~cand["Symbol"].isin(used)].copy()
        if key in PREFILTERS:
            d = PREFILTERS[key](d, weekly)
        d["점수"] = RANKERS[key](d)
        d["묶음"] = key
        d = d.sort_values("점수", ascending=False).head(SHORTLIST_N)
        d["순위"] = range(1, len(d) + 1)
        used |= set(d["Symbol"])
        out[key] = d
    return {k: out[k] for k in BUNDLE_KEYS}


# ── 3. 제외 검토 (AI 3명) ───────────────────────────────────
def bundles_brief() -> str:
    return "\n".join(f"- {b['key']} ({b['title']}): {b['brief']}" for b in BUNDLES)


REVIEW_CHECKS = (
    "분배 재원(배당·옵션 프리미엄·원본 중 원본 비중), 옵션 매도 비율·행사가·만기, ETF 기초자산과 옵션 기초자산이 같은지, "
    "합성(스왑 거래상대방), 환헤지(H) 여부, 총보수+기타비용, 괴리율·추적오차, 거래대금, 명칭·운용 방식 변경·상장폐지 공시, "
    "상장 2년 미만이면 같은 전략의 오래된 상품이 2년 원금을 지켰는지, 운용사·지수 관련 최근 뉴스"
)

REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "market_view": {"type": "string"},
        "reviews": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "bundle": {"type": "string", "enum": BUNDLE_KEYS},
                "symbol": {"type": "string"},
                "verdict": {"type": "string", "enum": ["keep", "exclude", "unsure"]},
                "reason": {"type": "string"},
                "evidence": {"type": "string"},
            },
            "required": ["bundle", "symbol", "verdict", "reason", "evidence"],
            "additionalProperties": False}},
    },
    "required": ["market_view", "reviews"],
    "additionalProperties": False,
}


def review(expert, table, ref, today, brief):
    system = (
        f"당신은 한국 상장 ETF를 다루는 {expert['name']} 전문가다. 관점: {expert['lens']}\n"
        "목적별 ETF 추천의 제외 검토자다. 순위는 코드가 목적에 맞게 이미 매겼고, 당신은 순위를 바꾸지 않는다. "
        "목적에 맞지 않게 만드는 구조적 위험이나 사실(상품 구조·공시·뉴스)이 있는 종목만 제외를 판정한다. " + GUARDRAIL
    )
    user = (
        f"오늘은 {today}(KST)다. 웹 검색으로 이번 주 금리·환율·주식시장 상황을 확인하고, 아래 1차 명단 종목을 점검하라"
        f"(검색은 꼭 필요한 만큼만). 점검 항목: {REVIEW_CHECKS}.\n\n"
        f"[묶음 목적과 자격]\n{brief}\n\n[1차 명단 — 묶음키·순위 포함, 대시보드 스냅샷]\n{table}\n\n"
        f"[참고: 월배당 자격에서 빠진 월배당 상품(배당률 {INCOME_MIN_YIELD:g}% 이상) — 같은 전략의 오래된 상품 원금 확인용, 검토 대상 아님]\n{ref}\n\n"
        "명단의 모든 줄에 verdict를 정하라.\n"
        "- keep: 목적에 맞고 구조적 문제를 찾지 못함\n"
        "- exclude: 목적을 해치는 구체적 문제가 있음. '다른 종목이 더 낫다'·'시장 전망이 나쁘다'는 제외 사유가 아니다. "
        "evidence에 근거 URL이나 후보 표의 어느 수치인지를 반드시 적는다(근거가 비면 제외로 세지 않는다)\n"
        "- unsure: 점검 항목을 확인하지 못했거나 판단이 엇갈림(제외로 세지 않는다)\n"
        "reason은 한국어 1문장(50자 안팎). reason·evidence에서 다른 종목은 6자리 코드가 아니라 상품명으로 쓰고, '분배금' 대신 '배당'으로 쓴다(화면에 그대로 공개된다). "
        "market_view는 당신 관점의 이번 주 시장 판단 2문장."
    )
    tools = [{"type": "web_search_20260209", "name": "web_search", "max_uses": 5}]
    resp, sources = call(system, user, tools=tools, schema=REVIEW_SCHEMA)
    return {"expert": expert, **json.loads(_text(resp)), "sources": sources[:5]}


# ── 4. 최종 선정 (코드) ─────────────────────────────────────
def select(short, reviews, prev_picks):
    """묶음키 → 최종 종목 dict 목록, 제외 목록. prev_picks: 묶음키 → 직전 추천 종목코드 집합."""
    by = {}   # (묶음, 코드) → 전문가별 판정
    for r in reviews:
        for v in r["reviews"]:
            by.setdefault((v["bundle"], v["symbol"]), []).append({**v, "expert": r["expert"]["name"]})
    final, excluded = {}, []
    for key, d in short.items():
        rows = []
        for row in d.itertuples():
            vs = by.get((key, row.Symbol), [])
            n_ex = sum(v["verdict"] == "exclude" and v["evidence"].strip() != "" for v in vs)
            item = {"bundle": key, "symbol": row.Symbol, "name": row.Name, "rank": row.순위, "verdicts": vs,
                    "keep": sum(v["verdict"] == "keep" for v in vs)}
            if n_ex >= MIN_EXCLUDE:
                excluded.append({**item, "reasons": [f'{v["expert"]}: {v["reason"]} ({v["evidence"]})'
                                                     for v in vs if v["verdict"] == "exclude"]})
            else:
                rows.append(item)
        held = [x for x in rows if x["symbol"] in prev_picks.get(key, set()) and x["rank"] <= HOLD_RANK]
        rest = [x for x in rows if x not in held]
        final[key] = sorted((held + rest)[:MAX_PICKS], key=lambda x: x["rank"])
    return final, excluded


# ── 5. 문구 ────────────────────────────────────────────────
WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "market_summary": {"type": "string"},
        "expert_views": {"type": "array", "items": {
            "type": "object",
            "properties": {"key": {"type": "string", "enum": [e["key"] for e in EXPERTS]},
                           "view": {"type": "string"}},
            "required": ["key", "view"], "additionalProperties": False}},
        "picks": {"type": "array", "items": {
            "type": "object",
            "properties": {"bundle": {"type": "string", "enum": BUNDLE_KEYS},
                           "symbol": {"type": "string"},
                           "reason": {"type": "string"},
                           "caution": {"type": "string"},
                           "dissent": {"type": "string"}},
            "required": ["bundle", "symbol", "reason", "caution", "dissent"], "additionalProperties": False}},
    },
    "required": ["market_summary", "expert_views", "picks"],
    "additionalProperties": False,
}


def write_cards(reviews, final, brief, weak_syms, neg_syms):
    lines = []
    for key, lst in final.items():
        for p in lst:
            flags = (" | 최근 부진" if p["symbol"] in weak_syms else "") + (" | 1Y 총수익 마이너스" if p["symbol"] in neg_syms else "")
            vs = "; ".join(f'{v["expert"]}({v["verdict"]}): {v["reason"]}' for v in p["verdicts"])
            lines.append(f'{key} | {p["symbol"]} | {p["name"]} | 순위 {p["rank"]}{flags}\n  검토: {vs}')
    views = "\n".join(f'- {r["expert"]["name"]}: {r["market_view"]}' for r in reviews)
    system = "당신은 ETF 추천 카드의 편집자다. 검토 의견을 일반 투자자가 읽기 쉬운 한국어로 다듬는다. " + GUARDRAIL
    user = (
        f"[묶음 목적과 자격]\n{brief}\n\n[검토자 시장 판단]\n{views}\n\n[최종 종목과 검토 의견]\n" + "\n".join(lines) + "\n\n"
        "작성 규칙:\n"
        "- market_summary: 이번 주 시장 판단 1문장(60자 이내)\n"
        "- expert_views: 검토자별 핵심 의견 1문장(60자 이내), key는 macro/income/risk\n"
        "- picks: 위 종목 전부. reason은 이 묶음 목적에 맞는 강점 1문장(50자 이내, 위험은 넣지 않음), "
        "caution은 투자 전 유의할 위험 1문장(40자 이내·아래 표시 종목은 60자 이내, 없으면 빈 문자열, '최근 부진' 표시 종목은 반드시 최근 부진과 그 원인을, '1Y 총수익 마이너스' 표시 종목은 반드시 최근 1년 총수익이 마이너스라는 점과 그 원인(예: 환율, 업황)을 담는다. 둘 다 표시되면 하나로 합쳐 쓴다), "
        "dissent는 exclude·unsure 판정이 있으면 그 의견 1문장(없으면 빈 문자열, 화면에 '반대 의견' 라벨이 붙으므로 '~반대 의견이 있습니다'로 끝내지 않는다)\n"
        "- 수치는 쓰지 않는다(화면이 최신 수치를 따로 보여준다).\n"
        "- 문장 끝은 대시보드 문구와 같은 존칭으로 통일한다(예: '~에 적합합니다', '~위험이 있습니다').\n"
        "- 다른 종목을 가리킬 때는 6자리 코드가 아니라 상품명으로 쓴다.\n"
        "- 화면 용어에 맞춰 '분배금'·'분배' 대신 '배당'으로, '옵션 프리미엄' 대신 '옵션 판매 대금'으로 쓰고, 웹 주소는 넣지 않는다."
    )
    resp, _ = call(system, user, schema=WRITE_SCHEMA, effort="low")
    return json.loads(_text(resp))


# ── 6. 검증·저장 ───────────────────────────────────────────
def validate(out, valid):
    errs = []
    for b in out["bundles"]:
        if not 1 <= len(b["picks"]) <= MAX_PICKS:
            errs.append(f"{b['key']}: 종목 수 {len(b['picks'])}")
        for p in b["picks"]:
            if p["symbol"] not in valid:
                errs.append(f"{p['symbol']}: 스냅샷에 없음")
            if not p["reason"].strip():
                errs.append(f"{p['symbol']}: 이유 없음")
    if not out["market_summary"].strip():
        errs.append("시장 요약 없음")
    return errs


def _dump(path, out):
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


def main(dry_run=False, shortlist_only=False):
    global client
    df = pd.read_parquet(PARQUET)
    asof = str(df["기준일"].max())
    today = datetime.now(KST).strftime("%Y-%m-%d")
    cand = build_candidates(df)
    names = dict(zip(df["Symbol"], df["Name"]))
    short = shortlist(cand, pd.read_parquet(WEEKLY))
    print(f"후보 {len(cand)}개 (스냅샷 기준일 {asof}), 묶음 자격",
          {b["key"]: int(cand["자격"].str.contains(b["key"]).sum()) for b in BUNDLES})
    for k, d in short.items():
        print(f"  1차 {k}: " + ", ".join(f"{r.순위}.{r.Name}" for r in d.itertuples()))
    if shortlist_only:
        return 0

    client = anthropic.Anthropic(max_retries=3)
    brief = bundles_brief()
    table = candidates_table(pd.concat(short.values()),
                             extra={"묶음": "묶음(검토할 묶음키)", "순위": "순위(묶음 안 목적 순위)"})
    ref = candidates_table(cand[cand["배당일"].isin(MONTHLY_LABELS) & (cand["1Y배당률"] >= INCOME_MIN_YIELD)
                                & ~cand["자격"].str.contains("income")])
    with ThreadPoolExecutor(3) as ex:
        reviews = list(ex.map(lambda e: review(e, table, ref, today, brief), EXPERTS))

    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    prev_picks = {b["key"]: {p["symbol"] for p in b["picks"]} for b in prev.get("bundles", [])}
    final, excluded = select(short, reviews, prev_picks)
    print("최종:", {b: [p["name"] for p in v] for b, v in final.items()})
    print("제외:", [f'{x["name"]}({x["bundle"]})' for x in excluded])

    weak_syms = set(cand.loc[cand["최근"] == "부진", "Symbol"])
    neg_syms = set(cand.loc[cand["1Y총수익률"] < 0, "Symbol"])
    text = write_cards(reviews, final, brief, weak_syms, neg_syms)
    reasons = {(p["bundle"], p["symbol"]): p for p in text["picks"]}
    views = {v["key"]: v["view"] for v in text["expert_views"]}

    out = {
        "asof": asof,
        "generated_at": datetime.now(KST).strftime("%Y-%m-%d %H:%M"),
        "model": MODEL,
        "method": "rank_then_review",
        "market_summary": text["market_summary"],
        "experts": [{"key": r["expert"]["key"], "name": r["expert"]["name"], "view": views.get(r["expert"]["key"], ""),
                     "sources": r["sources"]} for r in reviews],
        "bundles": [{
            "key": b["key"], "title": b["title"], "target": b["target"], "criteria": b["criteria"],
            "picks": [{
                "symbol": p["symbol"], "name": p["name"], "rank": p["rank"],
                "votes": p["keep"],   # app.py 배지 호환: 유지(keep) 판정 수
                "reason": (r := reasons.get((b["key"], p["symbol"]), {})).get("reason", ""),
                "caution": r.get("caution", ""),
                "dissent": r.get("dissent", ""),
            } for p in final[b["key"]]],
        } for b in BUNDLES],
        "excluded": [{"bundle": x["bundle"], "symbol": x["symbol"], "name": x["name"], "rank": x["rank"],
                      "reasons": x["reasons"]} for x in excluded],
    }
    errs = validate(out, set(cand["Symbol"]))

    old = {p["symbol"] for b in prev.get("bundles", []) for p in b["picks"]}
    new = {p["symbol"] for b in out["bundles"] for p in b["picks"]}
    hist = prev.get("history", [])
    if hist and hist[0]["date"] == today:   # 같은 날 재실행은 그날 기록을 대체(변경 내역은 합침)
        same = hist.pop(0)
        old = (old - set(same.get("_added_syms", []))) | set(same.get("_removed_syms", []))
    out["history"] = ([{"date": today, "added": sorted(names[s] for s in new - old),
                        "removed": sorted(names.get(s, s) for s in old - new),
                        "_added_syms": sorted(new - old), "_removed_syms": sorted(old - new)}]
                      + hist)[:HISTORY_KEEP]

    cost = sum(u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT for u in usage) / 1e6
    searches = sum(getattr(getattr(u, "server_tool_use", None), "web_search_requests", 0) or 0 for u in usage)
    print(f"토큰 비용 약 ${cost:.2f} + 웹 검색 {searches}회 (${searches * PRICE_SEARCH:.2f})")

    if errs:
        print("검증 실패 — 기존 추천 유지:\n  " + "\n  ".join(errs))
        _dump(BASE / "expert_picks_failed.json", out)
        return 1
    path = BASE / "expert_picks_preview.json" if dry_run else OUT
    _dump(path, out)
    print(f"저장: {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(dry_run="--dry-run" in sys.argv, shortlist_only="--shortlist" in sys.argv))
