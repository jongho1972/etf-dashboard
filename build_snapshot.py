"""ETF 데이터 스냅샷 빌더.

snapshot.yml(평일 16:00 KST)에서 실행되어 yfinance로 전종목 2년치를 수집하고
`etf_data.parquet`와 수집 결과 `snapshot_report.json`을 저장한다. KRX 장마감(15:30 KST)
이후 실행 시 당일 종가를 포함하고, 그 전에는 D-1까지만 사용해 장중 미확정 종가를 배제한다.

지표 정의 (2026-10-31 정정)
- 주가·3M/1Y수익률: 실제 종가(auto_adjust=False) 기준 순수 가격 변동. 배당은 별도로 더한다.
  yfinance 기본값(수정주가)을 쓰면 수익률에 배당이 이미 들어가 What-if에서 배당이 이중 합산된다.
- 3M/1Y총수익률: 배당 재투자 포함(Adj Close). 디폴트 교체 비교용.
- 연간배당금: 배당 주기(최근 지급 간격 중앙값)로 연 지급 횟수 N을 정하고 최근 N회 합계.
  기간(365일)으로 자르면 지급일이 하루만 밀려도 13회·5회가 잡혀 과대 계산된다.
  상장 1년 미만이라 N회가 안 되면 평균 × N으로 연환산하고 `상장1Y미만`으로 표시한다.
- 월배당금: 월배당 종목은 최근 1회, 그 외는 연간배당금 / 12.
- 1Y배당률: 연간배당금 / 현재 주가 (What-if의 매수 기준 가격과 동일).
- 분배금 보정(--refresh-dividends, 화~토 06:00 KST): Yahoo가 분배락일 분배금을 하루 늦게 올려
  16:00 스냅샷이 놓친다. 다음 날 새벽 전날 종가로 다시 받아 분배금이 바뀐 경우에만 덮어쓴다.
- 위험·장기 지표 (2026-11-11, expert_picks.py 후보 선정용, 모두 Adj Close 기준 %)
  2Y연환산총수익률: 상장 2년 미만이면 NaN. 1Y변동성: 일간 수익률 표준편차 × √252.
  1Y최대낙폭: 최근 1년 고점 대비 최대 하락(음수). 주식상관: 1년 주간 수익률이
  KODEX 200·TIGER 미국S&P500과 갖는 상관 중 큰 값(일간은 한·미 장 시차로 왜곡). 26주 미만이면 NaN.
- 원금 유지 지표 (2026-11-29, 월배당 묶음 자격용, 분배금을 꺼내 쓴다고 보고 실제 종가 기준)
  2Y수익률: 2년 주가 변동(상장 2년 미만 NaN). 1Y보유원금유지율: 1년 이상 지난 모든 거래일에 사서
  1년 보유했을 때 원금 이상이었던 비율(%, 시작일 60일 미만 NaN). 분배추세: 월배당 최근 3회 평균 /
  최근 12회 평균 − 1(%, 12회 미만 NaN).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from warnings import filterwarnings

import pandas as pd
import yfinance as yf

filterwarnings("ignore")

ROOT = Path(__file__).parent
ETF_LIST_CSV = ROOT / "etf_list.csv"
ETF_DATA_PARQUET = ROOT / "etf_data.parquet"
REPORT_JSON = ROOT / "snapshot_report.json"
WEEKLY_PARQUET = ROOT / "etf_weekly.parquet"   # 1년 주간 총수익률(열=Symbol). expert_picks.py 성장 묶음 군집용
WEEKLY_MIN_CAP = 1000   # 주간 수익률은 추천 후보(expert_picks.MIN_CAP, 억원) 이상만 저장 — 매일 커밋돼 크기를 줄인다

EXCLUDE_SYMBOLS = {"265690"}
MIN_ROWS = 20
MIN_SUCCESS_RATE = 0.95   # 이보다 적게 수집되면 parquet을 덮어쓰지 않고 실패 처리
# 지급 간격 중앙값(일) 상한 → 연 지급 횟수
FREQUENCIES = ((10, 52), (45, 12), (120, 4), (240, 2), (10_000, 1))
EQUITY_BENCH = ("069500", "360750")   # KODEX 200, TIGER 미국S&P500 — 주식상관 기준
MIN_WEEKS = 26   # 주간 상관 최소 표본. select_default.py도 이 값을 쓴다
MIN_ROLL_WINDOWS = 60   # 1Y보유원금유지율 최소 시작일 수(약 3개월)


def _trim_to_confirmed_close(hist: pd.DataFrame) -> pd.DataFrame:
    """KRX 장마감(15:30 KST) 이후면 당일 종가까지 포함, 그 전이면 D-1까지만.
    app.py 비교 차트도 이 함수를 쓴다. hist 인덱스는 tz 없는 KST 날짜여야 한다."""
    now_kst = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    kst_today = now_kst.normalize()
    market_closed = now_kst >= (kst_today + pd.Timedelta(hours=15, minutes=30))
    cutoff = kst_today if market_closed else kst_today - pd.Timedelta(days=1)
    return hist.loc[hist.index.normalize() <= cutoff]


def _history(item: str) -> pd.DataFrame:
    """실제 종가 + Adj Close + 배당. 예외·빈 응답만 1회 재시도(짧은 이력은 정상 응답).
    2년치를 받는 이유: 연 1·2회 지급 종목의 배당 주기 판단."""
    hist = pd.DataFrame()
    for attempt in range(2):
        try:
            hist = yf.Ticker(f"{item}.KS").history(period="2y", actions=True, auto_adjust=False)
        except Exception:
            hist = pd.DataFrame()
        if not hist.empty:
            break
        if attempt == 0:
            time.sleep(2)
    if hist.empty:
        return hist
    if hist.index.tz is not None:
        hist.index = hist.index.tz_localize(None)
    return _trim_to_confirmed_close(hist)


def to_weekly_returns(price: pd.Series) -> pd.Series:
    """금요일 마감 주간 수익률. 일간은 한·미 장 시차로 상관이 낮게 왜곡돼 주간을 쓴다(select_default.py 공용)."""
    return price.resample("W-FRI").last().pct_change().dropna()


def _price_on_or_before(s: pd.Series, date: pd.Timestamp) -> float:
    """date 이전 마지막 값. 상장 전이면 첫 값."""
    before = s.loc[s.index <= date]
    return before.iloc[-1] if not before.empty else s.iloc[0]


def _dividend_stats(div: pd.Series) -> tuple[float, float, str]:
    """(연간배당금, 월배당금, 배당일)"""
    if div.empty:
        return 0.0, 0.0, "기타"
    if len(div) == 1:
        # 주기를 알 수 없음: 상장 1년 이상이면 연 1회 지급으로 본다
        return float(div.iloc[0]), float(div.iloc[0]) / 12, "기타"

    # 최근 6개 간격만 본다 (분기→월배당 전환 종목 대응)
    gap = div.index[-7:].to_series().diff().dt.days.dropna().median()
    per_year = next(n for limit, n in FREQUENCIES if gap <= limit)
    recent = div.iloc[-per_year:]
    annual = float(recent.sum()) if len(recent) == per_year else float(recent.mean() * per_year)
    if per_year == 12:
        label = "월초" if div.index[-1].day > 20 else "월중"
        return annual, float(div.iloc[-1]), label
    return annual, annual / 12, "기타"


def _hold_1y_keep_rate(close: pd.Series) -> float:
    """1년 보유 원금 유지율(%): 1년 이상 지난 모든 거래일에 사서 1년 뒤 종가가 산 가격 이상이었던 비율.
    분배금은 꺼내 쓴다고 보고 실제 종가로 본다. 시작일이 MIN_ROLL_WINDOWS 미만이면 NaN."""
    ends = close.index.searchsorted(close.index + pd.DateOffset(years=1))
    valid = ends < len(close)
    if valid.sum() < MIN_ROLL_WINDOWS:
        return float("nan")
    return round(float((close.to_numpy()[ends[valid]] >= close.to_numpy()[valid]).mean() * 100), 1)


def _dividend_trend(div: pd.Series) -> float:
    """월배당 분배금 추세(%): 최근 3회 평균 / 최근 12회 평균 − 1. 12회 미만이면 NaN."""
    if len(div) < 12:
        return float("nan")
    return round(float(div.iloc[-3:].mean() / div.iloc[-12:].mean() - 1) * 100, 1)


def fetch_etf_data(item: str) -> dict | str:
    """성공 시 지표 dict, 실패 시 사유 문자열."""
    hist = _history(item)
    if len(hist) < MIN_ROWS:
        return "yfinance 시세 없음" if len(hist) <= 1 else f"상장 {len(hist)}거래일 (최소 {MIN_ROWS}일)"

    valid = hist["Close"].notna() & (hist["Close"] > 0)
    close, adj = hist.loc[valid, "Close"], hist.loc[valid, "Adj Close"]
    if len(close) < MIN_ROWS:
        return "유효 종가 부족"

    latest = close.index.max()
    d_1y, d_2y, d_3m = (latest - pd.DateOffset(years=1), latest - pd.DateOffset(years=2),
                        latest - pd.DateOffset(months=3))

    def listed_by(date: pd.Timestamp) -> bool:
        return close.index.min() <= date + pd.Timedelta(days=7)

    div = hist.loc[hist["Dividends"] > 0, "Dividends"]
    annual, monthly, label = _dividend_stats(div)

    def ret(s: pd.Series, date: pd.Timestamp) -> float:
        return round((s.iloc[-1] / _price_on_or_before(s, date) - 1) * 100, 2)

    def annualized_2y(s: pd.Series) -> float:
        return round(((1 + ret(s, d_2y) / 100) ** 0.5 - 1) * 100, 2) if listed_by(d_2y) else float("nan")

    adj_1y = adj.loc[adj.index > d_1y]

    return {
        "Symbol": item,
        "주가": close.iloc[-1],
        "주가_3M": _price_on_or_before(close, d_3m),   # portfolio-advisor가 참조
        "주가_1Y": _price_on_or_before(close, d_1y),
        "3M수익률": ret(close, d_3m),
        "1Y수익률": ret(close, d_1y),
        "월배당금": monthly,
        "연간배당금": annual,
        "배당일": label,
        "3M총수익률": ret(adj, d_3m),
        "1Y총수익률": ret(adj, d_1y),
        "2Y연환산총수익률": annualized_2y(adj),
        "2Y수익률": ret(close, d_2y) if listed_by(d_2y) else float("nan"),
        "1Y보유원금유지율": _hold_1y_keep_rate(close),
        "분배추세": _dividend_trend(div) if label in ("월초", "월중") else float("nan"),
        "1Y변동성": round(adj_1y.pct_change().std() * 252 ** 0.5 * 100, 2),
        "1Y최대낙폭": round((adj_1y / adj_1y.cummax() - 1).min() * 100, 2),
        "_weekly": to_weekly_returns(adj_1y),   # build()가 꺼내 주식상관 계산·etf_weekly.parquet에 사용
        "상장1Y미만": not listed_by(d_1y),
        "기준일": latest.strftime("%Y-%m-%d"),
        "기준일_배당": div.index[-1].strftime("%Y-%m-%d") if not div.empty else "",
    }


def build() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    etfs_list = pd.read_csv(ETF_LIST_CSV, dtype={"Symbol": str})
    etfs_list = etfs_list[~etfs_list["Symbol"].isin(EXCLUDE_SYMBOLS)]
    symbols = etfs_list["Symbol"].tolist()

    with ThreadPoolExecutor(max_workers=20) as executor:
        results = dict(zip(symbols, executor.map(fetch_etf_data, symbols)))

    ok = {k: r for k, r in results.items() if isinstance(r, dict)}
    weekly = {k: r.pop("_weekly") for k, r in ok.items()}
    bench = [weekly[b] for b in EQUITY_BENCH if b in weekly]

    def equity_corr(w: pd.Series) -> float:
        cs = [w.corr(b) for b in bench if len(w.index.intersection(b.index)) >= MIN_WEEKS]
        return round(max(cs), 2) if cs else float("nan")

    result = pd.DataFrame(list(ok.values()))
    result["주식상관"] = result["Symbol"].map({k: equity_corr(w) for k, w in weekly.items()})
    result["1M배당률"] = (result["월배당금"] / result["주가"] * 100).round(2)
    result["1Y배당률"] = (result["연간배당금"] / result["주가"] * 100).round(2)

    final = pd.merge(etfs_list, result, on="Symbol", how="inner").fillna({"MarCap": 0})
    final["주가"] = final["주가"].round().astype("int64")
    final["월배당금"] = final["월배당금"].round().astype("int64")
    final = final.rename(columns={"MarCap": "시총"})

    failed = etfs_list.assign(reason=etfs_list["Symbol"].map(results))
    failed = failed[failed["reason"].map(lambda r: isinstance(r, str))].sort_values("MarCap", ascending=False)
    report = {
        "기준일": final["기준일"].max(),
        "목록": len(etfs_list),
        "수집": len(final),
        "누락": [{"Symbol": r.Symbol, "Name": r.Name, "시총": int(r.MarCap), "사유": r.reason}
                for r in failed.itertuples()],
    }
    weekly_df = pd.DataFrame({k: weekly[k] for k in final.loc[final["시총"] >= WEEKLY_MIN_CAP, "Symbol"]}).astype("float32")
    weekly_df.index = weekly_df.index.strftime("%Y-%m-%d")
    return final, report, weekly_df


def dividend_changes(new: pd.DataFrame, old: pd.DataFrame) -> list[str]:
    """기존 스냅샷 대비 최근 분배일·연간배당금이 바뀐 종목명.
    Yahoo는 분배락일 당일 분배금을 하루 늦게 올려 16:00 스냅샷이 놓친다(2026-10-29·11-27 월초 분배 전 종목)."""
    cols = ["기준일_배당", "연간배당금"]
    m = new.set_index("Symbol")[["Name", *cols]].join(old.set_index("Symbol")[cols], rsuffix="_old", how="inner")
    changed = (m["기준일_배당"] != m["기준일_배당_old"]) | ((m["연간배당금"] - m["연간배당금_old"]).abs() > 0.5)
    return m.loc[changed, "Name"].tolist()


def main() -> int:
    refresh = "--refresh-dividends" in sys.argv
    df, report, weekly_df = build()
    rate = report["수집"] / report["목록"]
    print(f"rows={report['수집']:,}/{report['목록']:,} ({rate:.1%}) · 기준일={report['기준일']}")
    for m in report["누락"][:10]:
        print(f"  누락: {m['Name']} ({m['Symbol']}, 시총 {m['시총']:,}억) — {m['사유']}")
    if rate < MIN_SUCCESS_RATE:
        print(f"수집률 {rate:.1%} < {MIN_SUCCESS_RATE:.0%} — 기존 스냅샷 유지", file=sys.stderr)
        return 1
    if refresh:
        old_df = pd.read_parquet(ETF_DATA_PARQUET)
        if df["기준일"].max() != old_df["기준일"].max():
            print(f"기준일 {old_df['기준일'].max()} → {df['기준일'].max()} — 기존 스냅샷이 오래돼 전체 갱신")
        else:
            changed = dividend_changes(df, old_df)
            if not changed:
                print("분배금 변경 없음 — 기존 스냅샷 유지")
                return 0
            print(f"늦게 올라온 분배금 반영 {len(changed)}종목: {', '.join(changed[:10])}")
    df.to_parquet(ETF_DATA_PARQUET, compression="snappy", index=False)
    weekly_df.to_parquet(WEEKLY_PARQUET, compression="snappy")
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
