# =====================================================================
#  MagIC 데이터베이스에서 고지자기 데이터를 받아
#  "최근 5만 년" 지구 자기장 변화를 시각화한다.
#
#  실행 환경 : Google Colab (requests / numpy / pandas / matplotlib 기본 내장)
#  데이터 출처: Magnetics Information Consortium (MagIC)
#              https://earthref.org/MagIC
#              REST API : https://api.earthref.org/v1/MagIC
#
#  동작 개요
#   1) MagIC 의 contribution(연구 기여) 를 주제어로 검색해 관련 ID 수집
#   2) 해당 contribution 들의 데이터(zip) 를 API 로 내려받아 캐시
#   3) MagIC 텍스트 파일에서 'sites' 표를 파싱
#   4) 나이를 ka BP(1950년 기준 천 년 전) 로 통일, 0~50 ka 만 추출
#   5) 고지자기강도(VADM), 세기(µT), 복각(inclination), 편각(declination)
#      을 나이에 대해 그래프로 그림 + CSV 저장
# =====================================================================

import io
import os
import time
import math
import zipfile
import hashlib

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------
API = "https://api.earthref.org/v1/MagIC"
CACHE_DIR = "/content/magic_cache"          # Colab 기준. 로컬이면 "./magic_cache"
MAX_KA = 50                                 # 관심 기간: 현재 ~ 5만 년 전
MAX_CONTRIBUTIONS = 400                     # 내려받을 최대 contribution 수(실행시간 조절)
BATCH = 20                                  # 한 번에 요청할 contribution 개수

# 최근 5만 년 고지자기 기록과 관련된 검색어(MagIC contribution 전문 검색)
TOPICS = [
    "Holocene", "archeomagnetic", "archeointensity", "paleointensity",
    "secular variation", "excursion", "Laschamp", "Mono Lake",
    "lake sediment", "relative paleointensity", "speleothem",
    "GEOMAGIA", "loess", "geomagnetic field",
]

os.makedirs(CACHE_DIR, exist_ok=True)

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "magic-last50ka/1.0 (student assignment)"


# ---------------------------------------------------------------------
# 1. HTTP 유틸 (재시도 포함)
# ---------------------------------------------------------------------
def http_get(url, **kw):
    err = None
    for attempt in range(4):
        try:
            r = SESSION.get(url, timeout=240, **kw)
            if r.status_code in (200, 204):
                return r
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = str(e)
        time.sleep(2 * (attempt + 1))
    print(f"  [경고] 요청 실패({err}): {url}")
    return None


# ---------------------------------------------------------------------
# 2. 관련 contribution ID 찾기
# ---------------------------------------------------------------------
def find_contribution_ids():
    print("[1/4] MagIC contribution 검색")
    ids = set()
    for topic in TOPICS:
        r = http_get(
            f"{API}/search/contributions",
            params={"query": topic, "n_max_rows": 300},
            headers={"Accept": "application/json"},
        )
        got = set()
        if r is not None and r.status_code == 200:
            got = {int(x["id"]) for x in r.json().get("results", []) if x.get("id")}
        ids |= got
        print(f"   · {topic:<20s} {len(got):4d}건  (누적 {len(ids)})")
        time.sleep(0.2)
    ids = sorted(ids)[:MAX_CONTRIBUTIONS]
    print(f"   → 대상 contribution: {len(ids)}개")
    return ids


# ---------------------------------------------------------------------
# 3. contribution 데이터(zip) 내려받기 + 로컬 캐시
# ---------------------------------------------------------------------
def download_batch(id_batch):
    tag = "_".join(map(str, id_batch))
    fname = "b_" + hashlib.md5(tag.encode()).hexdigest()[:12] + ".zip"
    path = os.path.join(CACHE_DIR, fname)
    if os.path.exists(path):
        return open(path, "rb").read()
    r = http_get(f"{API}/download", params=[("id", i) for i in id_batch])
    if r is None or r.status_code != 200:
        return None
    open(path, "wb").write(r.content)
    return r.content


# ---------------------------------------------------------------------
# 4. MagIC 텍스트 파일 파서
#    표는 "tab delimited\t<표이름>" 줄로 시작하고 ">>>>>>>>>>" 로 구분된다.
#    필요한 표(contribution, sites)만 파싱해 속도를 높인다.
# ---------------------------------------------------------------------
def parse_magic_textfile(text, keep=("contribution", "sites")):
    tables = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        head = lines[i].split("\t")
        if head[0] in ("tab", "tab delimited") and len(head) >= 2:
            name = head[1].strip()
            cols = lines[i + 1].split("\t")
            i += 2
            rows = []
            while (
                i < len(lines)
                and lines[i].strip()
                and not lines[i].startswith(">>>>")
                and lines[i].split("\t")[0] not in ("tab", "tab delimited")
            ):
                if name in keep:
                    rows.append(dict(zip(cols, lines[i].split("\t"))))
                i += 1
            if name in keep:
                tables[name] = pd.DataFrame(rows)
        else:
            i += 1
    return tables


# ---------------------------------------------------------------------
# 5. 나이(age) → ka BP(1950년 기준 천 년 전) 변환
# ---------------------------------------------------------------------
def age_to_ka(age, unit):
    try:
        a = float(age)
    except (TypeError, ValueError):
        return np.nan
    u = str(unit).strip().lower()
    if u == "ka":
        return a
    if u == "ma":
        return a * 1e3
    if u == "ga":
        return a * 1e6
    if "bp" in u:                       # Years BP / Years Cal BP
        return a / 1e3
    if "ad" in u or "ce" in u or "bc" in u:   # Years (Cal) AD (+/-)  ← BC/AD 는 음수 연도
        return (1950.0 - a) / 1e3
    return np.nan


# ---------------------------------------------------------------------
# 6. VADM(가상 축 쌍극자 모멘트) 계산   단위: 1e22 A·m^2
#    B_tesla : 고지자기강도(T),  lat_deg : 위도(deg)
#    VADM = (4π r³ / μ0) · B / sqrt(1 + 3 cos²θ),  θ = 여위도(90°-|위도|)
# ---------------------------------------------------------------------
def vadm_from_intensity(B_tesla, lat_deg):
    r = 6.371e6
    mu0 = 4 * math.pi * 1e-7
    colat = math.radians(90.0 - abs(lat_deg))
    vadm = (4 * math.pi * r ** 3 / mu0) * B_tesla / math.sqrt(1 + 3 * math.cos(colat) ** 2)
    return vadm / 1e22


# ---------------------------------------------------------------------
# 7. 데이터셋 구축
# ---------------------------------------------------------------------
NEEDED = ["age", "age_low", "age_high", "age_unit", "lat", "lon",
          "int_abs", "int_rel", "vadm", "vdm", "dir_dec", "dir_inc",
          "geologic_classes"]


def build_dataset(ids):
    print("[2/4] contribution 데이터 내려받기 + 파싱")
    collected = []
    for k in range(0, len(ids), BATCH):
        batch = ids[k:k + BATCH]
        print(f"   내려받는 중 {k + 1:4d}–{k + len(batch):<4d} / {len(ids)}")
        blob = download_batch(batch)
        if blob is None:
            continue
        try:
            zf = zipfile.ZipFile(io.BytesIO(blob))
        except zipfile.BadZipFile:
            continue
        for name in zf.namelist():
            if not name.endswith(".txt"):
                continue
            tabs = parse_magic_textfile(zf.read(name).decode("utf-8", "replace"))
            sites = tabs.get("sites")
            if sites is None or sites.empty:
                continue
            contrib = tabs.get("contribution", pd.DataFrame())
            ref = str(contrib["reference"].iloc[0]) if "reference" in contrib.columns and len(contrib) else name
            ts = str(contrib["timestamp"].iloc[0]) if "timestamp" in contrib.columns and len(contrib) else ""
            s = sites.copy()
            for c in NEEDED:
                if c not in s.columns:
                    s[c] = np.nan
            s = s[NEEDED]
            s["reference"] = ref
            s["timestamp"] = ts
            collected.append(s)
        time.sleep(0.15)

    if not collected:
        raise SystemExit("데이터를 받지 못했습니다. 네트워크/방화벽을 확인하세요.")

    big = pd.concat(collected, ignore_index=True)

    # 같은 논문(reference)의 옛 버전 제거 → 최신 timestamp 행만 사용
    newest = big.groupby("reference")["timestamp"].transform("max")
    big = big[big["timestamp"] == newest].copy()

    print("[3/4] 나이 통일 + 최근 5만 년 추출")
    for c in ["age", "age_low", "age_high", "lat", "lon",
              "int_abs", "int_rel", "vadm", "vdm", "dir_dec", "dir_inc"]:
        big[c] = pd.to_numeric(big[c], errors="coerce")

    # 대표 나이: age 가 있으면 그대로, 없으면 age_low/high 의 중간값
    big["age_mid"] = big["age"].where(big["age"].notna(),
                                      big[["age_low", "age_high"]].mean(axis=1))
    big["age_ka"] = [age_to_ka(a, u) for a, u in zip(big["age_mid"], big["age_unit"])]

    d = big[(big["age_ka"] >= 0) & (big["age_ka"] <= MAX_KA)].copy()

    # 세기(µT), VADM(1e22 A m^2) 정리
    d["intensity_uT"] = d["int_abs"] * 1e6
    d["vadm_e22"] = d["vadm"] / 1e22
    need_calc = d["vadm_e22"].isna() & d["int_abs"].notna() & d["lat"].notna() & (d["int_abs"] > 0)
    d.loc[need_calc, "vadm_e22"] = [
        vadm_from_intensity(b, la)
        for b, la in zip(d.loc[need_calc, "int_abs"], d.loc[need_calc, "lat"])
    ]

    def simple_class(g):
        g = str(g).lower()
        if "sediment" in g:
            return "sediment"
        if "archeolog" in g or "archaeolog" in g:
            return "archeologic"
        if any(w in g for w in ("igneous", "volcan", "extrusive", "lava")):
            return "igneous"
        return "other"

    d["material"] = d["geologic_classes"].map(simple_class)
    d = d.sort_values("age_ka").reset_index(drop=True)
    print(f"   → 최근 {MAX_KA} ka 사이트 레코드: {len(d)}개")
    return d


# ---------------------------------------------------------------------
# 8. 시각화
# ---------------------------------------------------------------------
def binned_median(x, y, step=1.0, xmax=MAX_KA):
    edges = np.arange(0, xmax + step, step)
    cx, cy = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi) & np.isfinite(y)
        if m.sum() >= 3:
            cx.append((lo + hi) / 2)
            cy.append(np.median(y[m]))
    return np.array(cx), np.array(cy)


COLORS = {"sediment": "#1f77b4", "archeologic": "#d62728",
          "igneous": "#2ca02c", "other": "#7f7f7f"}
EXCURSIONS = [("Laschamp", 40.0, 42.0), ("Mono Lake", 32.0, 34.0)]


def plot_dataset(d):
    print("[4/4] 그래프 그리기")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    fig.suptitle("Earth's magnetic field over the last 50,000 years  (data: MagIC database)",
                 fontsize=13, fontweight="bold")

    panels = [
        ("vadm_e22", "VADM  (10$^{22}$ A m$^2$)", axes[0, 0], 8.0),
        ("intensity_uT", "Palaeointensity  (µT)", axes[0, 1], None),
        ("dir_inc", "Inclination  (deg)", axes[1, 0], None),
        ("dir_dec", "Declination  (deg)", axes[1, 1], None),
    ]

    for col, ylabel, ax, ref_line in panels:
        sub = d[np.isfinite(d[col])]
        for mat, g in sub.groupby("material"):
            ax.scatter(g["age_ka"], g[col], s=10, alpha=0.35,
                       color=COLORS.get(mat, "#7f7f7f"), label=mat, edgecolors="none")
        if len(sub) > 10:
            bx, by = binned_median(sub["age_ka"].to_numpy(), sub[col].to_numpy())
            if len(bx):
                ax.plot(bx, by, "k-", lw=2, label="1-kyr median")
        if ref_line is not None:
            ax.axhline(ref_line, color="k", ls=":", lw=1, alpha=0.7)
            ax.text(MAX_KA * 0.98, ref_line, "  present-day axial dipole",
                    va="bottom", ha="right", fontsize=8, alpha=0.7)
        for name, a0, a1 in EXCURSIONS:
            ax.axvspan(a0, a1, color="orange", alpha=0.15)
            ax.text((a0 + a1) / 2, ax.get_ylim()[1], name, rotation=90,
                    va="top", ha="center", fontsize=7, alpha=0.8)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    for ax in axes[1, :]:
        ax.set_xlabel("Age  (ka BP, relative to 1950)")
    axes[0, 0].set_xlim(0, MAX_KA)
    axes[0, 0].legend(loc="upper left", fontsize=8, framealpha=0.9)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = "/content/magic_last50ka.png" if os.path.isdir("/content") else "magic_last50ka.png"
    fig.savefig(out_png, dpi=150)
    print(f"   그림 저장: {out_png}")
    plt.show()


# ---------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------
if __name__ == "__main__":
    ids = find_contribution_ids()
    data = build_dataset(ids)

    out_csv = "/content/magic_last50ka.csv" if os.path.isdir("/content") else "magic_last50ka.csv"
    data.to_csv(out_csv, index=False)
    print(f"\n압축 결과 CSV: {out_csv}  ({len(data)} rows)")

    print("\n=== 요약 (최근 50 ka) ===")
    print(f"  전체 사이트 레코드 : {len(data)}")
    print(f"  VADM 값 보유        : {int(data['vadm_e22'].notna().sum())}")
    print(f"  고지자기세기(µT)   : {int(data['intensity_uT'].notna().sum())}")
    print(f"  복각(inclination)  : {int(data['dir_inc'].notna().sum())}")
    print(f"  편각(declination)  : {int(data['dir_dec'].notna().sum())}")
    print("  재료별 :", data["material"].value_counts().to_dict())

    plot_dataset(data)
