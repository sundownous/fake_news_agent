import argparse
import html
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests
from langchain_community.vectorstores import Chroma

from scripts.bulk_ingest import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    STATS_PATH,
    ingest_records,
    load_tier0_dir,
)
from src.retrieval.fts_store import DEFAULT_FTS_DB, SQLiteFTSStore
from src.retrieval.hybrid import get_embeddings
from src.retrieval.schema import prepare_and_validate_record

KST = timezone(timedelta(hours=9))
SYNC_HISTORY_PATH = Path("data/sync_history.jsonl")

_HTML_TAG_RE = re.compile(r"<[^>]+>")

# Tier 1: 정부·공공기관 공식 발표·정책·해명 보도 기반 RSS 쿼리 풀
TIER1_QUERIES: List[Tuple[str, str]] = [
    ("site:korea.kr 정책브리핑 보도자료", "gov_official"),
    ("site:korea.kr 사실은 이렇습니다 설명자료", "gov_official"),
    ("site:mfds.go.kr OR 식품의약품안전처 공식 발표", "gov_health"),
    ("site:kdca.go.kr OR 질병관리청 예방접종 감염병 발표", "gov_health"),
    ("site:moef.go.kr OR 기획재정부 보도자료 해명", "gov_economy"),
    ("site:fsc.go.kr OR 금융위원회 보도자료 제도", "gov_finance"),
    ("site:fss.or.kr OR 금융감독원 소비자경보 발표", "gov_finance"),
    ("site:moe.go.kr OR 교육부 보도자료 해명", "gov_education"),
    ("site:moel.go.kr OR 고용노동부 최저임금 근로기준 발표", "gov_labor"),
    ("site:molit.go.kr OR 국토교통부 부동산 교통 발표", "gov_land"),
    ("site:mofa.go.kr OR 외교부 대변인 공식 발표", "gov_diplomacy"),
    ("site:mnd.go.kr OR 국방부 정례브리핑 공식", "gov_defense"),
    ("site:mois.go.kr OR 행정안전부 안전 재난 공식", "gov_safety"),
    ("site:msit.go.kr OR 과학기술정보통신부 AI 통신 발표", "gov_science"),
    ("site:motie.go.kr OR 산업통상자원부 수출 에너지 발표", "gov_industry"),
    ("site:me.go.kr OR 환경부 기후 미세먼지 발표", "gov_env"),
    ("site:mohw.go.kr OR 보건복지부 연금 건강보험 발표", "gov_welfare"),
    ("site:nec.go.kr OR 중앙선거관리위원회 안내 발표", "gov_election"),
    ("site:ftc.go.kr OR 공정거래위원회 시정명령 발표", "gov_fairtrade"),
    ("site:kma.go.kr OR 기상청 지진 기상 특보", "gov_weather"),
]

# Tier 2: 주요 언론사 및 공인 팩트체크 기사 쿼리 풀
TIER2_QUERIES: List[Tuple[str, str]] = [
    ("팩트체크 사실확인 검증", "factcheck"),
    ("가짜뉴스 허위정보 주의보", "factcheck"),
    ("보이스피싱 스미싱 사기 주의", "consumer_safety"),
    ("한국은행 기준금리 물가 전망", "economy"),
    ("국민연금 건강보험 개편 내용", "welfare"),
    ("부동산 전세사기 주택 정책", "realestate"),
    ("인공지능 AI 규제 법안 시행", "tech"),
    ("반도체 배터리 수출 산업 동향", "industry"),
    ("최저임금 주52시간 노동 제도", "labor"),
    ("수능 의대 입시 교육 정책", "education"),
    ("기후위기 탄소중립 재생에너지", "environment"),
    ("식약처 회수 식품 안전 기준", "health"),
    ("개인정보 유출 보안 취약점 대응", "security"),
    ("예금자보호 금리 금융 소비자", "finance"),
    ("대법원 판결 헌법재판소 결정", "legal"),
    ("독도 역사 사료 외교 발표", "history"),
    ("유네스코 세계유산 문화재 지정", "culture"),
    ("우주항공청 누리호 과학 연구", "science"),
    ("교통법규 도로교통법 개정 시행", "transport"),
    ("세법 개정 연말정산 공제 기준", "tax"),
]

# Tier 3: SNS·커뮤니티 루머 감지 전용 (사실 근거 금지, TTL 30일 자동 만료)
TIER3_QUERIES: List[Tuple[str, str]] = [
    ("SNS 루머 온라인 커뮤니티 확산 지라시", "sns_rumor"),
    ("유튜브 가짜뉴스 허위 영상 논란", "sns_rumor"),
    ("카카오톡 문자 스미싱 루머 주의", "sns_rumor"),
]


def _clean_html(raw: str) -> str:
    text = html.unescape(raw or "")
    text = _HTML_TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


class BaseCollector(ABC):
    """신규 데이터 수집기 공통 인터페이스"""

    @abstractmethod
    def collect(self) -> List[Dict[str, Any]]:
        raise NotImplementedError


class GoogleNewsRSSCollector(BaseCollector):
    """
    외부 패키지 없이 Python 표준 라이브러리(ElementTree) + requests로
    Google News 한국어 RSS에서 최신·과거 기사를 수집합니다.
    """

    BASE_URL = "https://news.google.com/rss/search"

    def __init__(
        self,
        queries: Sequence[Tuple[str, str]],
        source_tier: int,
        max_per_query: int = 80,
        timeout: int = 12,
        sleep_sec: float = 5.0,
        date_slices: Optional[Sequence[Tuple[str, str]]] = None,
    ):
        self.queries = list(queries)
        self.source_tier = int(source_tier)
        self.max_per_query = int(max_per_query)
        self.timeout = int(timeout)
        self.sleep_sec = float(sleep_sec)
        self.date_slices = list(date_slices) if date_slices else [("", "")]

    def _fetch_rss(self, query: str) -> List[Dict[str, str]]:
        params = urllib.parse.urlencode({"q": query, "hl": "ko", "gl": "KR", "ceid": "KR:ko"})
        url = f"{self.BASE_URL}?{params}"
        headers = {"User-Agent": "Mozilla/5.0 (compatible; FactcheckAgentV2/2.0)"}
        for _try in range(3):
            resp = requests.get(url, headers=headers, timeout=self.timeout)
            if resp.status_code == 429:
                time.sleep(15 * (_try + 1))
                continue
            break
        resp.raise_for_status()

        root = ET.fromstring(resp.content)
        items: List[Dict[str, str]] = []
        for item in root.findall("./channel/item")[: self.max_per_query]:
            title = _clean_html(item.findtext("title") or "")
            link = (item.findtext("link") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            desc = _clean_html(item.findtext("description") or "")
            source_el = item.find("source")
            publisher = _clean_html(source_el.text) if (source_el is not None and source_el.text) else "뉴스"

            if not title or not link:
                continue
            items.append(
                {
                    "source": publisher,
                    "topic": title,
                    "desc": desc,
                    "url": link,
                    "published_at": pub_date,
                }
            )
        return items

    def collect(self) -> List[Dict[str, Any]]:
        collected: List[Dict[str, Any]] = []
        rejected = 0
        for base_q, category in self.queries:
            for after_date, before_date in self.date_slices:
                full_q = base_q
                if after_date:
                    full_q += f" after:{after_date}"
                if before_date:
                    full_q += f" before:{before_date}"
                try:
                    raw_items = self._fetch_rss(full_q)
                except Exception as e:
                    print(f"[수집 경고] Tier {self.source_tier} | '{full_q}' 실패: {e}")
                    continue

                tier_prefix = {
                    1: "[공공·정부 관련]",
                    2: "[언론 보도]",
                    3: "[SNS발 미검증 정보]",
                }.get(self.source_tier, "[자료]")

                for it in raw_items:
                    body = it["desc"] if len(it["desc"]) > len(it["topic"]) else it["topic"]
                    text = f"{tier_prefix} {body} (발행: {it['published_at']})".strip()
                    rec, _ = prepare_and_validate_record(
                        source=it["source"],
                        topic=it["topic"],
                        text=text,
                        url=it["url"],
                        source_tier=self.source_tier,
                        category=category,
                        published_at=it["published_at"],
                    )
                    if rec:
                        collected.append(rec)
                    else:
                        rejected += 1

                if self.sleep_sec > 0:
                    time.sleep(self.sleep_sec)

        print(
            f"[수집 완료] Tier {self.source_tier}: 유효 {len(collected):,}건 "
            f"(Quality Gate 탈락 {rejected:,}건)"
        )
        return collected


def build_date_slices(months_back: int) -> List[Tuple[str, str]]:
    """
    대량 확장(1~5만 건) 시 Google News RSS 쿼리당 100건 제한을 넘기 위해
    최근 N개월을 월 단위 구간(after/before)으로 분할합니다.
    """
    if months_back <= 0:
        return [("", "")]
    slices: List[Tuple[str, str]] = []
    now = datetime.now(KST)
    for m in range(months_back):
        end_dt = now - timedelta(days=30 * m)
        start_dt = now - timedelta(days=30 * (m + 1))
        slices.append((start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")))
    return slices


def prune_expired_documents(
    chroma_dir: Path = CHROMA_DIR,
    fts_db_path: Path = DEFAULT_FTS_DB,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL,
) -> int:
    """보존 기한(TTL)이 지난 Tier 3 문서를 SQLite FTS5와 ChromaDB 양쪽에서 동기 삭제합니다."""
    fts_store = SQLiteFTSStore(fts_db_path)
    expired_ids = fts_store.prune_expired()
    if not expired_ids:
        print("[TTL 정리] 만료된 문서가 없습니다.")
        return 0

    try:
        vectorstore = Chroma(
            persist_directory=str(chroma_dir),
            embedding_function=get_embeddings(model_name),
            collection_name=collection_name,
        )
        vectorstore.delete(ids=expired_ids)
    except Exception as e:
        print(f"[TTL 경고] ChromaDB 만료 문서 삭제 중 오류: {e}")

    print(f"[TTL 정리] 만료된 Tier 3 문서 {len(expired_ids)}건을 FTS5 및 ChromaDB에서 삭제했습니다.")
    return len(expired_ids)


def append_sync_history(summary: Dict[str, Any]) -> None:
    SYNC_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SYNC_HISTORY_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")


def run_sync(
    tiers: Sequence[int],
    limit_queries: int = 0,
    max_per_query: int = 50,
    months_back: int = 0,
    batch_size: int = 64,
    device: str = "auto",
    prune_only: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    started_at = datetime.now(KST).strftime("%Y-%m-%dT%H:%M:%S+09:00")
    t0 = time.perf_counter()

    pruned_count = prune_expired_documents()
    if prune_only:
        stats = SQLiteFTSStore(DEFAULT_FTS_DB).get_stats()
        STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        summary = {
            "timestamp": started_at,
            "mode": "prune_only",
            "pruned": pruned_count,
            "inserted": 0,
            "skipped": 0,
            "total_docs": stats["total"],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        append_sync_history(summary)
        return summary

    all_records: List[Dict[str, Any]] = []
    date_slices = build_date_slices(months_back)

    if 0 in tiers:
        all_records.extend(load_tier0_dir(Path("data/tier0")))

    tier_query_map = {
        1: TIER1_QUERIES,
        2: TIER2_QUERIES,
        3: TIER3_QUERIES,
    }
    for t in tiers:
        if t not in tier_query_map:
            continue
        queries = tier_query_map[t]
        if limit_queries > 0:
            queries = queries[:limit_queries]
        collector = GoogleNewsRSSCollector(
            queries=queries,
            source_tier=t,
            max_per_query=max_per_query,
            date_slices=date_slices if t in (1, 2) else [("", "")],
        )
        all_records.extend(collector.collect())

    if dry_run:
        unique_hashes = {r["doc_hash"] for r in all_records}
        print(
            f"[Dry-Run 완료] 수집 총 {len(all_records):,}건 / 고유 문서 {len(unique_hashes):,}건 "
            f"(DB 적재 생략)"
        )
        return {
            "timestamp": started_at,
            "mode": "dry_run",
            "collected": len(all_records),
            "unique_collected": len(unique_hashes),
            "pruned": pruned_count,
        }

    ingest_res = ingest_records(
        records=all_records,
        batch_size=batch_size,
        device=device,
        reset=False,
    )
    summary = {
        "timestamp": started_at,
        "mode": "incremental_sync",
        "tiers": list(tiers),
        "months_back": months_back,
        "collected": len(all_records),
        "inserted": ingest_res["inserted"],
        "skipped": ingest_res["skipped"],
        "pruned": pruned_count,
        "total_docs": ingest_res["stats"]["total"],
        "tier_counts": ingest_res["stats"]["tiers"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    append_sync_history(summary)
    print(f"[동기화 리포트 저장] {SYNC_HISTORY_PATH}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="주간/월간 증분 KB 동기화 파이프라인 (Tier 0~3 + TTL)")
    parser.add_argument("--tiers", type=int, nargs="+", default=[0, 1, 2, 3], help="동기화할 Tier 목록")
    parser.add_argument("--limit-queries", type=int, default=0, help="Tier별 실행할 최대 쿼리 수 (0=전체)")
    parser.add_argument("--max-per-query", type=int, default=40, help="쿼리당 최대 수집 건수")
    parser.add_argument(
        "--months-back",
        type=int,
        default=0,
        help="과거 월별 분할 수집 개월 수 (예: 6이면 최근 6개월 월별 수집으로 대량 확장)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--prune-only", action="store_true", help="만료된 Tier 3(SNS) 문서만 정리")
    parser.add_argument("--dry-run", action="store_true", help="수집만 테스트하고 DB 적재 생략")
    args = parser.parse_args()

    run_sync(
        tiers=args.tiers,
        limit_queries=args.limit_queries,
        max_per_query=args.max_per_query,
        months_back=args.months_back,
        batch_size=args.batch_size,
        device=args.device,
        prune_only=args.prune_only,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
