import argparse
import html
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

import requests

from scripts.bulk_ingest import ingest_records
from src.retrieval.schema import prepare_and_validate_record

_HTML_TAG_RE = re.compile(r"<[^>]+>")

# 1) 국내 공식·주요 언론 직접 RSS 피드 (429 제한 없이 안정 수집)
DIRECT_RSS_FEEDS: List[Tuple[str, str, int, str]] = [
    ("대한민국 정책브리핑", "https://www.korea.kr/rss/policy.xml", 1, "gov_official"),
    ("대한민국 정책브리핑 보도자료", "https://www.korea.kr/rss/pressrelease.xml", 1, "gov_official"),
    ("대한민국 정책브리핑 사실은이렇습니다", "https://www.korea.kr/rss/fact.xml", 1, "gov_official"),
    ("연합뉴스 최신", "https://www.yna.co.kr/rss/news.xml", 2, "news"),
    ("연합뉴스 정치", "https://www.yna.co.kr/rss/politics.xml", 2, "politics"),
    ("연합뉴스 경제", "https://www.yna.co.kr/rss/economy.xml", 2, "economy"),
    ("연합뉴스 사회", "https://www.yna.co.kr/rss/society.xml", 2, "society"),
    ("연합뉴스 국제", "https://www.yna.co.kr/rss/international.xml", 2, "world"),
    ("연합뉴스 IT과학", "https://www.yna.co.kr/rss/it.xml", 2, "science"),
    ("SBS 뉴스", "https://news.sbs.co.kr/news/SectionRssFeed.do?sectionId=01&plink=RSSREADER", 2, "politics"),
    ("SBS 경제", "https://news.sbs.co.kr/news/SectionRssFeed.do?sectionId=02&plink=RSSREADER", 2, "economy"),
    ("SBS 사회", "https://news.sbs.co.kr/news/SectionRssFeed.do?sectionId=03&plink=RSSREADER", 2, "society"),
    ("SBS 생활과학", "https://news.sbs.co.kr/news/SectionRssFeed.do?sectionId=07&plink=RSSREADER", 2, "science"),
    ("한겨레 전체", "https://www.hani.co.kr/rss/", 2, "news"),
    ("경향신문 전체", "https://www.khan.co.kr/rss/rssdata/total_news.xml", 2, "news"),
    ("매일경제 헤드라인", "https://www.mk.co.kr/rss/30000001/", 2, "economy"),
    ("한국경제 전체", "https://www.hankyung.com/feed/all-news", 2, "economy"),
    ("동아일보 전체", "https://rss.donga.com/total.xml", 2, "news"),
]

# 2) 한국어 위키백과 주요 카테고리 기반 공신력 백과 요약 수집 (MediaWiki 공식 API)
WIKI_CATEGORIES: List[Tuple[str, str]] = [
    ("분류:대한민국의_법률", "law"),
    ("분류:대한민국의_헌법", "law"),
    ("분류:한국의_역사", "history"),
    ("분류:조선의_역사", "history"),
    ("분류:대한민국의_외교", "diplomacy"),
    ("분류:대한민국의_정부_기관", "gov_official"),
    ("분류:의학", "science_health"),
    ("분류:감염병", "science_health"),
    ("분류:기후_변화", "science_health"),
    ("분류:경제학_용어", "economy"),
    ("분류:금융", "finance"),
    ("분류:유네스코_세계유산", "culture_unesco"),
]


def _clean_html(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = _HTML_TAG_RE.sub(" ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def collect_direct_rss() -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FactcheckAgentV2/2.5)"}
    for publisher, feed_url, tier, category in DIRECT_RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=headers, timeout=12)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            items = root.findall(".//item")
            cnt = 0
            for it in items:
                title = _clean_html(it.findtext("title") or "")
                link = (it.findtext("link") or "").strip()
                pub = (it.findtext("pubDate") or it.findtext("{http://purl.org/dc/elements/1.1/}date") or "").strip()
                desc = _clean_html(it.findtext("description") or "")
                if not title or not link:
                    continue
                body = desc if len(desc) > len(title) else title
                prefix = "[정부 공식자료]" if tier == 1 else "[언론 보도]"
                rec, _ = prepare_and_validate_record(
                    source=publisher,
                    topic=title,
                    text=f"{prefix} {body} (발행: {pub})",
                    url=link,
                    source_tier=tier,
                    category=category,
                    published_at=pub,
                )
                if rec:
                    records.append(rec)
                    cnt += 1
            print(f"[직접 RSS] {publisher}: {cnt}건 수집")
        except Exception as e:
            print(f"[직접 RSS 스킵] {publisher}: {e}")
        time.sleep(0.3)
    return records


def collect_wikipedia_summaries(max_per_cat: int = 350) -> List[Dict[str, Any]]:
    api_url = "https://ko.wikipedia.org/w/api.php"
    headers = {"User-Agent": "FactcheckCapstoneBot/2.5 (academic research)"}
    records: List[Dict[str, Any]] = []
    seen_titles = set()

    for cat_title, category in WIKI_CATEGORIES:
        titles: List[str] = []
        cmcontinue = ""
        while len(titles) < max_per_cat:
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat_title,
                "cmnamespace": 0,
                "cmlimit": min(200, max_per_cat - len(titles)),
                "format": "json",
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue
            try:
                r = requests.get(api_url, params=params, headers=headers, timeout=12).json()
                members = r.get("query", {}).get("categorymembers", [])
                for m in members:
                    t = m.get("title", "")
                    if t and t not in seen_titles:
                        seen_titles.add(t)
                        titles.append(t)
                cmcontinue = r.get("continue", {}).get("cmcontinue", "")
                if not cmcontinue:
                    break
            except Exception as e:
                print(f"[위키 목록 경고] {cat_title}: {e}")
                break
            time.sleep(0.2)

        cat_added = 0
        for i in range(0, len(titles), 20):
            batch_titles = titles[i : i + 20]
            params = {
                "action": "query",
                "prop": "extracts|info",
                "exintro": 1,
                "explaintext": 1,
                "exchars": 700,
                "inprop": "url",
                "titles": "|".join(batch_titles),
                "format": "json",
            }
            try:
                r = requests.get(api_url, params=params, headers=headers, timeout=15).json()
                pages = r.get("query", {}).get("pages", {})
                for p in pages.values():
                    title = (p.get("title") or "").strip()
                    extract = re.sub(r"\s+", " ", (p.get("extract") or "")).strip()
                    fullurl = p.get("fullurl") or f"https://ko.wikipedia.org/wiki/{urllib.parse.quote(title)}"
                    if not title or len(extract) < 40:
                        continue
                    rec, _ = prepare_and_validate_record(
                        source="한국어 위키백과(공인 백과)",
                        topic=title,
                        text=f"[백과·일반 상식 기준] {extract}",
                        url=fullurl,
                        source_tier=1,
                        category=category,
                        published_at="2026-01-01",
                    )
                    if rec:
                        records.append(rec)
                        cat_added += 1
            except Exception as e:
                print(f"[위키 본문 경고] {cat_title}: {e}")
            time.sleep(0.25)
        print(f"[위키 백과] {cat_title} ({category}): {cat_added}건 수집")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="429 우회 대용량 KB 확장 수집기 (직접 RSS + 위키백과 API)")
    parser.add_argument("--wiki-per-cat", type=int, default=400, help="카테고리당 위키 표제어 수집 상한")
    parser.add_argument("--skip-rss", action="store_true")
    parser.add_argument("--skip-wiki", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    all_records: List[Dict[str, Any]] = []
    if not args.skip_rss:
        all_records.extend(collect_direct_rss())
    if not args.skip_wiki:
        all_records.extend(collect_wikipedia_summaries(max_per_cat=args.wiki_per_cat))

    print(f"\n[총 수집 완료] 유효 후보 {len(all_records):,}건 -> 하이브리드 DB 증분 적재 시작")
    ingest_records(records=all_records, batch_size=args.batch_size, reset=False)


if __name__ == "__main__":
    main()
