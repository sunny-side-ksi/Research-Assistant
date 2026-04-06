"""
research_engine.py — Semantic Scholar API 기반 논문 검색 엔진

사용법:
    from research_engine import search_papers
    results = search_papers("sports marketing sponsorship", limit=10)

직접 실행 (테스트):
    python research_engine.py
"""

import os
import time
import requests
from dataclasses import dataclass, field
from typing import Optional
from config import APIKeys

# ── 상수 ─────────────────────────────────────────────────────────────────────
BASE_URL   = "https://api.semanticscholar.org/graph/v1"
FIELDS     = "title,abstract,authors,year,url,externalIds,openAccessPdf"
TIMEOUT    = 15          # 초
MAX_RETRY  = 3
RETRY_WAIT = 2           # 초 (rate limit 대응)


# ── 데이터 모델 ───────────────────────────────────────────────────────────────
@dataclass
class Paper:
    title:    str
    abstract: str
    authors:  list[str]
    year:     Optional[int]
    url:      str
    pdf_url:  Optional[str]
    doi:      Optional[str]

    def to_dict(self) -> dict:
        return {
            "title":    self.title,
            "abstract": self.abstract,
            "authors":  self.authors,
            "year":     self.year,
            "url":      self.url,
            "pdf_url":  self.pdf_url,
            "doi":      self.doi,
        }

    def summary(self) -> str:
        """터미널 출력용 요약 문자열."""
        author_str = ", ".join(self.authors[:3])
        if len(self.authors) > 3:
            author_str += f" 외 {len(self.authors) - 3}명"
        year_str = str(self.year) if self.year else "연도 미상"
        abstract_preview = (self.abstract[:150] + "…") if len(self.abstract) > 150 else self.abstract
        return (
            f"[{year_str}] {self.title}\n"
            f"  저자  : {author_str or '정보 없음'}\n"
            f"  초록  : {abstract_preview or '초록 없음'}\n"
            f"  URL   : {self.url}\n"
            + (f"  PDF   : {self.pdf_url}\n" if self.pdf_url else "")
        )


# ── 내부 헬퍼 ─────────────────────────────────────────────────────────────────
def _build_headers() -> dict:
    """API 키가 있으면 헤더에 포함, 없으면 익명 요청."""
    headers = {"Accept": "application/json"}
    api_key = APIKeys.semantic_scholar()
    if api_key:
        headers["x-api-key"] = api_key
    return headers


def _parse_paper(raw: dict) -> Paper:
    """API 응답 dict → Paper 객체."""
    # 저자 이름 추출
    authors = [a.get("name", "") for a in raw.get("authors", []) if a.get("name")]

    # URL: Semantic Scholar 논문 페이지
    paper_id = raw.get("paperId", "")
    url = raw.get("url") or (
        f"https://www.semanticscholar.org/paper/{paper_id}" if paper_id else ""
    )

    # PDF URL (오픈액세스)
    pdf_info = raw.get("openAccessPdf") or {}
    pdf_url  = pdf_info.get("url")

    # DOI
    external = raw.get("externalIds") or {}
    doi = external.get("DOI")

    return Paper(
        title    = raw.get("title") or "제목 없음",
        abstract = raw.get("abstract") or "",
        authors  = authors,
        year     = raw.get("year"),
        url      = url,
        pdf_url  = pdf_url,
        doi      = doi,
    )


def _get_with_retry(url: str, params: dict, headers: dict) -> dict:
    """요청 실패 시 최대 MAX_RETRY 회 재시도."""
    last_error: Exception = RuntimeError("알 수 없는 오류")

    for attempt in range(1, MAX_RETRY + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)

            if resp.status_code == 200:
                return resp.json()

            if resp.status_code == 429:
                wait = RETRY_WAIT * attempt
                print(f"  [rate limit] {wait}초 후 재시도 ({attempt}/{MAX_RETRY})…")
                time.sleep(wait)
                continue

            if resp.status_code == 400:
                raise ValueError(f"잘못된 요청 파라미터: {resp.text}")

            if resp.status_code == 403:
                raise PermissionError("API 키가 유효하지 않습니다.")

            resp.raise_for_status()

        except (requests.ConnectionError, requests.Timeout) as e:
            last_error = e
            print(f"  [네트워크 오류] {e} — {RETRY_WAIT}초 후 재시도 ({attempt}/{MAX_RETRY})")
            time.sleep(RETRY_WAIT)

    raise ConnectionError(f"요청 실패 ({MAX_RETRY}회 시도): {last_error}")


# ── 공개 인터페이스 ───────────────────────────────────────────────────────────
def search_papers(
    query: str,
    limit: int = 10,
    year_range: Optional[tuple[int, int]] = None,
    open_access_only: bool = False,
) -> list[Paper]:
    """
    Semantic Scholar에서 논문을 검색합니다.

    Args:
        query           : 검색 키워드 (영문 권장)
        limit           : 반환할 논문 수 (기본 10, 최대 100)
        year_range      : (시작연도, 종료연도) 예: (2020, 2025)
        open_access_only: True 이면 PDF 있는 논문만 반환

    Returns:
        list[Paper]: 검색 결과 논문 목록

    Raises:
        ValueError      : 검색어가 비어있을 때
        ConnectionError : 네트워크/API 반복 실패 시
    """
    query = query.strip()
    if not query:
        raise ValueError("검색어를 입력하세요.")

    limit = max(1, min(limit, 100))

    params: dict = {
        "query":  query,
        "limit":  limit,
        "fields": FIELDS,
    }

    if year_range:
        start, end = year_range
        params["year"] = f"{start}-{end}"

    if open_access_only:
        params["openAccessPdf"] = ""      # 빈 문자열 = 필터 ON

    headers = _build_headers()
    mode    = "인증" if "x-api-key" in headers else "익명"
    print(f"[검색] '{query}' | 최대 {limit}편 | {mode} 모드")

    data    = _get_with_retry(f"{BASE_URL}/paper/search", params, headers)
    raw_list: list[dict] = data.get("data", [])

    papers = [_parse_paper(r) for r in raw_list]

    if open_access_only:
        papers = [p for p in papers if p.pdf_url]

    print(f"  → {len(papers)}편 수집 완료\n")
    return papers


def search_papers_safe(query: str, **kwargs) -> tuple[list[Paper], Optional[str]]:
    """
    예외를 raise 하지 않는 안전한 래퍼.
    Streamlit 앱에서 try/except 없이 바로 사용할 때 편리합니다.

    Returns:
        (papers, error_message)  — 성공 시 error_message 는 None
    """
    try:
        return search_papers(query, **kwargs), None
    except ValueError as e:
        return [], f"입력 오류: {e}"
    except PermissionError as e:
        return [], f"인증 오류: {e}"
    except ConnectionError as e:
        return [], f"네트워크 오류: {e}"
    except Exception as e:
        return [], f"알 수 없는 오류: {e}"


# ── 직접 실행 시 간단 테스트 ──────────────────────────────────────────────────
if __name__ == "__main__":
    TEST_QUERY = "sports sponsorship consumer behavior"

    papers, error = search_papers_safe(TEST_QUERY, limit=5, year_range=(2020, 2025))

    if error:
        print(f"오류 발생: {error}")
    else:
        print(f"{'─' * 60}")
        for i, p in enumerate(papers, 1):
            print(f"[{i}] {p.summary()}")
            print(f"{'─' * 60}")
