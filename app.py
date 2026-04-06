"""
app.py — 연구 보조 Streamlit 대시보드 (Gemini API)

실행:
    streamlit run app.py
"""

import os
import json
import time
from google import genai
from google.genai import types as genai_types
import streamlit as st
from research_engine import Paper, search_papers_safe
from config import GeminiConfig

# ── 페이지 기본 설정 ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 커스텀 CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #f8f9fb; }

[data-testid="stSidebar"] { background: #1a1f36; color: #e0e4f0; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown p { color: #b0b8d4 !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #e0e4f0 !important; }

.paper-card {
    background: #ffffff;
    border-left: 4px solid #4f6ef7;
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 1px 4px rgba(0,0,0,.07);
}
.paper-title  { font-size:1.05rem; font-weight:700; color:#1a1f36; margin-bottom:4px; }
.paper-meta   { font-size:0.82rem; color:#6b7280; margin-bottom:10px; }
.paper-abstract {
    font-size:0.88rem; color:#374151; line-height:1.6;
    border-top:1px solid #f0f1f5; padding-top:10px; margin-top:6px;
}
.badge-pdf {
    background:#d1fae5; color:#065f46; border-radius:4px;
    padding:1px 7px; font-size:0.75rem; font-weight:600; margin-left:8px;
}
.summary-box {
    background:#eff6ff; border-left:3px solid #3b82f6; border-radius:6px;
    padding:14px 18px; margin-top:10px; font-size:0.88rem; color:#1e3a5f; line-height:1.65;
}

/* 변수/척도 패널 */
.analysis-panel {
    background:#fafafa; border:1px solid #e5e7eb;
    border-radius:8px; padding:16px 20px; margin-top:10px;
}
.analysis-panel h4 {
    font-size:0.82rem; font-weight:700; letter-spacing:.04em;
    text-transform:uppercase; color:#6b7280; margin:14px 0 6px;
}
.analysis-panel h4:first-child { margin-top:0; }
.var-row {
    display:flex; align-items:flex-start; gap:10px;
    padding:7px 0; border-bottom:1px solid #f3f4f6; font-size:0.85rem;
}
.var-row:last-child { border-bottom:none; }
.var-name  { flex:0 0 160px; font-weight:600; color:#1a1f36; }
.var-scale { flex:1; color:#374151; }
.var-items { flex:0 0 80px; text-align:right; color:#6b7280; font-size:0.8rem; }
.chip {
    display:inline-block; border-radius:99px; padding:2px 9px;
    font-size:0.72rem; font-weight:600; margin-right:4px; vertical-align:middle;
}
.chip-iv  { background:#dbeafe; color:#1e40af; }
.chip-dv  { background:#fce7f3; color:#9d174d; }
.chip-med { background:#d1fae5; color:#065f46; }
.chip-mod { background:#fef3c7; color:#92400e; }
.chip-cov { background:#f3f4f6; color:#374151; }
.method-row { display:flex; gap:16px; flex-wrap:wrap; margin-top:4px; }
.method-item { font-size:0.83rem; color:#374151; }
.method-label { font-weight:600; color:#6b7280; margin-right:4px; }

/* 척도 키워드 배지 */
.badge-scale-verified {
    background: #059669; color: #fff; border-radius: 4px;
    padding: 2px 8px; font-size: 0.72rem; font-weight: 700;
    margin-left: 6px; letter-spacing: .03em;
}
.badge-kw {
    background: #fef3c7; color: #92400e; border-radius: 4px;
    padding: 1px 6px; font-size: 0.7rem; font-weight: 600;
    margin: 2px 2px 0 0; display: inline-block;
}
.badge-kw-count {
    background: #4f6ef7; color: #fff; border-radius: 99px;
    padding: 1px 8px; font-size: 0.72rem; font-weight: 700; margin-left: 6px;
}
.paper-card-verified {
    border-left: 4px solid #059669 !important;
    background: #f0fdf4 !important;
}
.filter-bar {
    background: #fff; border: 1px solid #e5e7eb; border-radius: 8px;
    padding: 12px 18px; margin-bottom: 16px;
    display: flex; gap: 20px; align-items: center; flex-wrap: wrap;
}

/* Research Model Analyzer */
.rma-section {
    background:#ffffff; border-radius:10px; padding:22px 26px;
    margin-bottom:18px; box-shadow:0 1px 4px rgba(0,0,0,.07);
}
.rma-section h3 { font-size:1rem; font-weight:700; color:#1a1f36; margin-bottom:12px; }
.rma-score {
    display:inline-block; background:#4f6ef7; color:#fff;
    border-radius:8px; padding:6px 18px; font-size:1.4rem; font-weight:800;
}
.rma-tag {
    display:inline-block; background:#f0f4ff; color:#3b5bdb;
    border-radius:6px; padding:3px 10px; font-size:0.8rem;
    font-weight:600; margin:3px 3px 3px 0;
}
.rma-item {
    padding:8px 0; border-bottom:1px solid #f3f4f6;
    font-size:0.88rem; color:#374151; line-height:1.6;
}
.rma-item:last-child { border-bottom:none; }
.rma-item::before { content:"• "; color:#4f6ef7; font-weight:700; }
.strength-item::before { content:"✓ "; color:#059669; font-weight:700; }
.suggest-item::before  { content:"→ "; color:#d97706; font-weight:700; }

/* Full-text Deep Dive */
.dd-header {
    background: linear-gradient(135deg, #1a1f36 0%, #2d3561 100%);
    border-radius: 12px; padding: 28px 32px; margin-bottom: 24px; color: #fff;
}
.dd-header h2 { font-size:1.4rem; font-weight:800; margin:0 0 6px; color:#fff; }
.dd-header p  { font-size:0.9rem; color:#b0b8d4; margin:0; }
.dd-study-card {
    background:#fff; border-radius:10px 10px 0 0; border:1px solid #e5e7eb;
    border-bottom:none; padding:20px 28px 0;
    box-shadow:0 2px 8px rgba(0,0,0,.06);
    margin-bottom:0;
}
.dd-study-title {
    font-size:1.05rem; font-weight:800; color:#1a1f36;
    background:#f0f4ff; border-left:4px solid #4f6ef7;
    padding:8px 14px; border-radius:0 6px 6px 0; margin-bottom:0;
}
.dd-table { width:100%; border-collapse:collapse; font-size:0.86rem; margin-top:8px; }
.dd-table th {
    background:#f8f9fb; color:#374151; font-weight:700;
    padding:10px 14px; text-align:left;
    border:1px solid #e5e7eb; white-space:nowrap;
}
.dd-table td {
    padding:10px 14px; border:1px solid #e5e7eb;
    color:#374151; line-height:1.65; vertical-align:top;
}
.dd-table tr:hover td { background:#fafbff; }
.dd-sw-strength { color:#059669; font-weight:600; }
.dd-sw-weak     { color:#dc2626; font-weight:600; }
.dd-summary-card {
    background:#fffbeb; border:1px solid #fcd34d; border-radius:10px;
    padding:22px 26px; margin-top:24px;
}
.dd-summary-card h3 { font-size:1rem; font-weight:800; color:#92400e; margin-bottom:10px; }
.dd-contribution-card {
    background:#f0fdf4; border:1px solid #6ee7b7; border-radius:10px;
    padding:22px 26px; margin-top:16px;
}
.dd-contribution-card h3 { font-size:1rem; font-weight:800; color:#065f46; margin-bottom:10px; }
</style>
""", unsafe_allow_html=True)


# ── 세션 상태 초기화 ──────────────────────────────────────────────────────────
def _init_state():
    defaults = {
        "papers":       [],
        "last_query":   "",
        "summaries":    {},
        "summarizing":  {},
        "analyses":     {},
        "analysing":    {},
        "rma_result":      None,
        "rma_running":     False,
        "scale_verified":  {},   # {orig_index: {"verified": bool, "reason": str, "scales": []}}
        "scale_verifying": {},   # {orig_index: bool}
        "dd_result":       None,
        "dd_running":      False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ── Gemini SDK 초기화 (앱 시작 시 1회) ────────────────────────────────────────
def _get_genai_client() -> "genai.Client":
    """google.genai 클라이언트를 생성. API 키는 환경변수에서 읽음."""
    api_key = os.getenv("GEMINI_API_KEY", "")
    return genai.Client(api_key=api_key)

_GENAI_CLIENT: "genai.Client" = _get_genai_client()


# ── Gemini 헬퍼 ───────────────────────────────────────────────────────────────
def _gemini_call(prompt: str, api_key: str, image=None, max_output_tokens: int = 65536,
                 disable_thinking: bool = False, json_mode: bool = False) -> str:
    """Gemini API 호출. rate limit 시 exponential backoff으로 최대 3회 재시도."""
    contents: list = [prompt]
    if image is not None:
        contents.append(image)
    delays = [5, 15, 30]   # 재시도 대기 시간(초): 1차·2차·3차
    cfg_kwargs: dict = {"max_output_tokens": max_output_tokens}
    if disable_thinking:
        cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=0)
    if json_mode:
        cfg_kwargs["response_mime_type"] = "application/json"
    for attempt, delay in enumerate(delays, start=1):
        try:
            resp = _GENAI_CLIENT.models.generate_content(
                model=GeminiConfig.MODEL,
                contents=contents,
                config=genai_types.GenerateContentConfig(**cfg_kwargs),
            )
            return resp.text
        except Exception as e:
            err = str(e)
            if "API_KEY_INVALID" in err or "API key" in err:
                return "__AUTH_ERROR__"
            if "spending cap" in err.lower() or "billing" in err.lower():
                return "__SPEND_ERROR__"
            if "quota" in err.lower() or "rate" in err.lower() or "resource_exhausted" in err.lower():
                if attempt < len(delays):
                    time.sleep(delay)
                    continue
                return "__RATE_ERROR__"
            return f"__ERROR__{e}"
    return "__RATE_ERROR__"

def _check_gemini_key(api_key: str) -> bool:
    return bool(api_key and not api_key.startswith("your_"))

def _gemini_error_msg(raw: str) -> str | None:
    if raw == "__AUTH_ERROR__":
        return "Gemini API 키가 올바르지 않습니다."
    if raw == "__SPEND_ERROR__":
        return "Google AI Studio 지출 한도를 초과했습니다. AI Studio → 결제 설정에서 한도를 높이거나 해제해 주세요."
    if raw == "__RATE_ERROR__":
        return "API 호출 한도 초과. 잠시 후 재시도하세요."
    if raw.startswith("__ERROR__"):
        return f"오류: {raw[9:]}"
    return None


# ── 척도 키워드 필터링 ────────────────────────────────────────────────────────
# 우선 노출 대상 키워드 (소문자 비교)
SCALE_KEYWORDS: list[str] = [
    "likert", "scale", "measured by", "measurement",
    "questionnaire", "reliability", "validity",
    "cronbach", "factor analysis", "survey instrument",
    "item", "subscale", "construct",
]

def _keyword_score(paper: "Paper") -> tuple[int, list[str]]:
    """초록+제목에서 척도 키워드 매칭 수와 발견된 키워드 목록을 반환."""
    text = ((paper.abstract or "") + " " + (paper.title or "")).lower()
    found = [kw for kw in SCALE_KEYWORDS if kw in text]
    return len(found), found


def _sort_papers(
    papers: list["Paper"],
    keyword_first: bool,
    verified_first: bool,
    verified_set: set[int],          # orig index 기준
) -> list[tuple[int, "Paper"]]:
    """(orig_index, paper) 쌍 리스트를 정렬해 반환."""
    indexed = list(enumerate(papers))

    def _key(pair):
        idx, p = pair
        kw_score, _ = _keyword_score(p)
        is_verified  = idx in verified_set
        # 내림차순: 음수로 뒤집기
        return (
            -(1 if (verified_first and is_verified) else 0),
            -(kw_score if keyword_first else 0),
        )

    return sorted(indexed, key=_key)


# ── Gemini Scale Verified 검증 ────────────────────────────────────────────────
_VERIFY_PROMPT = """\
당신은 학술 논문 방법론 전문가입니다.
아래 논문 초록을 읽고, 이 논문이 **검증된 측정 척도(validated scale)**를 사용했는지 판단하세요.
반드시 아래 JSON 형식으로만 답변하세요. 추가 설명 없이 JSON만 출력하세요.

판단 기준:
- Likert 척도, 설문 문항, 신뢰도(Cronbach α), 타당도 검증 등 척도 사용 증거가 있으면 verified=true
- 척도 관련 언급이 전혀 없거나 모호하면 verified=false

JSON 형식:
{{
  "verified": true,
  "confidence": "high|medium|low",
  "reason": "판단 근거 1~2문장 (한국어)",
  "scales": ["언급된 척도나 측정 도구명 (없으면 빈 배열)"]
}}

논문 제목: {title}
초록:
{abstract}
"""

def _verify_scale(title: str, abstract: str, api_key: str) -> dict:
    """Gemini로 척도 사용 여부를 검증. 반환: {"verified": bool, "confidence": str, "reason": str, "scales": []}"""
    raw = _gemini_call(_VERIFY_PROMPT.format(title=title, abstract=abstract), api_key,
                       disable_thinking=True, json_mode=True)
    err = _gemini_error_msg(raw)
    if err:
        return {"error": err}
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": f"파싱 실패: {raw[:120]}"}


# ── 초록 요약 (Gemini) ────────────────────────────────────────────────────────
def _summarize_abstract(title: str, abstract: str, api_key: str) -> str:
    prompt = (
        f"다음 논문의 초록을 한국어로 3~5문장으로 요약해 주세요. "
        f"핵심 연구 목적, 방법, 주요 결과를 포함하세요.\n\n"
        f"논문 제목: {title}\n\n초록:\n{abstract}"
    )
    result = _gemini_call(prompt, api_key)
    err = _gemini_error_msg(result)
    return err if err else result


# ── 변수/척도 추출 (Gemini) ───────────────────────────────────────────────────
_ANALYSIS_PROMPT = """\
당신은 학술 논문 분석 전문가입니다.
아래 논문의 제목과 초록을 읽고, 연구에서 사용된 변수와 측정 척도를 파악하여
반드시 아래 JSON 형식으로만 답변하세요. 추가 설명 없이 JSON만 출력하세요.

JSON 형식:
{{
  "variables": [
    {{
      "type": "독립변수|종속변수|매개변수|조절변수|공변량",
      "name_ko": "한국어 변수명",
      "name_en": "English variable name",
      "scale_name": "척도명 또는 출처 (예: Bandura(1986) 자기효능감 척도)",
      "items": "문항 수 (예: 5문항, 정보없음)",
      "measurement": "측정 방식 (예: 5점 Likert, 정보없음)"
    }}
  ],
  "methodology": "연구 방법론 (예: 구조방정식모델, 다중회귀 등, 정보없음)",
  "sample": "표본 특성 (예: 대학생 312명, 정보없음)",
  "analysis_tool": "분석 도구 (예: AMOS, SPSS, R, 정보없음)"
}}

초록에 언급되지 않은 정보는 "정보없음" 으로 표기하세요.
논문 제목: {title}
초록:
{abstract}
"""

def _extract_variables_and_scales(title: str, abstract: str, api_key: str) -> dict:
    raw = _gemini_call(_ANALYSIS_PROMPT.format(title=title, abstract=abstract), api_key,
                       disable_thinking=True, json_mode=True)
    err = _gemini_error_msg(raw)
    if err:
        return {"error": err}
    # ```json ... ``` 래핑 제거
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        return {"error": f"응답 파싱 실패: {e}"}


_TYPE_CHIP = {
    "독립변수": ("IV",  "chip-iv"),
    "종속변수": ("DV",  "chip-dv"),
    "매개변수": ("Med", "chip-med"),
    "조절변수": ("Mod", "chip-mod"),
    "공변량":   ("Cov", "chip-cov"),
}

def _render_analysis(result: dict) -> str:
    if "error" in result:
        return f'<div class="analysis-panel" style="color:#dc2626;">오류: {result["error"]}</div>'
    variables     = result.get("variables", [])
    methodology   = result.get("methodology",   "정보없음")
    sample        = result.get("sample",         "정보없음")
    analysis_tool = result.get("analysis_tool",  "정보없음")
    var_rows = ""
    for v in variables:
        vtype = v.get("type", "기타")
        label, css = _TYPE_CHIP.get(vtype, (vtype[:3], "chip-cov"))
        measure_str = ""
        m = v.get("measurement", "")
        if m and m != "정보없음":
            measure_str = f" / {m}"
        var_rows += f"""
<div class="var-row">
  <div class="var-name">
    <span class="chip {css}">{label}</span>{v.get('name_ko','')}
    <div style="font-size:0.75rem;color:#9ca3af;margin-top:2px;">{v.get('name_en','')}</div>
  </div>
  <div class="var-scale">{v.get('scale_name','정보없음')}{measure_str}</div>
  <div class="var-items">{v.get('items','정보없음')}</div>
</div>"""
    if not var_rows:
        var_rows = '<div style="color:#9ca3af;font-size:0.85rem;">초록에서 변수 정보를 추출하지 못했습니다.</div>'
    return f"""
<div class="analysis-panel">
  <h4>변수 &amp; 척도</h4>
  <div style="display:flex;gap:4px;margin-bottom:8px;flex-wrap:wrap;">
    <span class="chip chip-iv">IV 독립변수</span>
    <span class="chip chip-dv">DV 종속변수</span>
    <span class="chip chip-med">Med 매개변수</span>
    <span class="chip chip-mod">Mod 조절변수</span>
  </div>
  {var_rows}
  <h4>연구 설계</h4>
  <div class="method-row">
    <div class="method-item"><span class="method-label">방법론</span>{methodology}</div>
    <div class="method-item"><span class="method-label">표본</span>{sample}</div>
    <div class="method-item"><span class="method-label">분석도구</span>{analysis_tool}</div>
  </div>
</div>"""


# ── Research Model Analyzer (Gemini) ─────────────────────────────────────────

# Step 1 프롬프트: 연구 모형에서 Semantic Scholar 검색 쿼리 추출
_CONCEPT_EXTRACT_PROMPT = """\
아래 연구 모형 설명을 보고, Semantic Scholar에서 검색할 영어 키워드 쿼리 목록을
JSON 배열 형식으로만 반환하세요. 추가 설명 없이 JSON만 출력하세요.

규칙:
- 변수 간 관계(인과경로)마다 1개 쿼리 (예: "sponsorship fit brand attitude")
- 핵심 이론마다 1개 쿼리 (예: "signaling theory consumer behavior")
- 총 최대 6개 이하

JSON 형식:
{{"search_queries": ["query1", "query2"]}}

연구 모형:
{model_description}
"""

# Step 3 프롬프트: 실제 논문 DB를 주입하여 환각 방지 분석
_RMA_PROMPT = """\
당신은 학술 연구 방법론 전문가입니다.
아래 연구 모형을 분석하고 반드시 아래 JSON 형식으로만 답변하세요. 추가 설명 없이 JSON만 출력하세요.

⚠️ 환각(Hallucination) 방지 필수 지침:
- citations·references에 인용하는 문헌은 반드시 아래 [참고문헌 데이터베이스]에 존재하는 논문만 사용하세요.
- 저자명·연도·제목을 절대 지어내지 마세요.
- 데이터베이스에 적합한 문헌이 없으면 해당 citations 배열을 빈 배열([])로 두세요.
- 인용 형식은 APA 7th edition을 따르세요 (저자, 연도, 제목, 저널/DOI 순).

[참고문헌 데이터베이스]
{reference_db}

JSON 형식:
{{
  "overall_score": 8,
  "validity": {{
    "score": 8,
    "summary": "이론적 타당성에 대한 전체 평가 (2~3문장)",
    "theories": [
      {{
        "name": "이론명 (예: Signaling Theory)",
        "description": "이론 핵심 내용 및 연구 모형 적용 이유 (1~2문장)",
        "citation": "데이터베이스 기반 APA 7th 인용 (없으면 빈 문자열)"
      }}
    ]
  }},
  "relationships": [
    {{
      "path": "변수A → 변수B",
      "direction": "정(+)|부(-)|불명확",
      "basis": "이론적 근거 설명 (1~2문장)",
      "strength": "강|중|약",
      "citations": ["데이터베이스 기반 APA 7th 인용 1", "인용 2"]
    }}
  ],
  "strengths": ["강점 1", "강점 2", "강점 3"],
  "suggestions": [
    {{
      "category": "변수 추가|측정 방법|표본|분석 방법|이론적 근거",
      "detail": "구체적인 보완 제안 내용",
      "citations": ["관련 선행연구 APA 7th 인용 (데이터베이스 기반, 없으면 빈 배열)"]
    }}
  ],
  "missing_variables": ["누락 가능성이 있는 변수 1", "변수 2"],
  "references": [
    "본문에 인용된 모든 문헌을 APA 7th 형식으로 정리한 리스트 (데이터베이스 기반)"
  ]
}}

분석 기준:
- 변수 간 관계의 이론적 타당성
- 매개/조절변수 설정의 적절성
- 독립변수와 종속변수의 논리적 흐름
- 선행연구 기반의 가설 설정 가능성
- 연구 모형의 완결성 및 보완 필요 사항

연구 모형 설명:
{model_description}
"""


def _gemini_call_rma(prompt: str, api_key: str, image=None) -> str:
    """연구 모형 분석 전용 Gemini 호출 — gemini-2.5-pro 고정."""
    contents: list = [prompt]
    if image is not None:
        contents.append(image)
    delays = [5, 15, 30]
    for attempt, delay in enumerate(delays, start=1):
        try:
            resp = _GENAI_CLIENT.models.generate_content(
                model=GeminiConfig.RMA_MODEL,
                contents=contents,
                config=genai_types.GenerateContentConfig(max_output_tokens=65536),
            )
            return resp.text
        except Exception as e:
            err = str(e)
            if "API_KEY_INVALID" in err or "API key" in err:
                return "__AUTH_ERROR__"
            if "spending cap" in err.lower() or "billing" in err.lower():
                return "__SPEND_ERROR__"
            if "quota" in err.lower() or "rate" in err.lower() or "resource_exhausted" in err.lower():
                if attempt < len(delays):
                    time.sleep(delay)
                    continue
                return "__RATE_ERROR__"
            return f"__ERROR__{e}"
    return "__RATE_ERROR__"


def _extract_model_concepts(description: str, api_key: str, image=None) -> list[str]:
    """Step 1: 연구 모형에서 Semantic Scholar 검색 쿼리 목록을 추출합니다."""
    prompt = _CONCEPT_EXTRACT_PROMPT.format(model_description=description or "(이미지 참조)")
    raw = _gemini_call_rma(prompt, api_key, image=image)
    if raw.startswith("__"):
        return []
    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("```")[1]
        if clean.startswith("json"):
            clean = clean[4:]
    try:
        return json.loads(clean).get("search_queries", [])[:6]
    except Exception:
        return []


def _build_ref_db(queries: list[str]) -> str:
    """Step 2: Semantic Scholar로 실제 논문을 검색하여 참고문헌 DB 문자열을 반환합니다."""
    seen: dict[str, object] = {}
    for q in queries:
        papers, _ = search_papers_safe(q, limit=5)
        for p in papers:
            key = p.title.lower().strip()
            if key not in seen and p.abstract:
                seen[key] = p

    lines = []
    for i, p in enumerate(list(seen.values())[:20], 1):
        # 저자 정리
        if len(p.authors) > 3:
            author_str = ", ".join(p.authors[:3]) + ", et al."
        elif p.authors:
            author_str = ", ".join(p.authors)
        else:
            author_str = "Unknown Author"
        year = p.year or "n.d."
        doi_str = f" https://doi.org/{p.doi}" if p.doi else (f" {p.url}" if p.url else "")
        lines.append(f"[{i}] {author_str} ({year}). {p.title}.{doi_str}")

    return "\n".join(lines) if lines else "(검색된 논문 없음 — 인용을 생략하세요)"


def _analyze_research_model(description: str, api_key: str, image=None, ref_db: str = "") -> dict:
    """Step 3: 실제 선행연구 DB를 주입하여 Gemini로 연구 모형을 분석합니다."""
    prompt = _RMA_PROMPT.format(
        model_description=description or "(이미지 참조)",
        reference_db=ref_db or "(참고문헌 데이터베이스 없음 — 인용을 생략하세요)",
    )
    raw = _gemini_call_rma(prompt, api_key, image=image)
    err = _gemini_error_msg(raw)
    if err:
        return {"error": err}
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        return {"error": f"응답 파싱 실패: {e}", "raw": raw}


# ── Full-text Deep Dive ───────────────────────────────────────────────────────
def _strip_references(text: str) -> str:
    """참고문헌 섹션 이후 텍스트를 제거합니다."""
    import re
    # 참고문헌 섹션 시작을 나타내는 일반적인 헤딩 패턴
    pattern = re.compile(
        r'\n\s*(?:references|참고\s*문헌|bibliography|works\s+cited|문헌)\s*\n',
        re.IGNORECASE,
    )
    m = pattern.search(text)
    if m:
        return text[:m.start()]
    return text


def _upload_pdf_to_gemini(uploaded_file) -> object:
    """Gemini File API에 PDF를 업로드하고 파일 객체를 반환합니다."""
    import tempfile
    data = uploaded_file.read()
    suffix = ".pdf"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        gemini_file = _GENAI_CLIENT.files.upload(
            file=tmp_path,
            config=genai_types.UploadFileConfig(
                mime_type="application/pdf",
                display_name=uploaded_file.name,
            ),
        )
    finally:
        os.unlink(tmp_path)
    return gemini_file


_DD_PROMPT = """\
당신은 학술 논문 방법론 전문가입니다.
첨부된 PDF 논문을 처음 페이지부터 마지막 페이지까지 빠짐없이 읽고, 반드시 아래 JSON 형식으로만 답변하세요.
추가 설명 없이 JSON만 출력하세요.

[분석 지침]
1. 논문의 처음부터 끝까지 모든 Study(실험/연구)를 빠짐없이 찾아내세요.
   Study 1, Study 2, Experiment 1, Experiment 2 등 어떤 명칭이든 독립 연구 단위를 모두 개별 객체로 분리하세요.
   단일 연구인 경우 "study_label"을 "단일 연구"로 설정하세요.
2. IV/DV 항목에는 독립변수·종속변수·매개변수·조절변수를 모두 포함하세요.
3. Methodology Strength & Weakness는 방법론적 관점에서 구체적으로 서술하세요.
4. 전체 요약(overall_summary)과 시사점(contribution)은 논문 전체를 기반으로 작성하세요.
5. "methods" 필드는 반드시 JSON 객체({{"design":…,"sample":…,"analysis":…}})여야 하며 문자열로 출력하지 마세요.
6. "variables" 필드도 반드시 JSON 객체({{"IV":[…],"DV":[…],"Mediator":[…],"Moderator":[…]}})여야 합니다.
7. 그림(Figure)·도표(Table)에 포함된 연구 모형, 결과 수치도 함께 참고하여 분석하세요.
8. "scenario" 필드에는 실험 절차를 시간 순서대로 서술하세요. 피험자 모집/할당 → 사전 설문 → 자극물 제시 → 종속변수 측정 → 조작 점검 → 디브리핑 흐름으로, 논문에 명시된 조건명·문항 수·측정 도구 등 구체적 수치를 포함하세요.

JSON 형식:
{{
  "studies": [
    {{
      "study_label": "Study 1",
      "goal": "이 연구의 구체적 목적 (2~3문장)",
      "variables": {{
        "IV": ["독립변수 목록"],
        "DV": ["종속변수 목록"],
        "Mediator": ["매개변수 목록 (없으면 빈 배열)"],
        "Moderator": ["조절변수 목록 (없으면 빈 배열)"]
      }},
      "methods": {{
        "design": "실험 설계 방식 (예: 온라인 설문, 실험 설계, 종단 연구 등)",
        "sample": "표본 크기 및 특성 (예: 대학생 312명)",
        "analysis": "분석 방법 (예: 구조방정식모델, 다중회귀분석, Hayes PROCESS 등)"
      }},
      "strength": "방법론적 강점 (2~3문장)",
      "weakness": "방법론적 한계 및 비판적 보완점 (2~3문장)",
      "scenario": "실험 절차를 시간 순서대로 서술. 피험자 모집 및 할당 → 사전 설문(공변인·조작 확인 등) → 자극물(시나리오·영상·광고 등) 제시 → 주요 측정(IV·DV·매개·조절 변수 응답) → 조작 점검(manipulation check) → 디브리핑 순서로 구체적으로 서술. 논문에 명시된 표현과 수치(조건 수, 문항 수 등)를 최대한 반영하세요."
    }}
  ],
  "overall_summary": "논문 전체의 핵심 요약 (3~5문장, 한국어)",
  "contribution": "이론적·실무적 시사점 및 학술적 기여 (3~5문장, 한국어)"
}}

논문 전문:
{full_text}
"""

def _analyze_pdf_native(gemini_file, api_key: str) -> dict:
    """Gemini File API를 사용해 PDF를 직접 분석합니다 (그림·도표 포함)."""
    delays = [10, 30, 60]
    for attempt, delay in enumerate(delays, start=1):
        try:
            resp = _GENAI_CLIENT.models.generate_content(
                model=GeminiConfig.MODEL,
                contents=[gemini_file, _DD_PROMPT],
                config=genai_types.GenerateContentConfig(
                    max_output_tokens=65536,
                ),
            )
            raw = resp.text
            break
        except Exception as e:
            err_str = str(e)
            if "API_KEY_INVALID" in err_str or "API key" in err_str:
                return {"error": "Gemini API 키가 올바르지 않습니다."}
            if "spending cap" in err_str.lower() or "billing" in err_str.lower():
                return {"error": "Google AI Studio 지출 한도를 초과했습니다."}
            if attempt < len(delays) and (
                "quota" in err_str.lower() or "rate" in err_str.lower() or "resource_exhausted" in err_str.lower()
            ):
                time.sleep(delay)
                continue
            return {"error": f"API 오류: {e}"}
    else:
        return {"error": "API 호출 한도 초과. 잠시 후 재시도하세요."}

    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("```")[1]
        if clean.startswith("json"):
            clean = clean[4:]
    try:
        return json.loads(clean)
    except json.JSONDecodeError as e:
        return {"error": f"응답 파싱 실패: {e}", "raw": raw}


def _deep_dive_to_md(result: dict) -> str:
    """Deep Dive 분석 결과를 Markdown 문자열로 변환."""
    lines = ["# 논문 정밀 분석 결과\n"]

    studies      = result.get("studies", [])
    overall_sum  = result.get("overall_summary", "")
    contribution = result.get("contribution", "")

    for study in studies:
        label   = study.get("study_label", "연구")
        goal    = study.get("goal", "—")
        methods = study.get("methods", {})
        if not isinstance(methods, dict):
            methods = {"design": str(methods)} if methods else {}
        design   = methods.get("design",   "정보없음")
        sample   = methods.get("sample",   "정보없음")
        analysis = methods.get("analysis", "정보없음")
        strength = study.get("strength", "—")
        weakness = study.get("weakness", "—")
        scenario = study.get("scenario", "")

        vars_d  = study.get("variables", {}) if isinstance(study.get("variables"), dict) else {}
        iv_str  = " / ".join(vars_d.get("IV",        [])) or "—"
        dv_str  = " / ".join(vars_d.get("DV",        [])) or "—"
        med_str = " / ".join(vars_d.get("Mediator",  [])) or "없음"
        mod_str = " / ".join(vars_d.get("Moderator", [])) or "없음"

        lines.append(f"## 🔬 {label}\n")
        lines.append(f"### 분석 결과\n")
        lines.append(f"| 항목 | 내용 |")
        lines.append(f"|------|------|")
        lines.append(f"| **Goal** | {goal} |")
        lines.append(f"| **독립변수 (IV)** | {iv_str} |")
        lines.append(f"| **종속변수 (DV)** | {dv_str} |")
        lines.append(f"| **매개변수** | {med_str} |")
        lines.append(f"| **조절변수** | {mod_str} |")
        lines.append(f"| **실험 설계** | {design} |")
        lines.append(f"| **표본** | {sample} |")
        lines.append(f"| **분석 방법** | {analysis} |")
        lines.append(f"| **방법론적 강점** | {strength} |")
        lines.append(f"| **한계·보완점** | {weakness} |")
        lines.append("")

        if scenario:
            lines.append(f"### 🎬 실험 시나리오\n")
            lines.append(scenario)
            lines.append("")

    if overall_sum:
        lines.append("---\n")
        lines.append("## 📋 전체 핵심 요약\n")
        lines.append(overall_sum)
        lines.append("")

    if contribution:
        lines.append("## 💡 연구의 시사점 (Contribution)\n")
        lines.append(contribution)
        lines.append("")

    return "\n".join(lines)


def _render_deep_dive(result: dict):
    """Deep Dive 분석 결과를 Streamlit으로 렌더링."""
    if "error" in result:
        st.error(f"분석 오류: {result['error']}")
        if "raw" in result:
            with st.expander("원본 응답 확인"):
                st.text(result["raw"])
        return

    studies      = result.get("studies", [])
    overall_sum  = result.get("overall_summary", "")
    contribution = result.get("contribution", "")

    st.markdown(f"""
<div class="dd-header">
  <h2>📄 논문 정밀 분석 결과</h2>
  <p>총 <b>{len(studies)}</b>개 연구 감지됨 &nbsp;·&nbsp; Gemini 전문 분석</p>
</div>""", unsafe_allow_html=True)

    for study in studies:
        label   = study.get("study_label", "연구")
        goal    = study.get("goal", "—")
        methods = study.get("methods", {})
        if not isinstance(methods, dict):
            methods = {"design": str(methods)} if methods else {}
        design  = methods.get("design",   "정보없음")
        sample  = methods.get("sample",   "정보없음")
        analysis= methods.get("analysis", "정보없음")
        strength= study.get("strength",  "—")
        weakness= study.get("weakness",  "—")
        scenario= study.get("scenario",  "")

        # 변수 항목 조합
        vars_d = study.get("variables", {})
        if not isinstance(vars_d, dict):
            vars_d = {}
        iv_str  = " / ".join(vars_d.get("IV",        [])) or "—"
        dv_str  = " / ".join(vars_d.get("DV",        [])) or "—"
        med_str = " / ".join(vars_d.get("Mediator",  [])) or "없음"
        mod_str = " / ".join(vars_d.get("Moderator", [])) or "없음"

        st.markdown(f"""
<div class="dd-study-card">
  <div class="dd-study-title">🔬 {label}</div>
</div>""", unsafe_allow_html=True)

        tab_analysis, tab_scenario = st.tabs(["📊 분석 결과", "🎬 실험 시나리오"])

        with tab_analysis:
            st.markdown(f"""
<table class="dd-table" style="margin-top:0;">
  <colgroup>
    <col style="width:15%"><col style="width:85%">
  </colgroup>
  <tbody>
    <tr>
      <th>Goal</th>
      <td>{goal}</td>
    </tr>
    <tr>
      <th>독립변수 (IV)</th>
      <td>{iv_str}</td>
    </tr>
    <tr>
      <th>종속변수 (DV)</th>
      <td>{dv_str}</td>
    </tr>
    <tr>
      <th>매개변수</th>
      <td>{med_str}</td>
    </tr>
    <tr>
      <th>조절변수</th>
      <td>{mod_str}</td>
    </tr>
    <tr>
      <th>Methods</th>
      <td>
        <b>실험 설계:</b> {design}<br>
        <b>표본:</b> {sample}<br>
        <b>분석 방법:</b> {analysis}
      </td>
    </tr>
    <tr>
      <th>강점</th>
      <td><span class="dd-sw-strength">▲ {strength}</span></td>
    </tr>
    <tr>
      <th>한계·보완점</th>
      <td><span class="dd-sw-weak">▼ {weakness}</span></td>
    </tr>
  </tbody>
</table>""", unsafe_allow_html=True)

        with tab_scenario:
            if scenario:
                st.markdown(f"""
<div style="background:#f8f5ff;border-left:4px solid #7c3aed;border-radius:6px;padding:18px 22px;font-size:0.9rem;line-height:1.8;color:#2d1b69;">
  <b style="font-size:0.85rem;letter-spacing:.05em;color:#7c3aed;text-transform:uppercase;">실험 절차 · 스토리</b>
  <div style="margin-top:10px;white-space:pre-line;">{scenario}</div>
</div>""", unsafe_allow_html=True)
            else:
                st.info("실험 시나리오 정보가 없습니다. 논문을 다시 분석하면 추출됩니다.")

    if overall_sum:
        st.markdown(f"""
<div class="dd-summary-card">
  <h3>📋 전체 핵심 요약</h3>
  <p style="font-size:0.9rem;line-height:1.75;color:#374151;margin:0;">{overall_sum}</p>
</div>""", unsafe_allow_html=True)

    if contribution:
        st.markdown(f"""
<div class="dd-contribution-card">
  <h3>💡 연구의 시사점 (Contribution)</h3>
  <p style="font-size:0.9rem;line-height:1.75;color:#374151;margin:0;">{contribution}</p>
</div>""", unsafe_allow_html=True)


def _render_rma(result: dict):
    """Research Model Analyzer 결과를 Streamlit 위젯으로 렌더링."""
    if "error" in result:
        st.error(f"분석 오류: {result['error']}")
        if "raw" in result:
            with st.expander("원본 응답 확인"):
                st.text(result["raw"])
        return

    overall = result.get("overall_score", "—")
    validity = result.get("validity", {})
    relationships = result.get("relationships", [])
    strengths = result.get("strengths", [])
    suggestions = result.get("suggestions", [])
    missing = result.get("missing_variables", [])

    # ① 종합 점수
    score_color = "#059669" if overall >= 7 else "#d97706" if overall >= 5 else "#dc2626"
    st.markdown(f"""
<div class="rma-section">
  <h3>종합 평가</h3>
  <span class="rma-score" style="background:{score_color};">{overall} / 10</span>
  <span style="margin-left:14px;font-size:0.9rem;color:#6b7280;">
    {'우수한 연구 모형입니다.' if overall >= 7 else '보완이 필요한 부분이 있습니다.' if overall >= 5 else '전반적인 수정이 필요합니다.'}
  </span>
</div>""", unsafe_allow_html=True)

    # ② 이론적 타당성
    v_score = validity.get("score", "—")
    v_summary = validity.get("summary", "")
    theories = validity.get("theories", [])

    def _cite_small(citations):
        """인용 목록을 작은 회색 텍스트로 렌더링."""
        items = [citations] if isinstance(citations, str) else (citations or [])
        items = [c for c in items if c and c.strip()]
        if not items:
            return ""
        cite_html = "".join(f'<div style="font-size:0.78rem;color:#6b7280;margin-top:3px;">📎 {c}</div>' for c in items)
        return cite_html

    if isinstance(theories, list) and theories and isinstance(theories[0], dict):
        theory_html = ""
        for t in theories:
            cite = _cite_small(t.get("citation", ""))
            theory_html += f"""
<div style="margin-bottom:10px;padding:8px 12px;background:#f8f9fb;border-radius:6px;border-left:3px solid #4f6ef7;">
  <span style="font-weight:700;font-size:0.88rem;color:#1a1f36;">{t.get('name','')}</span>
  <div style="font-size:0.85rem;color:#374151;margin-top:3px;">{t.get('description','')}</div>
  {cite}
</div>"""
        theories_block = theory_html
    else:
        tags = "".join(f'<span class="rma-tag">{t}</span>' for t in theories)
        theories_block = f'<div>{tags}</div>' if tags else ""

    st.markdown(f"""
<div class="rma-section">
  <h3>이론적 타당성 &nbsp;<span style="font-size:0.85rem;color:#6b7280;">({v_score}/10)</span></h3>
  <p style="font-size:0.9rem;color:#374151;line-height:1.65;margin-bottom:10px;">{v_summary}</p>
  {f'<div><strong style="font-size:0.8rem;color:#6b7280;">근거 이론</strong><br><br>{theories_block}</div>' if theories_block else ''}
</div>""", unsafe_allow_html=True)

    # ③ 변수 간 관계 분석
    if relationships:
        dir_color = {"정(+)": "#059669", "부(-)": "#dc2626", "불명확": "#6b7280"}
        strength_badge = {"강": "#1e40af", "중": "#d97706", "약": "#9ca3af"}
        rows_html = ""
        for r in relationships:
            d = r.get("direction", "불명확")
            s = r.get("strength", "중")
            cite_html = _cite_small(r.get("citations", []))
            rows_html += f"""
<div style="padding:12px 0;border-bottom:1px solid #f3f4f6;">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
    <span style="font-weight:700;font-size:0.92rem;color:#1a1f36;">{r.get('path','')}</span>
    <span style="color:{dir_color.get(d,'#6b7280')};font-weight:600;font-size:0.82rem;">{d}</span>
    <span style="background:{strength_badge.get(s,'#9ca3af')};color:#fff;border-radius:4px;
                 padding:1px 7px;font-size:0.75rem;font-weight:600;">{s}</span>
  </div>
  <div style="font-size:0.85rem;color:#374151;margin-bottom:4px;">{r.get('basis','')}</div>
  {cite_html}
</div>"""
        st.markdown(f'<div class="rma-section"><h3>변수 간 관계 분석</h3>{rows_html}</div>',
                    unsafe_allow_html=True)

    # ④ 강점 + 누락 변수
    col_l, col_r = st.columns(2)
    with col_l:
        if strengths:
            items_html = "".join(f'<div class="rma-item strength-item">{s}</div>' for s in strengths)
            st.markdown(f'<div class="rma-section"><h3>연구 모형 강점</h3>{items_html}</div>',
                        unsafe_allow_html=True)
    with col_r:
        if missing:
            tags_html = "".join(f'<span class="rma-tag" style="background:#fff3cd;color:#92400e;">{v}</span>'
                                for v in missing)
            st.markdown(f'<div class="rma-section"><h3>누락 가능 변수</h3>{tags_html}</div>',
                        unsafe_allow_html=True)

    # ⑤ 보완점 제안
    if suggestions:
        cat_color = {
            "변수 추가":    "#dbeafe",
            "측정 방법":    "#fce7f3",
            "표본":         "#d1fae5",
            "분석 방법":    "#fef3c7",
            "이론적 근거":  "#ede9fe",
        }
        sug_html = ""
        for s in suggestions:
            cat = s.get("category", "기타")
            bg  = cat_color.get(cat, "#f3f4f6")
            cite_html = _cite_small(s.get("citations", []))
            sug_html += f"""
<div style="padding:12px 0;border-bottom:1px solid #f3f4f6;">
  <span style="background:{bg};border-radius:4px;padding:2px 8px;
               font-size:0.75rem;font-weight:600;color:#374151;">{cat}</span>
  <div class="rma-item suggest-item" style="margin-top:6px;padding:0;border:none;">
    {s.get('detail','')}
  </div>
  {cite_html}
</div>"""
        st.markdown(f'<div class="rma-section"><h3>보완점 제안</h3>{sug_html}</div>',
                    unsafe_allow_html=True)

    # ⑥ References 목록
    references = result.get("references", [])
    if references:
        ref_items = "".join(
            f'<div style="font-size:0.83rem;color:#374151;line-height:1.7;margin-bottom:6px;">'
            f'{i}. {ref}</div>'
            for i, ref in enumerate(references, 1)
        )
        st.markdown(f"""
<div class="rma-section" style="background:#f8f9fb;">
  <h3>References</h3>
  {ref_items}
</div>""", unsafe_allow_html=True)


# ── 사이드바 ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 Research Assistant")
    st.markdown("---")

    # 페이지 네비게이션
    page = st.radio(
        "메뉴",
        ["📚 논문 검색", "🧩 연구 모형 분석", "📄 논문 정밀 분석"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### API 키 설정")
    st.caption("입력하지 않으면 .env 값을 사용합니다.")

    ss_key_input = st.text_input(
        "Semantic Scholar API Key",
        type="password",
        placeholder="선택 사항 — 없어도 검색 가능",
        help="키가 있으면 rate limit이 완화됩니다.",
    )
    gemini_key_input = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="요약·분석·연구모형 기능에 필요",
        help=f"현재 모델: {GeminiConfig.MODEL}",
    )

    if ss_key_input:
        os.environ["SEMANTIC_SCHOLAR_API_KEY"] = ss_key_input
    if gemini_key_input:
        os.environ["GEMINI_API_KEY"] = gemini_key_input

    if page == "📚 논문 검색":
        st.markdown("---")
        st.markdown("### 검색 필터")

        result_limit = st.slider("최대 결과 수", min_value=3, max_value=30, value=10)
        use_year_filter = st.checkbox("연도 범위 지정", value=False)
        year_start, year_end = 2015, 2026
        if use_year_filter:
            year_start, year_end = st.slider("출판 연도", 2000, 2026, (2020, 2026))
        open_access_only = st.checkbox("오픈 액세스만", value=False)

    st.markdown("---")
    st.caption(f"Powered by Semantic Scholar & Gemini ({GeminiConfig.MODEL})")


# ════════════════════════════════════════════════════════════════════════════
# 페이지 1 — 논문 검색
# ════════════════════════════════════════════════════════════════════════════
if page == "📚 논문 검색":
    st.markdown("# 📚 논문 검색 대시보드")
    st.markdown("Semantic Scholar에서 논문을 검색하고 Gemini로 초록을 요약합니다.")

    col_input, col_btn = st.columns([5, 1])
    with col_input:
        query = st.text_input("검색 키워드", placeholder="예: sports sponsorship consumer behavior",
                              label_visibility="collapsed")
    with col_btn:
        search_clicked = st.button("검색", type="primary", use_container_width=True)

    if search_clicked and query.strip():
        st.session_state.summaries       = {}
        st.session_state.summarizing     = {}
        st.session_state.analyses        = {}
        st.session_state.analysing       = {}
        st.session_state.scale_verified  = {}
        st.session_state.scale_verifying = {}
        with st.spinner("논문을 검색하는 중…"):
            year_range = (year_start, year_end) if use_year_filter else None
            papers, error = search_papers_safe(query, limit=result_limit,
                                               year_range=year_range,
                                               open_access_only=open_access_only)
        if error:
            st.error(f"검색 실패: {error}")
        else:
            st.session_state.papers     = papers
            st.session_state.last_query = query
    elif search_clicked:
        st.warning("검색어를 입력해 주세요.")

    papers: list[Paper] = st.session_state.papers

    if papers:
        # ── 필터 컨트롤 바 ───────────────────────────────────────────────────
        fc1, fc2, fc3, fc4 = st.columns([3, 2, 2, 2])
        with fc1:
            st.markdown(f"**{st.session_state.last_query}** 검색 결과 — {len(papers)}편")
        with fc2:
            kw_sort = st.toggle("척도 키워드 우선 정렬", value=True,
                                help="Likert·scale·measurement 등 포함 논문을 상단 노출")
        with fc3:
            verified_first = st.toggle("Scale Verified 우선", value=False,
                                       help="Gemini가 검증한 논문을 최상단에 표시")
        with fc4:
            verified_only = st.toggle("Scale Verified만 보기", value=False,
                                      help="검증된 논문만 표시")

        # 검증 완료 인덱스 집합
        sv = st.session_state.scale_verified
        verified_set = {idx for idx, r in sv.items() if r.get("verified")}

        # 정렬 적용 → (orig_index, paper) 쌍
        sorted_papers = _sort_papers(papers, kw_sort, verified_first, verified_set)

        # "Scale Verified만 보기" 필터
        if verified_only and verified_set:
            sorted_papers = [(idx, p) for idx, p in sorted_papers if idx in verified_set]
            if not sorted_papers:
                st.info("아직 검증된 논문이 없습니다. 각 논문의 **Scale 검증** 버튼을 눌러주세요.")

        st.markdown("---")
        tab_card, tab_table, tab_compare = st.tabs(["카드 보기", "표 보기", "📊 척도 비교"])

        # ── 카드 탭 ──────────────────────────────────────────────────────────
        with tab_card:
            for rank, (orig_i, paper) in enumerate(sorted_papers):
                author_str = ", ".join(paper.authors[:3])
                if len(paper.authors) > 3:
                    author_str += f" 외 {len(paper.authors)-3}명"
                year_str = str(paper.year) if paper.year else "연도 미상"

                # 척도 키워드 스코어
                kw_count, kw_found = _keyword_score(paper)

                # Scale Verified 상태
                sv_result   = st.session_state.scale_verified.get(orig_i, {})
                is_verified = sv_result.get("verified", False)
                sv_conf     = sv_result.get("confidence", "")

                # 배지 HTML 조립
                pdf_badge = '<span class="badge-pdf">PDF</span>' if paper.pdf_url else ""
                sv_badge  = '<span class="badge-scale-verified">✔ Scale Verified</span>' if is_verified else ""
                kw_badge  = f'<span class="badge-kw-count">{kw_count} keywords</span>' if kw_count else ""
                kw_tags   = "".join(f'<span class="badge-kw">{kw}</span>' for kw in kw_found[:6])

                abstract = paper.abstract or "초록 정보가 없습니다."
                preview  = (abstract[:300] + "…") if len(abstract) > 300 else abstract
                card_cls = "paper-card paper-card-verified" if is_verified else "paper-card"

                st.markdown(f"""
<div class="{card_cls}">
  <div class="paper-title">
    {rank+1}. {paper.title}{pdf_badge}{sv_badge}{kw_badge}
  </div>
  <div class="paper-meta">
    {author_str or "저자 정보 없음"} &nbsp;·&nbsp; {year_str}
    {f'&nbsp;·&nbsp; DOI: {paper.doi}' if paper.doi else ''}
  </div>
  {f'<div style="margin-bottom:6px;">{kw_tags}</div>' if kw_tags else ''}
  <div class="paper-abstract">{preview}</div>
</div>""", unsafe_allow_html=True)

                # Scale Verified 결과 요약
                if sv_result and not sv_result.get("error"):
                    conf_color = {"high": "#059669", "medium": "#d97706", "low": "#9ca3af"}.get(sv_conf, "#6b7280")
                    scales_str = ", ".join(sv_result.get("scales", [])) or "명시적 척도명 없음"
                    sv_icon = "✔" if is_verified else "✘"
                    sv_bg   = "#f0fdf4" if is_verified else "#fff7ed"
                    sv_bd   = "#059669" if is_verified else "#f59e0b"
                    st.markdown(f"""
<div style="background:{sv_bg};border-left:3px solid {sv_bd};border-radius:6px;
            padding:10px 14px;margin-top:6px;font-size:0.83rem;">
  <b style="color:{sv_bd};">{sv_icon} Scale Verified</b>
  <span style="color:{conf_color};margin-left:8px;font-size:0.75rem;">신뢰도: {sv_conf}</span><br>
  <span style="color:#374151;">{sv_result.get('reason','')}</span><br>
  <span style="color:#6b7280;font-size:0.78rem;">척도: {scales_str}</span>
</div>""", unsafe_allow_html=True)

                # 링크 + 버튼 행 (4열)
                link_col, sum_col, ana_col, sv_col = st.columns([3, 2, 2, 2])
                with link_col:
                    links = []
                    if paper.url:     links.append(f"[Semantic Scholar]({paper.url})")
                    if paper.pdf_url: links.append(f"[PDF 다운로드]({paper.pdf_url})")
                    if links: st.markdown("  |  ".join(links))

                with sum_col:
                    sum_label = "요약 중…" if st.session_state.summarizing.get(orig_i) else "✦ 초록 요약"
                    summarize_clicked = st.button(sum_label, key=f"summarize_{orig_i}",
                                                   disabled=bool(st.session_state.summarizing.get(orig_i)),
                                                   use_container_width=True)
                with ana_col:
                    ana_label = "분석 중…" if st.session_state.analysing.get(orig_i) else "📊 변수/척도"
                    analyse_clicked = st.button(ana_label, key=f"analyse_{orig_i}",
                                                 disabled=bool(st.session_state.analysing.get(orig_i)),
                                                 use_container_width=True)
                with sv_col:
                    if st.session_state.scale_verifying.get(orig_i):
                        sv_btn_label = "검증 중…"
                    elif is_verified:
                        sv_btn_label = "✔ 재검증"
                    else:
                        sv_btn_label = "🔎 Scale 검증"
                    sv_clicked = st.button(sv_btn_label, key=f"sv_{orig_i}",
                                           disabled=bool(st.session_state.scale_verifying.get(orig_i)),
                                           use_container_width=True)

                if orig_i in st.session_state.summaries:
                    st.markdown(
                        f'<div class="summary-box">📝 <b>AI 요약 (Gemini)</b><br>'
                        f'{st.session_state.summaries[orig_i]}</div>',
                        unsafe_allow_html=True)

                if orig_i in st.session_state.analyses:
                    st.markdown(_render_analysis(st.session_state.analyses[orig_i]),
                                unsafe_allow_html=True)

                api_key = os.getenv("GEMINI_API_KEY", "")
                no_key  = not _check_gemini_key(api_key)
                no_abs  = not paper.abstract

                if summarize_clicked:
                    if no_abs:   st.warning("초록 정보가 없습니다.")
                    elif no_key: st.error("사이드바에 Gemini API 키를 입력해 주세요.")
                    else:
                        st.session_state.summarizing[orig_i] = True
                        with st.spinner("Gemini가 초록을 요약하는 중…"):
                            st.session_state.summaries[orig_i] = _summarize_abstract(
                                paper.title, paper.abstract, api_key)
                        st.session_state.summarizing[orig_i] = False
                        st.rerun()

                if analyse_clicked:
                    if no_abs:   st.warning("초록 정보가 없습니다.")
                    elif no_key: st.error("사이드바에 Gemini API 키를 입력해 주세요.")
                    else:
                        st.session_state.analysing[orig_i] = True
                        with st.spinner("Gemini가 변수와 척도를 추출하는 중…"):
                            st.session_state.analyses[orig_i] = _extract_variables_and_scales(
                                paper.title, paper.abstract, api_key)
                        st.session_state.analysing[orig_i] = False
                        st.rerun()

                if sv_clicked:
                    if no_abs:   st.warning("초록 정보가 없습니다.")
                    elif no_key: st.error("사이드바에 Gemini API 키를 입력해 주세요.")
                    else:
                        st.session_state.scale_verifying[orig_i] = True
                        with st.spinner("Gemini가 척도 사용 여부를 검증하는 중…"):
                            st.session_state.scale_verified[orig_i] = _verify_scale(
                                paper.title, paper.abstract, api_key)
                        st.session_state.scale_verifying[orig_i] = False
                        st.rerun()

                st.markdown("")

        # ── 표 탭 ────────────────────────────────────────────────────────────
        with tab_table:
            import pandas as pd
            rows = [{
                "제목":       p.title,
                "저자":       ", ".join(p.authors[:2]) + (" 외" if len(p.authors) > 2 else ""),
                "연도":       p.year or "미상",
                "초록 미리보기": (p.abstract[:120] + "…") if p.abstract else "없음",
                "PDF":        "✓" if p.pdf_url else "—",
                "링크":       p.url,
            } for p in papers]
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True,
                         column_config={"링크": st.column_config.LinkColumn("링크"),
                                        "연도": st.column_config.NumberColumn("연도", format="%d")})
            csv = df.drop(columns=["링크"]).to_csv(index=False, encoding="utf-8-sig")
            st.download_button("CSV 다운로드", csv,
                               file_name=f"papers_{st.session_state.last_query[:20].replace(' ','_')}.csv",
                               mime="text/csv")

        # ── 척도 비교 탭 ──────────────────────────────────────────────────────
        with tab_compare:
            import pandas as pd
            analyses_data: dict = st.session_state.analyses
            if not analyses_data:
                st.info("카드 보기 탭에서 **📊 변수/척도 분석** 버튼을 눌러 데이터를 수집하세요.")
            else:
                rows_compare = []
                for idx, result in analyses_data.items():
                    if "error" in result or idx >= len(papers): continue
                    p = papers[idx]
                    label = f"{p.year or '?'} | {p.title[:45]}{'…' if len(p.title)>45 else ''}"
                    for v in result.get("variables", []):
                        rows_compare.append({
                            "논문": label,
                            "변수 유형": v.get("type","기타"),
                            "변수명(한)": v.get("name_ko",""),
                            "변수명(영)": v.get("name_en",""),
                            "척도/출처":  v.get("scale_name","정보없음"),
                            "문항 수":   v.get("items","정보없음"),
                            "측정 방식": v.get("measurement","정보없음"),
                        })
                if not rows_compare:
                    st.warning("추출된 변수 정보가 없습니다.")
                else:
                    df_cmp = pd.DataFrame(rows_compare)
                    all_types = sorted(df_cmp["변수 유형"].unique().tolist())
                    selected = st.multiselect("변수 유형 필터", all_types, default=all_types)
                    st.dataframe(df_cmp[df_cmp["변수 유형"].isin(selected)],
                                 use_container_width=True, hide_index=True)
                    st.markdown("##### 자주 등장한 변수")
                    freq = (df_cmp.groupby(["변수명(한)","변수 유형"]).size()
                            .reset_index(name="등장 횟수")
                            .sort_values("등장 횟수", ascending=False).head(15))
                    st.dataframe(freq, use_container_width=True, hide_index=True)
                    st.download_button("척도 비교표 CSV",
                                       df_cmp.to_csv(index=False, encoding="utf-8-sig"),
                                       file_name=f"scales_{st.session_state.last_query[:20].replace(' ','_')}.csv",
                                       mime="text/csv")

    elif st.session_state.last_query:
        st.info("검색 결과가 없습니다.")
    else:
        st.markdown("""
<div style="text-align:center;padding:60px 0;color:#9ca3af;">
  <div style="font-size:3rem;">🔍</div>
  <div style="margin-top:12px;font-size:1rem;">위 검색창에 키워드를 입력하면 논문 목록이 표시됩니다.</div>
  <div style="font-size:0.85rem;margin-top:6px;">영문 키워드를 사용하면 더 많은 결과를 얻을 수 있습니다.</div>
</div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# 페이지 3 — 논문 정밀 분석 (Full-text Deep Dive)
# ════════════════════════════════════════════════════════════════════════════
elif page == "📄 논문 정밀 분석":
    st.markdown("# 📄 논문 정밀 분석 (Full-text Deep Dive)")
    st.markdown("PDF를 업로드하면 본문 전체를 읽고 연구별 목적·변수·방법론·강약점을 정밀 분석합니다.")
    st.markdown("---")

    up_col, info_col = st.columns([3, 1])

    with up_col:
        pdf_file = st.file_uploader(
            "논문 PDF 업로드",
            type=["pdf"],
            help="PyMuPDF로 전문을 추출합니다. 최대 ~60,000자까지 분석합니다.",
        )
        if pdf_file:
            st.success(f"파일 로드됨: **{pdf_file.name}** ({pdf_file.size / 1024:.1f} KB)")

        dd_clicked = st.button(
            "🔬 전문 정밀 분석 시작",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.dd_running or pdf_file is None,
        )

    with info_col:
        st.markdown("""
**분석 항목 (Study별)**

| 항목 | 설명 |
|---|---|
| Goal | 연구 목적 |
| IV / DV | 독립·종속변수 |
| Mediator | 매개변수 |
| Moderator | 조절변수 |
| Methods | 설계·표본·분석법 |
| 강점 | 방법론적 장점 |
| 한계 | 비판적 보완점 |

---
**+ 전체 요약 & 시사점**
""")

    if dd_clicked:
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not _check_gemini_key(api_key):
            st.error("사이드바에 Gemini API 키를 입력하거나 .env 파일에 GEMINI_API_KEY를 설정해 주세요.")
        else:
            st.session_state.dd_running = True
            st.session_state.dd_result  = None
            with st.spinner("PDF를 Gemini File API에 업로드하는 중…"):
                gemini_file = _upload_pdf_to_gemini(pdf_file)
            with st.spinner("Gemini가 논문 전체(그림·도표 포함)를 정밀 분석하는 중… (1~3분 소요될 수 있습니다)"):
                result = _analyze_pdf_native(gemini_file, api_key)
            st.session_state.dd_result  = result
            st.session_state.dd_running = False
            st.rerun()

    if st.session_state.dd_result:
        st.markdown("---")
        _render_deep_dive(st.session_state.dd_result)

        # MD 다운로드
        st.download_button(
            "📥 분석 결과 MD 다운로드",
            data=_deep_dive_to_md(st.session_state.dd_result),
            file_name="deep_dive_analysis.md",
            mime="text/markdown",
        )


# ════════════════════════════════════════════════════════════════════════════
# 페이지 2 — 연구 모형 분석기 (Research Model Analyzer)
# ════════════════════════════════════════════════════════════════════════════
else:
    st.markdown("# 🧩 Research Model Analyzer")
    st.markdown("연구 모형을 텍스트 또는 이미지로 입력하면 Gemini가 이론적 타당성, 변수 관계, 보완점을 분석합니다.")
    st.markdown("---")

    input_col, guide_col = st.columns([3, 1])

    with input_col:
        model_text = st.text_area(
            "연구 모형 설명 (텍스트)",
            placeholder=(
                "예시:\n"
                "독립변수: 스포츠 스폰서십 적합성, 브랜드 친숙도\n"
                "매개변수: 브랜드 태도\n"
                "종속변수: 구매 의도\n"
                "조절변수: 소비자 관여도\n\n"
                "가설: 스폰서십 적합성은 브랜드 태도를 매개로 구매 의도에 정(+)의 영향을 미친다."
            ),
            height=200,
        )
        model_image = st.file_uploader(
            "연구 모형 이미지 (선택 — JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            help="텍스트와 이미지를 함께 업로드하면 더 정확한 분석이 가능합니다.",
        )
        if model_image:
            st.image(model_image, caption="업로드된 연구 모형", use_container_width=True)

        analyze_clicked = st.button(
            "🔍 연구 모형 분석 시작",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.rma_running,
        )

    with guide_col:
        st.markdown("""
**분석 항목**

1. **종합 점수** (1~10)
2. **이론적 타당성**
   - 근거 이론 확인
   - 변수 설정 적절성
3. **변수 간 관계 분석**
   - 경로별 방향성
   - 관계 강도 평가
4. **연구 모형 강점**
5. **누락 가능 변수**
6. **보완점 제안**
   - 변수 추가/교체
   - 측정 방법 개선
   - 분석 방법 제안
""")

    # 분석 실행
    if analyze_clicked:
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not _check_gemini_key(api_key):
            st.error("사이드바에 Gemini API 키를 입력하거나 .env 파일에 GEMINI_API_KEY를 설정해 주세요.")
        elif not model_text.strip() and not model_image:
            st.warning("텍스트 설명을 입력하거나 이미지를 업로드해 주세요.")
        else:
            st.session_state.rma_running = True
            st.session_state.rma_result  = None

            pil_image = None
            if model_image:
                from PIL import Image
                pil_image = Image.open(model_image)

            with st.spinner("① 연구 모형에서 핵심 개념·이론 추출 중…"):
                queries = _extract_model_concepts(model_text, api_key, image=pil_image)
            if queries:
                with st.spinner(f"② Semantic Scholar에서 선행연구 검색 중… ({len(queries)}개 쿼리)"):
                    ref_db = _build_ref_db(queries)
            else:
                ref_db = ""
            with st.spinner("③ Gemini가 실제 선행연구 기반으로 연구 모형을 분석하는 중…"):
                result = _analyze_research_model(model_text, api_key, image=pil_image, ref_db=ref_db)

            st.session_state.rma_result  = result
            st.session_state.rma_running = False
            st.rerun()

    # 분석 결과 표시
    if st.session_state.rma_result:
        st.markdown("---")
        st.markdown("## 분석 결과")
        _render_rma(st.session_state.rma_result)

        # 결과 JSON 다운로드
        st.download_button(
            "분석 결과 JSON 다운로드",
            data=json.dumps(st.session_state.rma_result, ensure_ascii=False, indent=2),
            file_name="research_model_analysis.json",
            mime="application/json",
        )
