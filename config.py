"""
config.py — 환경변수 및 API 키 중앙 관리
모든 모듈은 이 파일에서 설정값을 가져옵니다.
"""

import os
from dotenv import load_dotenv

# .env 파일 로드 (프로젝트 루트 기준)
load_dotenv()


def _require(key: str) -> str:
    """필수 환경변수가 없으면 명확한 에러를 발생시킵니다."""
    value = os.getenv(key)
    if not value or value.startswith("your_"):
        raise EnvironmentError(
            f"[config] 환경변수 '{key}'가 설정되지 않았습니다. "
            f".env 파일에 실제 값을 입력하세요."
        )
    return value


# ── API 키 ────────────────────────────────────────────
class APIKeys:
    @staticmethod
    def anthropic() -> str:
        return _require("ANTHROPIC_API_KEY")

    @staticmethod
    def openai() -> str:
        return _require("OPENAI_API_KEY")

    @staticmethod
    def semantic_scholar() -> str | None:
        """선택적 키 — 없으면 None 반환 (익명 호출로 폴백)."""
        value = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
        return value if value else None

    @staticmethod
    def gemini() -> str:
        return _require("GEMINI_API_KEY")


# ── Gemini 설정 ───────────────────────────────────────
class GeminiConfig:
    MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    RMA_MODEL: str = "gemini-2.5-pro"   # 연구 모형 분석 전용


# ── 앱 설정 ───────────────────────────────────────────
class AppConfig:
    ENV: str = os.getenv("APP_ENV", "development")
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
    IS_DEV: bool = ENV == "development"


# ── 편의 함수 ─────────────────────────────────────────
def get_api_key(provider: str) -> str:
    """
    provider: 'anthropic' | 'openai' | 'gemini'
    Streamlit 앱에서 st.secrets 대신 이 함수를 사용하세요.
    """
    provider = provider.lower()
    if provider == "anthropic":
        return APIKeys.anthropic()
    elif provider == "openai":
        return APIKeys.openai()
    elif provider == "gemini":
        return APIKeys.gemini()
    else:
        raise ValueError(f"지원하지 않는 provider: '{provider}'")


# ── 직접 실행 시 설정 확인 ────────────────────────────
if __name__ == "__main__":
    print(f"APP_ENV : {AppConfig.ENV}")
    print(f"DEBUG   : {AppConfig.DEBUG}")
    for name, fn in [("ANTHROPIC_API_KEY", APIKeys.anthropic),
                     ("GEMINI_API_KEY",    APIKeys.gemini)]:
        try:
            key = fn()
            print(f"{name} : {key[:8]}{'*' * (len(key) - 8)}")
        except EnvironmentError as e:
            print(e)
