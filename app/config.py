"""配置加载。

优先级:真实环境变量 > .env 文件 > 内置默认值。

为什么要分层?因为 .env 文件在某些环境下可能被沙箱保护(防止误泄露密钥),
而真实环境变量永远可写。分层之后,既能正常用 .env,也能用环境变量临时覆盖。

安全提醒:API Key 永远不要提交到 Git,.env 已在 .gitignore 里。
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / ".index"))


def _get(key: str, default: str = "") -> str:
    """读取配置项,自动去除首尾空白和引号。"""
    val = os.getenv(key, default)
    return val.strip().strip('"').strip("'")


def _get_int(key: str, default: int) -> int:
    try:
        return int(_get(key, str(default)))
    except ValueError:
        return default


def _get_float(key: str, default: float) -> float:
    try:
        return float(_get(key, str(default)))
    except ValueError:
        return default


def _get_bool(key: str, default: bool) -> bool:
    val = _get(key, str(default)).lower()
    return val in {"true", "1", "yes", "on"}


class Settings:
    """集中管理配置,避免魔法数字散落各处。"""

    def __init__(self) -> None:
        # ---- LLM ----
        self.llm_api_key = _get("LLM_API_KEY")
        self.llm_base_url = _get("LLM_BASE_URL", "https://api.deepseek.com/v1")
        self.llm_model = _get("LLM_MODEL", "deepseek-v4-flash")
        # 思考模式:auto 用服务端默认(DeepSeek V4 默认开),disabled 关闭推理链。
        # 关掉能省 40%~70% 输出 token,但对"需要多步推理"的题会掉效果 ——
        # 具体差多少由 eval/run_model_compare.py 量化,不靠猜。
        self.llm_thinking = _get("LLM_THINKING", "auto").lower()

        # ---- Embedding ----
        self.embedding_api_key = _get("EMBEDDING_API_KEY")
        self.embedding_base_url = _get("EMBEDDING_BASE_URL", self.llm_base_url)
        self.embedding_model = _get("EMBEDDING_MODEL", "BAAI/bge-m3")
        # 向量化后端:
        #   api      = 调用远程 embedding 接口
        #   local_st = 本地 sentence-transformers 加载 BAAI/bge-m3(真实语义,离线可用)
        #   local    = 本地哈希向量(无语义,仅用于跑通链路)
        self.embedding_backend = _get("EMBEDDING_BACKEND", "local_st").lower()

        # ---- 检索参数 ----
        self.chunk_size = _get_int("CHUNK_SIZE", 600)
        self.chunk_overlap = _get_int("CHUNK_OVERLAP", 80)
        self.top_k = _get_int("TOP_K", 5)
        self.fetch_k = _get_int("FETCH_K", 20)
        self.rrf_k = _get_int("RRF_K", 60)
        # 向量计算后端:auto 有 numpy 就用矩阵乘法,没有就退回纯 Python 循环;
        # python 强制走纯 Python(压测对照用,不是为了生产);
        # 索引文件格式与序列化方式不受它影响 —— numpy 只参与计算,不进存储。
        self.vector_backend = _get("VECTOR_BACKEND", "auto").lower()

        # ---- 置信度闸门 ----
        # RRF 得分阈值(只保序不保绝对值,单独用区分度低,主要作参考)
        self.confidence_threshold = _get_float("CONFIDENCE_THRESHOLD", 0.015)
        # 关键词覆盖率阈值 —— 拒答闸门信号之一
        self.coverage_threshold = _get_float("COVERAGE_THRESHOLD", 0.35)
        # BM25 相关性阈值 —— 拒答闸门信号之二
        # 区分"词出现了"和"词是文档的主题",避免库外问题因字面沾边被误放行
        self.relevance_threshold = _get_float("RELEVANCE_THRESHOLD", 0.50)
        # 按检索模式分别标定的阈值(标定结果,见 eval/per_mode_thresholds.json)
        # 为什么要分模式:不同检索策略的召回行为不同 —— hybrid 会融合两路,
        # 召回更全但也更容易带进语义沾边的片段,所以它需要更严的 relevance 闸门;
        # bm25 精确匹配强,召回的基本都真相关,coverage 闸门可以松一些。
        # 分模式标定后,三档的幻觉率都从 50% 降到 0%。
        self.per_mode_thresholds = {
            "vector": {
                "coverage": _get_float("THRESHOLD_VECTOR_COVERAGE", 0.40),
                "relevance": _get_float("THRESHOLD_VECTOR_RELEVANCE", 0.50),
            },
            "bm25": {
                "coverage": _get_float("THRESHOLD_BM25_COVERAGE", 0.50),
                "relevance": _get_float("THRESHOLD_BM25_RELEVANCE", 0.45),
            },
            "hybrid": {
                "coverage": _get_float("THRESHOLD_HYBRID_COVERAGE", 0.50),
                "relevance": _get_float("THRESHOLD_HYBRID_RELEVANCE", 0.40),
            },
        }
        # 是否强制要求答案带有效引用(无引用即判定为幻觉)
        self.require_citation = _get_bool("REQUIRE_CITATION", True)

    def thresholds_for(self, mode: str) -> tuple[float, float]:
        """取指定检索模式对应的阈值。未配置时回退到全局阈值。"""
        cfg = self.per_mode_thresholds.get(mode)
        if not cfg:
            return self.coverage_threshold, self.relevance_threshold
        return cfg["coverage"], cfg["relevance"]

    @property
    def has_real_llm(self) -> bool:
        """是否配置了可用的 LLM Key。未配置时走降级模式。"""
        return bool(self.llm_api_key) and not self.llm_api_key.startswith("sk-your-key")

    def describe(self) -> dict:
        """输出当前配置概览(不含密钥),用于 /health 接口和调试。"""
        return {
            "llm_model": self.llm_model,
            "llm_base_url": self.llm_base_url,
            "has_llm_key": self.has_real_llm,
            "embedding_backend": self.embedding_backend,
            "embedding_model": self.embedding_model,
            "confidence_threshold": self.confidence_threshold,
            "coverage_threshold": self.coverage_threshold,
            "require_citation": self.require_citation,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> Settings:
    """清缓存后重新读取(改了环境变量后调用)。"""
    get_settings.cache_clear()
    return get_settings()
