"""向量化。

三种后端:
- api:   调用远程 embedding 接口(硅基流动 / 阿里百炼 / OpenAI / Ollama 都行)
- local_st: 本地 sentence-transformers 加载 BAAI/bge-m3,真实语义向量,零 API 成本
- local: 本地哈希向量,零成本零依赖,用于开发期跑通全链路

为什么要有多个后端?
1. 开发时不用等 API Key,链路能立刻跑通
2. DeepSeek 官方没有 embedding 接口,只用一个账号时需要 local_st 补齐向量能力
3. local_st 离线可用 —— 面试现场没网也能完整演示
4. 三档后端天然构成一组对照实验:哈希向量(无语义) vs 本地 BGE-M3(真语义) vs 远程 API
   —— 能说清"向量质量如何影响混合检索的融合结果"
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import re
from pathlib import Path

import httpx

from .config import get_settings

LOCAL_DIM = 512
BGE_M3_DIM = 1024

# local_st 后端的模型单例,避免每次调用都重新加载(加载一次要几秒)
_st_model = None
_st_lock = asyncio.Lock()

# 查询向量缓存:评测时同一个问题会被三种检索模式各问一次,缓存能省重复计算
_query_cache: dict[str, list[float]] = {}
_QUERY_CACHE_SIZE = 256
# 上一次缓存建立时使用的后端与模型,用于检测配置变更并清空缓存
_cache_signature: tuple[str, str] = ("", "")


def _current_signature() -> tuple[str, str]:
    """当前向量后端 + 模型的标识。

    为什么要这个:查询向量缓存的 key 如果只有文本,那么换了 embedding 后端或模型后,
    同一个问题仍会命中旧后端算出的向量 —— 而此时索引已按新后端重建,
    两边维度都可能不一致,检索结果直接错乱,且极难排查。
    把后端和模型纳入签名,配置一变就清空缓存。
    """
    settings = get_settings()
    return (settings.embedding_backend, settings.embedding_model)


def clear_query_cache() -> None:
    """清空查询向量缓存。

    场景:
    - embedding 后端或模型变更
    - 强制重建索引后(索引向量已变,旧查询向量不再匹配)
    """
    global _cache_signature
    _query_cache.clear()
    _cache_signature = _current_signature()


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """批量向量化。按 EMBEDDING_BACKEND 分派到不同后端。"""
    if not texts:
        return []
    settings = get_settings()
    backend = settings.embedding_backend

    if backend == "local":
        return [_local_embedding(t) for t in texts]
    if backend == "local_st":
        return await _local_st_embedding(texts)
    return await _api_embedding(texts)


async def embed_query(text: str) -> list[float]:
    """单条查询向量化。

    带一层 LRU 缓存:评测时会重复问相同的问题(三种检索模式各跑一遍),
    缓存能省掉重复的 embedding 计算 —— 对本地 BGE-M3 后端尤其明显,
    因为本地推理是 CPU 密集的。

    ⚠️ 缓存 key 必须包含后端与模型标识。若只用文本作 key,切换
    EMBEDDING_BACKEND / EMBEDDING_MODEL 后,同一个问题会命中旧后端的向量,
    而索引已按新后端重建 —— 维度不一致时检索直接错乱。
    """
    global _cache_signature

    signature = _current_signature()
    if signature != _cache_signature:
        # 后端或模型变了,旧向量全部作废
        _query_cache.clear()
        _cache_signature = signature

    key = text.strip()
    if key in _query_cache:
        return _query_cache[key]

    vectors = await embed_texts([text])
    result = vectors[0] if vectors else []

    if len(_query_cache) >= _QUERY_CACHE_SIZE:
        # 简单的先进先出淘汰,评测场景足够
        _query_cache.pop(next(iter(_query_cache)))
    _query_cache[key] = result
    return result


async def _local_st_embedding(texts: list[str]) -> list[list[float]]:
    """本地 sentence-transformers + BGE-M3。

    为什么这个后端存在:
    - DeepSeek 官方不提供 embedding 接口,只用一家账号时向量能力缺位
    - BGE-M3 是 1024 维,与线上硅基流动的 BAAI/bge-m3 完全同款,效果可比
    - 模型只下载一次,之后完全离线,不需要任何 Key 和网络

    注意:首次调用会下载模型(约 2.2GB),国内建议用 ModelScope 镜像。
    模型推理是 CPU 密集的同步操作,所以丢到线程池里执行,避免阻塞事件循环。
    """
    global _st_model

    async with _st_lock:
        if _st_model is None:
            _st_model = await asyncio.to_thread(_load_st_model)

    # encode 是同步的 CPU 密集操作,放线程池避免阻塞事件循环
    vectors = await asyncio.to_thread(_st_encode, texts)
    return vectors


def _load_st_model():
    """加载 BGE-M3 模型。

    优先顺序:
    1. 项目内 models/bge-m3 目录(手动下载或已解压的权重)
    2. ModelScope 缓存目录(国内镜像,速度快)
    3. HuggingFace(国内较慢)

    注意 ModelScope 的 snapshot_download 返回的是「缓存根目录下的模型子目录」,
    直接用 cache_dir 参数会把模型放在 cache_dir/models/BAAI--bge-m3/ 下,多套一层。
    这里把 cache_dir 指向 models 目录后,再把实际模型目录软链/复制到 models/bge-m3,
    保证「项目内 models/bge-m3」这个约定稳定成立。
    """
    from .config import ROOT

    models_root = ROOT / "models"
    local_path = models_root / "bge-m3"

    if local_path.exists() and any(local_path.iterdir()):
        print(f"[embeddings] 从本地目录加载 BGE-M3:{local_path}")
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(str(local_path), device="cpu")

    # 国内网络优先用 ModelScope 镜像
    try:
        from modelscope import snapshot_download

        print("[embeddings] 首次运行,正在从 ModelScope 下载 BGE-M3(约 2.2GB)...")
        path = snapshot_download("BAAI/bge-m3", cache_dir=str(models_root))
        from sentence_transformers import SentenceTransformer

        # 统一成 models/bge-m3 目录结构
        if Path(path).resolve() != local_path.resolve():
            models_root.mkdir(parents=True, exist_ok=True)
            if not local_path.exists():
                try:
                    local_path.symlink_to(Path(path), target_is_directory=True)
                except OSError:
                    import shutil

                    shutil.copytree(path, local_path, dirs_exist_ok=True)
        return SentenceTransformer(str(local_path), device="cpu")
    except ImportError:
        pass

    print("[embeddings] 正在从 HuggingFace 下载 BGE-M3(约 2.2GB)...")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("BAAI/bge-m3", device="cpu")


def _st_encode(texts: list[str]) -> list[list[float]]:
    """用 BGE-M3 编码。

    normalize_embeddings=True 直接输出单位向量,这样点积就等价于余弦相似度,
    不需要再手动归一化。
    """
    embeddings = _st_model.encode(
        texts,
        batch_size=8,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [list(map(float, v)) for v in embeddings]


async def _api_embedding(texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    if not settings.embedding_api_key:
        raise RuntimeError(
            "未配置 EMBEDDING_API_KEY。请在 .env 中设置,或把 EMBEDDING_BACKEND 设为 local"
        )

    url = settings.embedding_base_url.rstrip("/") + "/embeddings"
    headers = {
        "Authorization": f"Bearer {settings.embedding_api_key}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        # 分批请求,避免单次 payload 过大
        batch_size = 16
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = await client.post(
                url,
                headers=headers,
                json={"model": settings.embedding_model, "input": batch},
            )
            resp.raise_for_status()
            data = resp.json()
            # 兼容不同服务商的返回顺序,统一按 index 排序
            items = sorted(data["data"], key=lambda x: x.get("index", 0))
            all_vectors.extend([it["embedding"] for it in items])

    # 维度一致性检查 —— 不同模型的维度不同(bge-m3 是 1024,bge-large 是 1024,
    # text-embedding-v3 是 1024/768/512),混用会导致相似度计算全错。
    # 这里做一次校验,让问题在索引构建阶段就暴露,而不是等到检索效果莫名变差。
    if all_vectors:
        dims = {len(v) for v in all_vectors}
        if len(dims) > 1:
            raise ValueError(f"返回的向量维度不一致:{dims},请检查 EMBEDDING_MODEL 配置")

        # L2 归一化:入库前统一归一化,查询时也归一化,点积才等价于余弦相似度。
        # 不归一化的话,长文本会因为累加更多 token 而天然得分更高,污染排序。
        all_vectors = [_normalize(v) for v in all_vectors]

    return all_vectors


def _normalize(vec: list[float]) -> list[float]:
    """L2 归一化。"""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        return [v / norm for v in vec]
    return vec


def _local_embedding(text: str) -> list[float]:
    """本地哈希向量:字符 n-gram → 固定维度向量。

    这是"假"的语义向量 —— 它只能捕捉字面重叠,不能理解同义。
    但它足以跑通检索链路,也是评测对照组的天然素材。

    ⚠️ 关键实现细节:必须用 L2 归一化 + 稠密化。
    早期版本用"每个 token 落到一个随机维度"的稀疏哈希,结果查询向量和文档向量
    的重叠维度极少,余弦相似度几乎恒为 0,向量检索等于失效(实测排查出来的 bug)。
    现在的做法:每个 token 的哈希同时决定"维度位置"和"符号",
    并对高频 token 做多次哈希以增加密度,保证任意两个有字面重叠的文本
    都能产生非零相似度。
    """
    vec = [0.0] * LOCAL_DIM
    tokens = _tokenize(text)
    if not tokens:
        return vec

    for token in tokens:
        # 每个 token 哈希 3 次,提升维度密度
        for i in range(3):
            h = hashlib.md5(f"{token}#{i}".encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "big") % LOCAL_DIM
            sign = 1.0 if h[4] % 2 == 0 else -1.0
            vec[idx] += sign

    # L2 归一化 —— 不做归一化的话长文本会因为累加更多 token 而天然得分更高
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _tokenize(text: str) -> list[str]:
    """中文按字 + 英文数字按词 + 中文二元组。

    英文术语保持完整(含连字符),与 retrieval.tokenize 保持一致 ——
    两处分词不一致会导致覆盖率信号和检索信号对不上。
    """
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text)
    chinese = re.findall(r"[一-鿿]", text)
    tokens.extend(chinese)
    tokens.extend(a + b for a, b in zip(chinese, chinese[1:]))
    return tokens


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """余弦相似度。向量已归一化时,点积即余弦。"""
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))
