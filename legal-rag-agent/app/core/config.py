"""
全局配置管理。

三份配置文件的分工：
  .env      → 密钥、连接地址（随部署环境变化，不入 Git）
  config/app.yaml → 业务逻辑（prompt模板、检索策略、ES映射），可热更新
  config.py → 代码常量 + 加载器，把上面两份文件的内容变成类型安全的 Python 对象
"""

from __future__ import annotations

import yaml
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


# ---------------------------------------------------------------------------
# 嵌套配置类（按服务分组）
# ---------------------------------------------------------------------------

class AppConfig(BaseSettings):
    """应用基础配置。"""
    name: str = "legal-rag-agent"
    version: str = "0.1.0"
    debug: bool = False
    environment: str = "development"  # development | staging | production
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    cors_origins: list[str] = Field(default=["http://localhost:3000"])


class ESConfig(BaseSettings):
    """Elasticsearch 连接配置。"""
    host: str = "localhost"
    port: int = 9200
    username: str = "elastic"
    password: str = ""
    index_name: str = "legal_knowledge_v1"
    # 是否验证 SSL 证书（生产环境应为 true）
    verify_certs: bool = False

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class PostgresConfig(BaseSettings):
    """PostgreSQL + pgvector 连接配置。"""
    host: str = "localhost"
    port: int = 5432
    database: str = "legal_rag"
    username: str = "postgres"
    password: str = ""
    pool_min_size: int = 5
    pool_max_size: int = 20

    @property
    def dsn(self) -> str:
        """asyncpg 连接字符串。"""
        return (
            f"postgresql://{self.username}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
        )


class RedisConfig(BaseSettings):
    """Redis 缓存配置。"""
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: str = ""
    # 查询缓存过期时间（秒），默认 1 小时
    cache_ttl: int = 3600

    @property
    def url(self) -> str:
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


class EmbeddingConfig(BaseSettings):
    """Embedding 模型配置。"""
    # bge-m3: 1024 维，中英双语，中文法律文本效果优秀
    model_name: str = "BAAI/bge-m3"
    device: str = "cpu"          # "cuda" 或 "cpu"
    batch_size: int = 32
    normalize: bool = True       # 向量归一化
    # bge-m3 的指令前缀（提升检索效果）
    query_instruction: str = "为这个句子生成表示以用于检索相关文章："
    doc_instruction: str = "为这段法律文本生成向量表示: "


class LLMConfig(BaseSettings):
    """大语言模型配置。

    支持多种 LLM 提供商，API Key 自动从环境变量检测：
      - LLM__API_KEY (项目专用)
      - DASHSCOPE_API_KEY (阿里百炼)
      - OPENAI_API_KEY (OpenAI)
    """
    api_key: str = ""
    api_base: str = "https://api.openai.com/v1"
    model_name: str = "gpt-4o"
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout: int = 60

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 如果项目配置的 api_key 为空，尝试从常见环境变量获取
        if not self.api_key:
            import os
            for env_name in ("DASHSCOPE_API_KEY", "OPENAI_API_KEY"):
                key = os.getenv(env_name, "")
                if key:
                    object.__setattr__(self, "api_key", key)
                    break


class RetrievalConfig(BaseSettings):
    """检索参数配置。"""
    top_k: int = 10              # 最终返回的文档数
    es_candidates: int = 100     # ES 粗排候选数
    pgvector_candidates: int = 100  # pgvector 粗排候选数
    similarity_threshold: float = 0.7
    # RRF 融合参数 k（控制排名权重）
    rrf_k: int = 60


class SecurityConfig(BaseSettings):
    """安全相关配置。"""
    api_key: str = ""            # 静态 API Key
    jwt_secret: str = ""         # JWT 签名密钥
    rate_limit_per_minute: int = 60


# ---------------------------------------------------------------------------
# 顶层配置（聚合所有分组）
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """应用全局配置，聚合所有子配置。"""

    model_config = SettingsConfigDict(
        # 自动加载 .env 文件（优先级：系统环境变量 > .env > 默认值）
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        # 允许嵌套类的字段从环境变量读取（如 ES_HOST, DB_PORT 等）
        env_nested_delimiter="__",
        # 不区分大小写
        case_sensitive=False,
        # 允许额外字段（避免报错）
        extra="allow",
    )

    app: AppConfig = Field(default_factory=AppConfig)
    elasticsearch: ESConfig = Field(default_factory=ESConfig)
    postgres: PostgresConfig = Field(default_factory=PostgresConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)


# ---------------------------------------------------------------------------
# YAML 业务配置（prompt、检索策略、文档处理规则等）
# ---------------------------------------------------------------------------

class PromptTemplates(BaseModel):
    """从 YAML 加载的 Prompt 模板。"""
    legal_advisor: dict[str, str] = Field(default_factory=dict)
    hyde: dict[str, str] = Field(default_factory=dict)
    intent_classifier: dict[str, str] = Field(default_factory=dict)
    question_rewriter: dict[str, str] = Field(default_factory=dict)


class RetrievalStrategy(BaseModel):
    """检索融合与重排序策略。"""
    fusion: dict[str, Any] = Field(default_factory=dict)
    rerank: dict[str, Any] = Field(default_factory=dict)
    cache: dict[str, Any] = Field(default_factory=dict)


class DocProcessingRules(BaseModel):
    """文档解析与切分规则。"""
    structure_patterns: dict[str, str] = Field(default_factory=dict)
    splitting: dict[str, Any] = Field(default_factory=dict)
    law_categories: dict[str, list[str]] = Field(default_factory=dict)


class AppYamlConfig(BaseModel):
    """config/app.yaml 的完整结构。"""
    prompts: PromptTemplates = Field(default_factory=PromptTemplates)
    retrieval: RetrievalStrategy = Field(default_factory=RetrievalStrategy)
    elasticsearch: dict[str, Any] = Field(default_factory=dict)
    document_processing: DocProcessingRules = Field(default_factory=DocProcessingRules)


@lru_cache(maxsize=1)
def load_yaml_config(path: Optional[Path] = None) -> AppYamlConfig:
    """加载 config/app.yaml。

    使用 lru_cache 确保整个进程只加载一次；想热更新时调 load_yaml_config.cache_clear()。
    """
    if path is None:
        path = CONFIG_DIR / "app.yaml"

    if not path.exists():
        return AppYamlConfig()

    with open(path, "r", encoding="utf-8") as f:
        raw: dict = yaml.safe_load(f) or {}

    return AppYamlConfig(**raw)


# ---------------------------------------------------------------------------
# 全局单例
# ---------------------------------------------------------------------------

settings = Settings()
yaml_config = load_yaml_config()
