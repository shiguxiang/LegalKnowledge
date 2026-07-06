"""API 路由单元测试。"""

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health_check():
    """健康检查端点应返回 200。"""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_ask_empty_question():
    """空问题应返回 422 验证错误。"""
    response = client.post("/api/v1/ask", json={"question": ""})
    assert response.status_code == 422


def test_ask_valid_question():
    """有效问题应返回 200（即使后端未就绪也应有回退响应）。"""
    response = client.post("/api/v1/ask", json={"question": "什么是正当防卫？"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data


@pytest.mark.parametrize(
    "question",
    [
        "劳动合同到期不续签有什么补偿？",
        "故意杀人罪的量刑标准",
        "民事诉讼的管辖法院怎么确定？",
    ],
)
def test_ask_various_questions(question):
    """各法律领域的典型问题。"""
    response = client.post("/api/v1/ask", json={"question": question})
    assert response.status_code == 200
