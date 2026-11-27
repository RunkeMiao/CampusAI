import os
from pathlib import Path

from dotenv import load_dotenv
from openai import (
    OpenAI,
    AuthenticationError,
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    APIStatusError,
)

# 获取项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 加载环境变量
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("LLM_API_KEY", "").strip()
BASE_URL = os.getenv("LLM_BASE_URL", "")
MODEL_NAME = os.getenv("LLM_MODEL", "")


def chat(messages):
    """调用大语言模型并返回回答和使用信息。"""

    if not API_KEY:
        raise RuntimeError("未配置 API Key，请检查 .env 文件。")

    try:
        with OpenAI(
                api_key=API_KEY,
                base_url=BASE_URL,
                timeout=60.0,
                max_retries=1
        ) as client:

            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.3,
                max_tokens=2048,
                stream=False,
                extra_body={
                    "thinking": {"type": "disabled"}
                }
            )

        answer = response.choices[0].message.content

        if not answer:
            raise RuntimeError("模型未返回有效回答。")

        usage = response.usage

        return {
            "answer": answer,
            "model": response.model,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "total_tokens": usage.total_tokens if usage else None,
            "finish_reason": response.choices[0].finish_reason
        }

    except AuthenticationError:
        raise RuntimeError("API Key 认证失败，请检查密钥。") from None

    except APITimeoutError:
        raise RuntimeError("模型请求超时，请稍后重试。") from None

    except APIConnectionError:
        raise RuntimeError("无法连接模型服务器，请检查网络。") from None

    except RateLimitError:
        raise RuntimeError("请求过于频繁，请稍后重试。") from None

    except APIStatusError as e:
        if e.status_code == 402:
            raise RuntimeError("API 账户余额不足，请检查余额。") from None

        raise RuntimeError(
            f"模型服务请求失败，状态码：{e.status_code}"
        ) from None
