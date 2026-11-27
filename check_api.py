
import time

from core.llm import chat


messages = [
    {
        "role": "system",
        "content": "你是知校AI校园智能助手，请使用中文回答。"
    },
    {
        "role": "user",
        "content": "你好，请用三句话介绍你自己。"
    }
]

print("正在请求 MIMO API...\n")

start_time = time.perf_counter()

try:
    result = chat(messages)

    elapsed = time.perf_counter() - start_time

    print("API 调用成功！")
    print("-" * 40)

    print("模型：", result["model"])
    print("AI 回答：")
    print(result["answer"])

    print("-" * 40)
    print("输入 Token：", result["prompt_tokens"])
    print("输出 Token：", result["completion_tokens"])
    print("总 Token：", result["total_tokens"])
    print(f"响应时间：{elapsed:.2f} 秒")
    print("结束原因：", result["finish_reason"])

except RuntimeError as e:
    print("调用失败：", e)
