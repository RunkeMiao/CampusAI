
import time

import streamlit as st

from core.llm import chat, MODEL_NAME


# ==========================
# 1. 页面基本配置
# ==========================

st.set_page_config(
    page_title="知校AI",
    page_icon="🎓",
    layout="wide"
)

SYSTEM_PROMPT = """
你是知校AI校园智能助手。
请使用中文回答问题，表达清晰、准确、简洁。

当前系统尚未接入校园知识库。
对于具体学校的政策、通知、办事规定等信息，
如果没有可靠依据，请明确说明无法确认，
不要编造学校的具体规定。
"""


# ==========================
# 2. 初始化会话状态
# ==========================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_usage" not in st.session_state:
    st.session_state.last_usage = None


# ==========================
# 3. 左侧边栏
# ==========================

with st.sidebar:

    st.title("知校AI")
    st.caption("Campus Intelligence")

    st.divider()

    if st.button("＋ 新建对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_usage = None
        st.rerun()

    st.markdown("### 系统信息")

    st.write("当前版本：V0.1")
    st.write(f"模型：{MODEL_NAME}")
    st.write("模式：基础AI对话")

    st.divider()

    st.markdown("### 最近一次调用")

    usage = st.session_state.last_usage

    if usage:
        st.metric(
            "响应时间",
            f"{usage['elapsed']:.2f} s"
        )

        st.metric(
            "Token 消耗",
            usage["total_tokens"]
            if usage["total_tokens"] is not None
            else "未返回"
        )
    else:
        st.caption("暂无调用记录")

    st.divider()

    st.caption("校园知识库将在 V0.2 版本接入。")


# ==========================
# 4. 主页面
# ==========================

st.title("知校AI")

st.caption(
    "基于大语言模型与RAG的校园智能知识服务平台"
)

st.divider()

if not st.session_state.messages:

    st.header("让校园知识，触手可及。")

    st.write(
        "你好，欢迎使用知校AI校园智能助手。"
    )

    st.info(
        "当前为基础AI对话模式，尚未接入校园知识库。"
    )


# ==========================
# 5. 显示历史消息
# ==========================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================
# 6. 接收用户输入
# ==========================

question = st.chat_input(
    "请输入你想了解的问题..."
)

if question:

    question = question.strip()

    if not question:
        st.stop()

    user_message = {
        "role": "user",
        "content": question
    }

    with st.chat_message("user"):
        st.markdown(question)

    # 系统提示词 + 历史消息 + 当前问题
    api_messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ] + st.session_state.messages + [user_message]


    # ==========================
    # 7. 调用大语言模型
    # ==========================

    with st.chat_message("assistant"):

        try:
            start_time = time.perf_counter()

            with st.spinner("知校AI正在生成回答..."):

                result = chat(api_messages)

            elapsed = time.perf_counter() - start_time

            answer = result["answer"]

            if result["finish_reason"] == "length":
                answer += "\n\n（回答达到输出长度上限）"

            st.markdown(answer)

            # 调用成功后才保存本轮消息
            st.session_state.messages.append(
                user_message
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

            # 保存最近一次调用统计
            st.session_state.last_usage = {
                "elapsed": elapsed,
                "total_tokens": result["total_tokens"]
            }

        except RuntimeError as e:

            st.error(str(e))

        else:
            st.rerun()
