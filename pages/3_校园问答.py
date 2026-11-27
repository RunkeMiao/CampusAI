
import streamlit as st

from core.rag import ask_rag
from core.llm import MODEL_NAME
from core.document import load_documents


# ==========================
# 1. 会话状态
# ==========================

st.session_state.setdefault(
    "campus_history", []
)


# ==========================
# 2. 左侧边栏
# ==========================

with st.sidebar:

    st.markdown(
        """
<div class="campus-brand">
    <div class="campus-brand-icon">知</div>
    <div>
        <div class="campus-brand-name">知校 AI</div>
        <div class="campus-brand-en">
            CAMPUS INTELLIGENCE
        </div>
    </div>
</div>
        """,
        unsafe_allow_html=True
    )

    if st.button(
        "＋ 新建问答",
        type="primary",
        use_container_width=True
    ):

        st.session_state.campus_history = []

        st.rerun()

    st.divider()

    st.caption("知识服务")

    try:

        documents = load_documents()

        st.metric(
            "已导入知识文档",
            len(documents)
        )

    except Exception:

        st.warning("知识库暂时无法读取")

    st.caption("当前模型")

    st.write(MODEL_NAME)

    st.divider()

    with st.expander("高级检索设置"):

        top_k = st.slider(
            "Top-K 检索数量",
            min_value=1,
            max_value=10,
            value=5,
            key="campus_top_k"
        )

        min_score = st.slider(
            "最低相似度",
            min_value=0.0,
            max_value=1.0,
            value=0.05,
            step=0.01,
            key="campus_min_score"
        )

        st.caption(
            "相似度用于检索排序，"
            "并不代表回答正确率。"
        )

    st.divider()

    st.caption("Campus Intelligence · V0.2")

    st.caption(
        "TF-IDF Retrieval · Xiaomi MiMo"
    )


# ==========================
# 3. 页面顶部
# ==========================

st.markdown(
    """
<div class="campus-topline">
    <div class="campus-topline-title">
        校园智能知识助手
    </div>
    <div class="campus-mode">
        <span class="campus-dot"></span>
        MiMo · RAG 模式
    </div>
</div>
    """,
    unsafe_allow_html=True
)


# ==========================
# 4. 引用来源展示
# ==========================

def render_sources(result, turn_id):

    source_map = {
        source["source_id"]: source
        for source in result["sources"]
    }

    cited = {}

    for claim in result["claims"]:

        for citation in claim["citations"]:

            source_id = citation["source_id"]

            cited.setdefault(source_id, [])

            quote = citation["quote"]

            if quote not in cited[source_id]:

                cited[source_id].append(quote)

    if not cited:
        return

    st.markdown("#### 参考资料")

    st.caption(
        f"本次回答引用了 "
        f"{len(cited)} 个知识片段"
    )

    for source_id, quotes in cited.items():

        source = source_map[source_id]

        with st.container(border=True):

            st.markdown(
                f"**[{source_id}] "
                f"{source['filename']}**"
            )

            metadata = []

            if source["page"] is not None:

                metadata.append(
                    f"第 {source['page']} 页"
                )

            if source.get("published_date"):

                metadata.append(
                    source["published_date"]
                )

            metadata.append(
                f"相似度 {source['score']:.4f}"
            )

            st.caption(" · ".join(metadata))

            st.caption("引用原文")

            for quote in quotes:

                st.text(quote)

            with st.expander("查看完整知识片段"):

                st.text(source["text"])

            st.link_button(
                f"查看原始资料 · {turn_id}-{source_id}",
                source["source_url"]
            )


# ==========================
# 5. 技术运行详情
# ==========================

def render_metrics(result):

    with st.expander("运行数据与技术详情"):

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "检索片段",
            len(result["sources"])
        )

        col2.metric(
            "总响应时间",
            f"{result['elapsed']:.2f} s"
        )

        tokens = result["total_tokens"]

        if tokens is None:

            tokens = (
                "未返回"
                if result["llm_called"]
                else "未调用"
            )

        col3.metric(
            "Token 消耗",
            tokens
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "索引构建",
            f"{result['index_ms']:.2f} ms"
        )

        col5.metric(
            "知识检索",
            f"{result['search_ms']:.2f} ms"
        )

        model_seconds = result[
            "model_seconds"
        ]

        col6.metric(
            "模型生成",
            (
                f"{model_seconds:.2f} s"
                if model_seconds is not None
                else "未调用"
            )
        )

        st.caption(
            f"回答状态：{result['status']}"
        )

        st.caption(
            "是否调用模型："
            + (
                "是"
                if result["llm_called"]
                else "否"
            )
        )

    if result["sources"]:

        with st.expander("全部检索候选资料"):

            st.caption(
                "候选资料不代表均被答案引用。"
            )

            for source in result["sources"]:

                st.markdown(
                    f"**[{source['source_id']}] "
                    f"{source['filename']}**"
                )

                st.caption(
                    f"相似度："
                    f"{source['score']:.4f}"
                )

                st.text(source["text"])

                st.divider()


# ==========================
# 6. 单轮问答展示
# ==========================

def render_turn(turn, turn_id):

    with st.chat_message("user"):

        st.text(turn["question"])

    with st.chat_message("assistant"):

        if turn.get("error"):

            st.error(turn["error"])

            return

        result = turn["result"]

        status = result["status"]

        if status == "answered":

            for claim in result["claims"]:

                st.markdown(claim["text"])

                source_ids = list(
                    dict.fromkeys(
                        citation["source_id"]
                        for citation
                        in claim["citations"]
                    )
                )

                st.caption(
                    "参考依据："
                    + " · ".join(
                        f"[{sid}]"
                        for sid in source_ids
                    )
                )

            st.caption(
                "✓ 原文引用一致性校验通过"
            )

            render_sources(
                result,
                turn_id
            )

        elif status == "insufficient":

            st.warning(result["message"])

            st.write(
                "建议调整问题表述、"
                "补充相关校园资料，"
                "或向学校相关部门咨询。"
            )

        else:

            st.warning(result["message"])

            st.write(
                "请重新提问，"
                "或核对检索到的原始资料。"
            )

        st.caption(
            "AI可能存在理解偏差，"
            "重要事项请以学校正式文件为准。"
        )

        render_metrics(result)


# ==========================
# 7. 首页欢迎与快捷问题
# ==========================

quick_question = None

if not st.session_state.campus_history:

    st.markdown(
        """
<div class="campus-hero">
    <div class="campus-hero-icon">✦</div>
    <div class="campus-eyebrow">
        CAMPUS INTELLIGENCE
    </div>
    <h1>让校园知识，触手可及。</h1>
    <p>
        基于真实校园资料，为每一个问题寻找依据。
        <br>
        让信息查询更简单，让智能回答有据可查。
    </p>
</div>
        """,
        unsafe_allow_html=True
    )

    st.caption("探索校园知识")

    suggestions = [

        (
            "奖助学金",
            "国家励志奖学金如何申请？"
        ),

        (
            "学籍管理",
            "学生申请休学有哪些条件？"
        ),

        (
            "转专业",
            "学生申请转专业有哪些规定？"
        ),

        (
            "复学办理",
            "休学后如何申请复学？"
        )

    ]

    for row_index in range(2):

        columns = st.columns(2)

        for col_index in range(2):

            i = row_index * 2 + col_index

            title, prompt = suggestions[i]

            with columns[col_index]:

                with st.container(border=True):

                    st.markdown(f"**{title}**")

                    if st.button(
                        prompt,
                        key=f"quick_{i}",
                        use_container_width=True
                    ):

                        quick_question = prompt

    st.markdown(
        """
<div class="campus-footer">
    校园公开知识库 · 原文引用 · 来源追溯
    <br>
    重要事项请以学校正式发布的有效文件为准。
</div>
        """,
        unsafe_allow_html=True
    )


# ==========================
# 8. 展示会话历史
# ==========================

for turn_id, turn in enumerate(
    st.session_state.campus_history,
    start=1
):

    render_turn(
        turn,
        turn_id
    )


# ==========================
# 9. 用户问题输入
# ==========================

question = st.chat_input(
    "输入你想了解的校园问题...",
    max_chars=1000,
    key="campus_chat_input"
)

question = question or quick_question


# ==========================
# 10. 执行 RAG 问答
# ==========================

if question:

    question = question.strip()

    if not question:

        st.warning("请输入有效问题。")

        st.stop()

    turn = {
        "question": question,
        "result": None,
        "error": None
    }

    with st.chat_message("user"):

        st.text(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "正在检索校园知识并生成回答..."
            ):

                turn["result"] = ask_rag(
                    question=question,
                    top_k=top_k,
                    min_score=min_score
                )

        except RuntimeError:

            turn["error"] = (
                "模型调用失败，请检查网络、"
                "API配置或账户可用状态后重试。"
            )

        except Exception as e:

            turn["error"] = (
                f"问答处理失败："
                f"{type(e).__name__}。"
                "请检查知识库和系统配置。"
            )

    st.session_state.campus_history.append(
        turn
    )

    st.rerun()
