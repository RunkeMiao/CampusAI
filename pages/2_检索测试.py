
import time

import streamlit as st

from core.document import load_documents

from core.chunker import (
    build_chunks,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

from core.retriever import (
    KnowledgeRetriever,
    DEFAULT_TOP_K,
    DEFAULT_MIN_SCORE
)


# ==========================
# 1. 页面配置
# ==========================

st.set_page_config(
    page_title="检索测试 | 知校AI",
    page_icon="🔍",
    layout="wide"
)

with st.sidebar:

    st.title("知校AI")
    st.caption("Campus Intelligence")

    st.divider()

    st.write("当前版本：V0.2 开发中")
    st.write("检索算法：TF-IDF")
    st.write("相似度算法：余弦相似度")

    st.divider()

    st.markdown("### 文本切分参数")
    st.write(f"Chunk Size：{CHUNK_SIZE}")
    st.write(f"Overlap：{CHUNK_OVERLAP}")

    st.caption("知识检索在本地运行，不调用大模型。")


st.title("知识检索实验室")

st.caption(
    "验证文本切分、向量化、相似度计算"
    "与 Top-K 知识检索效果。"
)


# ==========================
# 2. 加载知识库
# ==========================

try:

    documents = load_documents()
    chunks = build_chunks(documents)

except Exception as e:

    st.error(
        f"知识库读取失败：{type(e).__name__}"
    )

    st.stop()


# ==========================
# 3. 知识库统计
# ==========================

col1, col2, col3 = st.columns(3)

col1.metric("知识文档", len(documents))
col2.metric("知识片段", len(chunks))

col3.metric(
    "文本字符",
    f"{sum(d['char_count'] for d in documents):,}"
)

if not chunks:

    st.warning(
        "知识库暂无有效文本，请先导入校园资料。"
    )

    st.stop()


# ==========================
# 4. 检索配置
# ==========================

st.divider()
st.subheader("检索参数")

with st.form("search_form"):

    question = st.text_input(
        "请输入需要检索的校园问题",
        placeholder="例如：学生申请休学需要什么条件？"
    )

    col1, col2 = st.columns(2)

    with col1:

        top_k = st.slider(
            "Top-K 检索数量",
            min_value=1,
            max_value=10,
            value=DEFAULT_TOP_K
        )

    with col2:

        min_score = st.slider(
            "最低相似度阈值",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_MIN_SCORE,
            step=0.01
        )

    submitted = st.form_submit_button(
        "开始知识检索",
        type="primary",
        use_container_width=True
    )


# ==========================
# 5. 构建索引并执行检索
# ==========================

if submitted:

    if not question.strip():

        st.warning("请输入有效问题。")
        st.stop()

    try:

        with st.spinner("正在构建索引并检索..."):

            start_time = time.perf_counter()

            retriever = KnowledgeRetriever(chunks)

            index_time = time.perf_counter() - start_time

            start_time = time.perf_counter()

            results = retriever.search(
                question=question,
                top_k=top_k,
                min_score=min_score
            )

            search_time = time.perf_counter() - start_time

    except Exception as e:

        st.error(
            f"检索失败：{type(e).__name__}: {e}"
        )

        st.stop()


    # ==========================
    # 6. 检索结果统计
    # ==========================

    st.divider()
    st.subheader("检索结果")

    col1, col2, col3 = st.columns(3)

    col1.metric("命中片段", len(results))

    col2.metric(
        "索引构建耗时",
        f"{index_time * 1000:.2f} ms"
    )

    col3.metric(
        "检索耗时",
        f"{search_time * 1000:.2f} ms"
    )

    if retriever.matrix is not None:

        st.caption(
            f"参与索引的片段："
            f"{retriever.matrix.shape[0]} 个 | "
            f"特征维度："
            f"{retriever.matrix.shape[1]:,}"
        )

    if not results:

        st.warning(
            "未检索到满足当前阈值的知识片段。"
            "知识库可能缺少相关资料，"
            "也可能是检索算法未能匹配。"
        )


    # ==========================
    # 7. 展示检索结果及来源
    # ==========================

    for rank, result in enumerate(results, start=1):

        with st.container(border=True):

            st.markdown(
                f"#### TOP {rank}"
            )

            st.write(result["filename"])

            st.write(
                f"余弦相似度：{result['score']:.4f}"
            )

            st.progress(result["score"])

            if result["page"] is not None:

                st.caption(
                    f"原始文档第 {result['page']} 页"
                )

            st.caption(
                f"片段字符位置："
                f"{result['start']} - {result['end']}"
            )

            st.text_area(
                "命中原文片段",
                value=result["text"],
                height=180,
                disabled=True,
                key=f"result_{result['chunk_id']}"
            )

            st.link_button(
                "查看原始资料",
                result["source_url"]
            )


st.divider()

st.caption(
    "相似度仅用于检索排序，"
    "不代表回答正确率或事实可靠性。"
)
