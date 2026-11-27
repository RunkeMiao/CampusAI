
import streamlit as st

from core.document import (
    import_document,
    load_documents
)


# ==========================
# 1. 页面配置
# ==========================

st.set_page_config(
    page_title="知识库 | 知校AI",
    page_icon="📚",
    layout="wide"
)

with st.sidebar:
    st.title("知校AI")
    st.caption("Campus Intelligence")
    st.divider()
    st.write("当前版本：V0.2 开发中")
    st.write("模块：校园知识库")
    st.caption("仅导入公开、获准使用的校园资料。")


st.title("校园知识库")

st.caption(
    "管理校园公开知识，为AI回答提供可靠的资料依据。"
)


# ==========================
# 2. 文档导入
# ==========================

st.subheader("导入校园资料")

with st.form("upload_document", clear_on_submit=True):

    uploaded_file = st.file_uploader(
        "选择校园知识文档",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=False
    )

    source_url = st.text_input(
        "官方来源网址",
        placeholder="https://www.slxy.edu.cn/..."
    )

    published_date = st.text_input(
        "文件发布日期（选填）",
        placeholder="例如：2025-09-01"
    )

    confirmed = st.checkbox(
        "我确认该资料公开且允许用于本项目，"
        "不包含学生个人信息或内部敏感信息。"
    )

    submitted = st.form_submit_button(
        "导入并解析文档",
        type="primary",
        use_container_width=True
    )


if submitted:

    if uploaded_file is None:

        st.warning("请先选择需要导入的文件。")

    elif not confirmed:

        st.warning("请先确认资料使用权限。")

    else:

        try:

            with st.spinner("正在解析校园知识文档..."):

                result = import_document(
                    filename=uploaded_file.name,
                    content=uploaded_file.getvalue(),
                    source_url=source_url,
                    published_date=published_date
                )

            st.success(
                f"导入成功：{result['filename']}，"
                f"共提取 {result['char_count']} 个字符。"
            )

            for warning in result["warnings"]:
                st.warning(warning)

        except ValueError as e:

            st.error(str(e))

        except Exception as e:

            st.error(
                f"文档处理失败：{type(e).__name__}。"
                "请检查文件是否损坏或格式是否正确。"
            )


# ==========================
# 3. 知识库统计
# ==========================

st.divider()

try:
    documents = load_documents()

except Exception as e:
    st.error(
        f"知识库读取失败：{type(e).__name__}"
    )
    st.stop()


total_chars = sum(
    item["char_count"]
    for item in documents
)

total_sections = sum(
    len(item["sections"])
    for item in documents
)

col1, col2, col3 = st.columns(3)

col1.metric("知识文档", len(documents))
col2.metric("文本字符", f"{total_chars:,}")
col3.metric("解析单元", total_sections)


# ==========================
# 4. 文档列表及原文预览
# ==========================

st.divider()
st.subheader("已导入文档")

if not documents:

    st.info(
        "知识库暂时为空，请先导入校园公开资料。"
    )


for document in documents:

    with st.expander(
        f"📄 {document['filename']}"
    ):

        st.write(
            f"文件格式：{document['file_type']}"
        )

        st.write(
            f"文本字符：{document['char_count']:,}"
        )

        st.write(
            "发布日期：",
            document["published_date"] or "未记录"
        )

        st.write(
            "导入时间：",
            document["imported_at"]
        )

        st.write("资料来源：")

        st.link_button(
            "查看来源网页",
            document["source_url"]
        )

        for warning in document.get("warnings", []):
            st.warning(warning)

        st.markdown("#### 文档原文预览")

        sections = document["sections"]

        preview = st.selectbox(
            "选择解析单元",
            options=list(range(len(sections))),
            format_func=lambda i: (
                f"第 {sections[i]['page']} 页"
                if sections[i]["page"] is not None
                else "文档正文"
            ),
            key=f"section_{document['id']}"
        )

        st.text_area(
            "解析结果",
            value=sections[preview]["text"],
            height=260,
            disabled=True,
            key=f"preview_{document['id']}_{preview}"
        )


st.divider()

st.caption(
    "当前阶段仅实现知识文档导入与解析，"
    "文本切分、知识检索及RAG问答将在下一阶段接入。"
)
