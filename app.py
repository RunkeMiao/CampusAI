
from pathlib import Path

import streamlit as st


# ==========================
# 1. 全局页面配置
# ==========================

st.set_page_config(
    page_title="知校AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================
# 2. 加载全局 CSS
# ==========================

BASE_DIR = Path(__file__).resolve().parent

css_file = BASE_DIR / "assets" / "style.css"

if css_file.exists():

    css = css_file.read_text(
        encoding="utf-8"
    )

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True
    )


# ==========================
# 3. 注册应用页面
# ==========================

campus_page = st.Page(
    "pages/3_校园问答.py",
    title="校园智能问答",
    icon=":material/chat:",
    default=True
)

knowledge_page = st.Page(
    "pages/1_知识库.py",
    title="校园知识库",
    icon=":material/library_books:",
    url_path="knowledge"
)

normal_page = st.Page(
    "pages/4_普通对话.py",
    title="普通模型对话",
    icon=":material/smart_toy:",
    url_path="chat"
)

retrieval_page = st.Page(
    "pages/2_检索测试.py",
    title="知识检索实验室",
    icon=":material/science:",
    url_path="retrieval"
)

evaluation_page = st.Page(
    "pages/5_效果评估.py",
    title="AI效果评估",
    icon=":material/assessment:",
    url_path="evaluation"
)

# ==========================
# 4. 构建导航
# ==========================

navigation = st.navigation({

    "工作空间": [
        campus_page,
        knowledge_page
    ],

    "开发与评估": [
        normal_page,
        retrieval_page,
        evaluation_page
    ]

})


# ==========================
# 5. 运行当前页面
# ==========================

navigation.run()
