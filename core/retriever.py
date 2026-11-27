
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.05


# ==========================
# 1. 检索文本预处理
# ==========================

def normalize_text(text):
    """去除标点和空白，统一英文字母大小写。"""

    return re.sub(r"[\W_]+", "", text.lower())


# ==========================
# 2. 知识检索引擎
# ==========================

class KnowledgeRetriever:

    def __init__(self, chunks):

        # 排除无法生成有效特征的片段
        self.chunks = [
            chunk for chunk in chunks
            if len(normalize_text(chunk["text"])) >= 2
        ]

        # 创建 TF-IDF 向量化器
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 3),
            preprocessor=normalize_text,
            norm="l2",
            sublinear_tf=True
        )

        self.matrix = None

        # 构建知识向量矩阵
        if self.chunks:

            self.matrix = self.vectorizer.fit_transform(
                [
                    chunk["text"]
                    for chunk in self.chunks
                ]
            )


    # ==========================
    # 3. 根据问题检索知识
    # ==========================

    def search(
        self,
        question,
        top_k=DEFAULT_TOP_K,
        min_score=DEFAULT_MIN_SCORE
    ):

        if top_k < 1 or not 0 <= min_score <= 1:
            raise ValueError("检索参数无效。")

        if (
            self.matrix is None
            or len(normalize_text(question)) < 2
        ):
            return []

        # 将用户问题转换为向量
        query_vector = self.vectorizer.transform(
            [question]
        )

        # 问题未匹配任何已知文本特征
        if query_vector.nnz == 0:
            return []

        # 计算问题与全部知识片段的相似度
        scores = cosine_similarity(
            query_vector,
            self.matrix
        )[0]

        # 按相似度从高到低排序
        ranked = sorted(
            range(len(scores)),
            key=lambda i: -scores[i]
        )

        results = []

        for i in ranked:

            score = float(scores[i])

            # 过滤无关及低相关性结果
            if score <= 0 or score < min_score:
                continue

            results.append({
                **self.chunks[i],
                "score": min(score, 1.0)
            })

            # 只保留前 K 个有效结果
            if len(results) >= top_k:
                break

        return results
