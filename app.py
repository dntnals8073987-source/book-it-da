import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------
# 1. 페이지 설정
# --------------------------------

st.set_page_config(
    page_title="책잇다",
    page_icon="📚",
    layout="centered"
)


# --------------------------------
# 2. 도서 데이터 불러오기
# --------------------------------

@st.cache_data
def load_books():
    return pd.read_csv("books.csv")


books = load_books()


# --------------------------------
# 3. 추천 알고리즘
# --------------------------------

def recommend_books(genre, difficulty, keyword):

    # 도서 설명과 키워드 결합
    books["combined"] = (
        books["genre"] + " " +
        books["description"] + " " +
        books["keywords"]
    )

    # TF-IDF 분석
    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(
        books["combined"]
    )

    # 사용자 취향 입력
    user_input = genre + " " + keyword

    user_vector = vectorizer.transform([user_input])

    # 코사인 유사도 계산
    similarity = cosine_similarity(
        user_vector,
        tfidf_matrix
    ).flatten()

    # 추천 점수 계산
    scores = []

    for i, book in books.iterrows():

        score = similarity[i]

        # 장르가 일치하면 가산점
        if book["genre"] == genre:
            score += 0.5

        # 난이도가 일치하면 가산점
        if book["difficulty"] == difficulty:
            score += 0.2

        scores.append(score)

    # 점수 저장
    result = books.copy()
    result["score"] = scores

    # 높은 점수 순으로 정렬
    result = result.sort_values(
        by="score",
        ascending=False
    )

    # 상위 3권 반환
    return result.head(3)


# --------------------------------
# 4. 웹사이트 화면
# --------------------------------

st.title("📚 책잇다")

st.subheader(
    "나에게 맞는 책을 찾고, 독서를 시작하다."
)

st.divider()

st.write(
    """
    **책잇다**는 사용자의 관심사와 독서 취향을
    분석하여 나에게 맞는 도서를 추천해 주는 서비스입니다.

    어떤 책을 읽어야 할지 고민된다면,
    책잇다와 함께 나에게 맞는 책을 찾아보세요!
    """
)

st.divider()


# --------------------------------
# 5. 독서 취향 입력
# --------------------------------

st.header("📖 나의 독서 취향")

genre = st.selectbox(
    "관심 있는 장르를 선택해 주세요.",
    ["소설", "자기계발", "인문학", "경제·경영", "과학", "역사"]
)

difficulty = st.selectbox(
    "선호하는 독서 난이도는?",
    ["쉬운 책", "보통 난이도", "어려운 책"]
)

keyword = st.text_input(
    "관심 있는 키워드를 입력해 주세요.",
    placeholder="예: 인간관계, 성장, 습관"
)


# --------------------------------
# 6. 도서 추천 결과
# --------------------------------

if st.button(
    "📚 나에게 맞는 책 추천받기",
    use_container_width=True
):

    st.success("독서 취향 분석이 완료되었습니다!")

    st.write("### 📖 입력한 독서 취향")

    st.write(f"- 관심 장르: {genre}")
    st.write(f"- 선호 난이도: {difficulty}")
    st.write(f"- 관심 키워드: {keyword if keyword else '없음'}")

    # 추천 실행
    recommendations = recommend_books(
        genre,
        difficulty,
        keyword
    )

    st.divider()

    st.header("✨ 당신을 위한 추천 도서")

    # 추천 도서가 없는 경우
    if recommendations.empty:

        st.warning("추천할 도서가 없습니다.")

    else:

        for index, book in recommendations.iterrows():

            st.subheader(
                f"📘 {book['title']}"
            )

            st.write(f"**저자:** {book['author']}")

            st.write(f"**장르:** {book['genre']}")

            st.write(f"**난이도:** {book['difficulty']}")

            st.write(f"**도서 소개:** {book['description']}")

            st.divider()