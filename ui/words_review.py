"""
Ревью аномалий словаря — интерфейс для проверки слов, помеченных эвристиками, эмбеддингами и LLM.
Запуск: streamlit run src/ui/words_review.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Пути
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT_DIR = DATA_DIR / 'output'
WORDS_PATH = DATA_DIR / 'words_export.xlsx'
PRIORITY_PATH = OUTPUT_DIR / 'priority_list.csv'
REVIEW_PATH = OUTPUT_DIR / 'review_results.csv'

# ---------------------------------------------------------------------------
# Настройка страницы
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Ревью словаря", layout="wide")
st.title("🔍 Ревью аномалий словаря")
st.caption("Проверка слов, помеченных эвристиками, эмбеддингами и LLM (макс. 3 метода)")


# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    if not WORDS_PATH.exists():
        st.error(f"Файл словаря не найден: {WORDS_PATH}")
        st.stop()
    if not PRIORITY_PATH.exists():
        st.error(
            f"Приоритетный список не найден: {PRIORITY_PATH}\n"
            f"Сначала запустите src/clean_dictionary.py и src/llm_check.py"
        )
        st.stop()

    df_priority = pd.read_csv(PRIORITY_PATH, encoding='utf-8-sig')

    for col in ['is_heuristic', 'is_embedding', 'is_llm']:
        if col not in df_priority.columns:
            df_priority[col] = False
        else:
            df_priority[col] = df_priority[col].fillna(False).astype(bool)

    def priority_icon(n):
        if n >= 3:
            return "🔴"
        elif n == 2:
            return "🟠"
        elif n == 1:
            return "🟡"
        else:
            return "🟢"

    df_priority['Приоритет'] = df_priority['n_methods'].apply(priority_icon)

    return df_priority


df_priority = load_data()

# ---------------------------------------------------------------------------
# Загрузка предыдущих вердиктов (если есть)
# ---------------------------------------------------------------------------
if REVIEW_PATH.exists():
    df_review = pd.read_csv(REVIEW_PATH, encoding='utf-8-sig')
    saved_verdicts = dict(zip(df_review['id'].astype(str), df_review['Вердикт'].fillna('')))
    saved_comments = dict(zip(df_review['id'].astype(str), df_review['Комментарий'].fillna('')))
else:
    saved_verdicts = {}
    saved_comments = {}

if 'verdicts' not in st.session_state:
    st.session_state.verdicts = saved_verdicts.copy()
if 'comments' not in st.session_state:
    st.session_state.comments = saved_comments.copy()

# ---------------------------------------------------------------------------
# Сайдбар: фильтры
# ---------------------------------------------------------------------------
st.sidebar.header("Фильтры")

priorities = st.sidebar.multiselect(
    "Приоритет:",
    options=["🔴", "🟠", "🟡"],
    default=["🔴", "🟠", "🟡"],
)

selected_methods = st.sidebar.multiselect(
    "Методы (отдельно):",
    options=["LLM", "Эвристика", "Эмбеддинг"],
    default=[],
)

method_match_mode = st.sidebar.radio(
    "Режим фильтра методов:",
    options=["Хотя бы один из выбранных (ИЛИ)", "Все выбранные вместе (И)"],
    index=0,
    disabled=(len(selected_methods) <= 1),
)

search_query = st.sidebar.text_input("Поиск по слову:", "")

only_unreviewed = st.sidebar.checkbox("Только непроверенные", value=False)

# ---------------------------------------------------------------------------
# Фильтрация
# ---------------------------------------------------------------------------
df_filtered = df_priority.copy()

if priorities:
    df_filtered = df_filtered[df_filtered['Приоритет'].isin(priorities)]

if selected_methods:
    method_col_map = {
        "LLM": "is_llm",
        "Эвристика": "is_heuristic",
        "Эмбеддинг": "is_embedding",
    }
    cols_to_check = [method_col_map[m] for m in selected_methods]
    if method_match_mode == "Все выбранные вместе (И)":
        mask = df_filtered[cols_to_check].all(axis=1)
    else:
        mask = df_filtered[cols_to_check].any(axis=1)
    df_filtered = df_filtered[mask]

if search_query:
    q = search_query.lower()
    df_filtered = df_filtered[
        df_filtered['Перевод (ru)'].str.lower().str.contains(q, na=False)
    ]

if only_unreviewed:
    reviewed_keys = {str(k) for k, v in st.session_state.verdicts.items() if v}
    df_filtered = df_filtered[~df_filtered['id'].astype(str).isin(reviewed_keys)]

# ---------------------------------------------------------------------------
# Статистика
# ---------------------------------------------------------------------------
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)
reviewed_count = sum(1 for v in st.session_state.verdicts.values() if v)
col1.metric("Всего в списке", len(df_priority))
col2.metric("После фильтров", len(df_filtered))
col3.metric("Проверено", reviewed_count)
col4.metric("Осталось", len(df_priority) - reviewed_count)

# ---------------------------------------------------------------------------
# Таблица ревью
# ---------------------------------------------------------------------------
st.markdown("### Таблица ревью")

if df_filtered.empty:
    st.info("Нет слов по выбранным фильтрам.")
else:
    for idx, row in df_filtered.iterrows():
        word_id = str(row['id'])
        word = row['Перевод (ru)']
        category = row.get('Категория', '')
        pos = row.get('Часть речи', '')
        methods = row.get('Методы', '')
        priority = row['Приоритет']

        current_verdict = st.session_state.verdicts.get(word_id, '')
        current_comment = st.session_state.comments.get(word_id, '')

        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 2, 4])

            with c1:
                st.markdown(f"**{priority} {word}**")
                st.caption(f"`{word_id}` · {category} · {pos}")
                if methods:
                    st.caption(f"Методы: {methods}")

            with c2:
                verdict = st.selectbox(
                    "Вердикт:",
                    options=["", "✓ исправить", "✗ оставить", "⏸ отложить"],
                    index=["", "✓ исправить", "✗ оставить", "⏸ отложить"].index(current_verdict)
                    if current_verdict in ["", "✓ исправить", "✗ оставить", "⏸ отложить"]
                    else 0,
                    key=f"verdict_{word_id}",
                    label_visibility="collapsed",
                )
                if verdict:
                    st.session_state.verdicts[word_id] = verdict
                elif word_id in st.session_state.verdicts:
                    del st.session_state.verdicts[word_id]

            with c3:
                comment = st.text_input(
                    "Комментарий:",
                    value=current_comment,
                    key=f"comment_{word_id}",
                    label_visibility="collapsed",
                )
                st.session_state.comments[word_id] = comment

# ---------------------------------------------------------------------------
# Сохранение
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Сохранение результатов")

col_save1, col_save2 = st.columns(2)

with col_save1:
    if st.button("💾 Сохранить вердикты", type="primary"):
        results = []
        for word_id, verdict in st.session_state.verdicts.items():
            if not verdict:
                continue
            word_row = df_priority[df_priority['id'].astype(str) == word_id]
            word_ru = word_row['Перевод (ru)'].values[0] if not word_row.empty else ''

            results.append({
                'id': word_id,
                'Перевод (ru)': word_ru,
                'Вердикт': verdict,
                'Комментарий': st.session_state.comments.get(word_id, ''),
            })
        if results:
            df_out = pd.DataFrame(results)
            df_out.to_csv(REVIEW_PATH, index=False, encoding='utf-8-sig')
            st.success(f"Сохранено {len(results)} вердиктов в {REVIEW_PATH.name}")
        else:
            st.warning("Нет вердиктов для сохранения.")

with col_save2:
    if st.button("🗑 Сбросить все вердикты"):
        st.session_state.verdicts = {}
        st.session_state.comments = {}
        if REVIEW_PATH.exists():
            REVIEW_PATH.unlink()
        st.rerun()

# ---------------------------------------------------------------------------
# Экспорт исправлений
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Экспорт списка на исправление")

fix_ids = [
    wid for wid, v in st.session_state.verdicts.items() if v == "✓ исправить"
]
if fix_ids:
    df_fix = df_priority[df_priority['id'].astype(str).isin(fix_ids)]
    csv = df_fix.to_csv(index=False, encoding='utf-8-sig')
    st.download_button(
        label=f"📥 Скачать список на исправление ({len(fix_ids)} слов)",
        data=csv,
        file_name="to_fix.csv",
        mime="text/csv",
    )
else:
    st.info("Нет слов с вердиктом «✓ исправить».")
