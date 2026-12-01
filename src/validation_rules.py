"""
Модуль правил валидации словаря.
Переносит логику из test_06 (морфология), test_07 (эмбеддинги), test_08 (хеши).
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pymorphy3
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Маппинг POS-кодов pymorphy3 → читаемый вид (как в test_06)
# ---------------------------------------------------------------------------
POS_MAPPING = {
    'NOUN': 'сущ.',
    'VERB': 'глагол',
    'INFN': 'глагол',
    'ADVB': 'нареч.',
    'ADJF': 'прил.',
    'ADJS': 'прил.',
    'PRED': 'предик.',
    'PREP': 'предлог',
    'CONJ': 'союз',
    'PRCL': 'частица',
    'INTJ': 'междометие',
    'NPRO': 'мест.',
    'NUMR': 'числ.',
    'GRND': 'деепр.',
    'PRTF': 'прич.',
    'PRTS': 'прич.',
}

# Нормализация POS к единому формату (как normalize_pos в test_06)
POS_NORMALIZE = {
    'сущ.': 'сущ.', 'сущ': 'сущ.', 'noun': 'сущ.',
    'глагол': 'глагол', 'verb': 'глагол', 'infn': 'глагол',
    'нареч.': 'нареч.', 'нареч': 'нареч.', 'advb': 'нареч.',
    'междометие': 'междометие', 'intj': 'междометие',
    'прил.': 'прил.', 'прил': 'прил.', 'прил. (кратк.)': 'прил.',
    'adjf': 'прил.', 'adjs': 'прил.',
    'мест.': 'мест.', 'мест': 'мест.', 'npro': 'мест.',
    'предлог': 'предлог', 'prep': 'предлог',
    'прич.': 'прич.', 'prtf': 'прич.', 'prts': 'прич.',
    'деепр.': 'деепр.', 'grnd': 'деепр.',
    'числ.': 'числ.', 'numr': 'числ.',
    'союз': 'союз', 'conj': 'союз',
    'частица': 'частица', 'prcl': 'частица',
    'предик.': 'предик.', 'pred': 'предик.',
}


def normalize_pos(pos_str) -> str:
    if pd.isna(pos_str):
        return 'не определено'
    return POS_NORMALIZE.get(str(pos_str).strip().lower(), str(pos_str).strip().lower())


# ---------------------------------------------------------------------------
# Морфология (test_06)
# ---------------------------------------------------------------------------
_morph_analyzer = None


def _get_morph():
    global _morph_analyzer
    if _morph_analyzer is None:
        _morph_analyzer = pymorphy3.MorphAnalyzer(lang='ru')
    return _morph_analyzer


def get_pos_from_pymorphy(word: str):
    """Возвращает (часть_речи, начальная_форма) как в test_06."""
    if pd.isna(word) or not isinstance(word, str):
        return None, None
    word_clean = word.strip().lower()
    if not word_clean:
        return None, None
    parsed = _get_morph().parse(word_clean)
    if not parsed:
        return 'не определено', None
    best = parsed[0]
    pos = POS_MAPPING.get(best.tag.POS, best.tag.POS or 'не определено')
    return pos, best.normal_form


def check_morphology(word: str, expected_pos: str) -> dict:
    """Сравнить часть речи слова с ожидаемой. Возвращает флаг и детали."""
    actual_pos, normal_form = get_pos_from_pymorphy(word)
    expected_norm = normalize_pos(expected_pos)
    actual_norm = normalize_pos(actual_pos)
    is_error = (expected_norm != actual_norm)
    return {
        'is_error': bool(is_error),
        'expected_pos': expected_norm,
        'actual_pos': actual_norm,
        'normal_form': normal_form,
    }


# ---------------------------------------------------------------------------
# Хеши (test_08)
# ---------------------------------------------------------------------------
def normalize_text(text) -> str:
    if pd.isna(text) or str(text).strip() == '':
        return ''
    text = str(text).lower().strip()
    return ' '.join(text.split())


def compute_hash(text) -> str:
    if pd.isna(text) or str(text).strip() == '':
        return ''
    return hashlib.md5(str(text).encode('utf-8')).hexdigest()


def compute_composite_hash(row: pd.Series) -> str:
    key = f"{row.get('Перевод (ru)', '')}|{row.get('Категория', '')}|{row.get('Часть речи', '')}"
    return compute_hash(key)


def load_checksums(path: Path) -> dict:
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Эмбеддинги (test_07)
# ---------------------------------------------------------------------------
def compute_embeddings_anomalies(
    df_words: pd.DataFrame,
    model_name: str = 'cointegrated/rubert-tiny2',
    min_threshold: float = 0.15,
    percentile: float = 0.95,
) -> pd.DataFrame:
    """
    Вычислить центроиды по категориям и найти слова-аномалии.
    Возвращает DataFrame с флагами (как embeddings_flags.parquet).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    words = df_words['Перевод (ru)'].astype(str).tolist()
    embeddings = model.encode(words, show_progress_bar=True, normalize_embeddings=True)

    df = df_words.copy()
    df['embedding'] = list(embeddings)

    centroids = (
        df.groupby('Категория')['embedding']
        .apply(lambda x: np.mean(np.array(x.tolist()), axis=0))
        .to_dict()
    )
    df['centroid'] = df['Категория'].map(centroids)

    def cosine_distance(row):
        emb = np.array(row['embedding']).reshape(1, -1)
        cent = np.array(row['centroid']).reshape(1, -1)
        return float(1 - cosine_similarity(emb, cent)[0][0])

    df['distance_to_center'] = df.apply(cosine_distance, axis=1)

    dynamic_threshold = max(min_threshold, df['distance_to_center'].quantile(percentile))
    anomalies = df[df['distance_to_center'] >= dynamic_threshold].copy()

    result = anomalies[['id', 'Перевод (ru)', 'Категория', 'distance_to_center']].copy()
    result['flag_type'] = 'embedding_anomaly'
    result = result.sort_values('distance_to_center', ascending=False).reset_index(drop=True)
    return result


# ---------------------------------------------------------------------------
# Загрузка словаря (как в test_06/test_07/test_08)
# ---------------------------------------------------------------------------
def load_words(path: Path) -> pd.DataFrame:
    df_raw = pd.read_excel(path, header=None)
    df_clean = df_raw.dropna(how='all').copy()
    mask_header = df_clean[0].astype(str).str.contains('id', case=False, na=False)
    header_idx = df_clean[mask_header].index[0]
    clean_columns = [str(col).replace('|', '').strip() for col in df_clean.loc[header_idx]]
    df_clean.columns = clean_columns
    df_data = df_clean[~df_clean['id'].astype(str).str.contains('id', case=False, na=False)].copy()
    df_data = df_data[~df_data['id'].astype(str).str.startswith('|')].copy()
    df_data = df_data[~df_data['id'].astype(str).str.startswith('-')].copy()
    for col in df_data.columns:
        df_data[col] = df_data[col].astype(str).str.replace('|', '', regex=False).str.strip()
        df_data[col] = df_data[col].replace(['nan', 'NaN', ''], np.nan)
    return df_data.dropna(how='all').reset_index(drop=True)