"""
Оркестратор пайплайна очистки словаря.
Запускает морфологию, эмбеддинги, хеши и сохраняет флаги в data/output/.
Генерирует priority_list.csv без учета волонтерских замечаний.
"""

import sys
from pathlib import Path

import pandas as pd

# Добавляем корень проекта в пути
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.validation_rules import (
    check_morphology,
    compute_composite_hash,
    compute_embeddings_anomalies,
    compute_hash,
    load_words,
    normalize_text,
)

DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT_DIR = DATA_DIR / 'output'
WORDS_PATH = DATA_DIR / 'words_export.xlsx'
CHECKSUMS_PATH = OUTPUT_DIR / 'checksums.json'
PRIORITY_PATH = OUTPUT_DIR / 'priority_list.csv'


def run_morphology(df: pd.DataFrame) -> pd.DataFrame:
    """Прогнать словарь через pymorphy3, вернуть флаги."""
    flags = []
    for _, row in df.iterrows():
        res = check_morphology(row['Перевод (ru)'], row['Часть речи'])
        if res['is_error']:
            flags.append({
                'id': row['id'],
                'Перевод (ru)': row['Перевод (ru)'],
                'Категория': row['Категория'],
                'Часть речи (словарь)': row['Часть речи'],
                'Часть речи (pymorphy3)': res['actual_pos'],
                'flag_type': 'morphology_mismatch',
            })
    return pd.DataFrame(flags)


def run_hashes(df: pd.DataFrame) -> pd.DataFrame:
    """Добавить хеш-колонки и сохранить checksums.json."""
    df = df.copy()
    df['Перевод_norm'] = df['Перевод (ru)'].apply(normalize_text)
    df['hash_norm'] = df['Перевод_norm'].apply(compute_hash)
    df['hash_composite'] = df.apply(compute_composite_hash, axis=1)

    # Контрольная сумма всего DataFrame
    csv_data = df.to_csv(index=False, columns=sorted(df.columns))
    checksum = compute_hash(csv_data)
    checksums = {
        'df_words': {
            'checksum': checksum,
            'rows': len(df),
            'cols': len(df.columns),
        },
    }
    CHECKSUMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKSUMS_PATH, 'w', encoding='utf-8') as f:
        import json
        json.dump(checksums, f, ensure_ascii=False, indent=2)

    return df[['id', 'Перевод (ru)', 'hash_norm', 'hash_composite']]


def create_priority_list(df_words: pd.DataFrame, df_heur: pd.DataFrame, df_emb: pd.DataFrame):
    """Создать priority_list.csv на основе 2 методов (без волонтёра)."""
    # Нормализуем ключи для надежного слияния
    df_words['key'] = df_words['Перевод (ru)'].astype(str).str.lower().str.strip()
    df_heur['key'] = df_heur['Перевод (ru)'].astype(str).str.lower().str.strip()
    df_emb['key'] = df_emb['Перевод (ru)'].astype(str).str.lower().str.strip()

    # Создаем мастер-таблицу
    df_master = df_words[['id', 'Перевод (ru)', 'Категория', 'Часть речи', 'key']].copy()
    
    # Проставляем булевы флаги (только 2 метода)
    df_master['is_heuristic'] = df_master['key'].isin(df_heur['key'])
    df_master['is_embedding'] = df_master['key'].isin(df_emb['key'])
    
    # Считаем количество методов (максимум 2)
    df_master['n_methods'] = df_master[['is_heuristic', 'is_embedding']].sum(axis=1)
    
    # Убираем технический ключ
    df_master = df_master.drop(columns=['key'])
    
    # Добавляем колонку "Методы" для наглядности
    def get_methods(row):
        methods = []
        if row['is_heuristic']: methods.append('Эвристика')
        if row['is_embedding']: methods.append('Эмбеддинг')
        return ' + '.join(methods) if methods else 'Нет'
    
    df_master['Методы'] = df_master.apply(get_methods, axis=1)
    
    # Сортируем: сначала слова с большим количеством методов
    df_master = df_master.sort_values(['n_methods', 'Перевод (ru)'], ascending=[False, True])
    
    # Сохраняем только помеченные слова (n_methods >= 1)
    df_flagged = df_master[df_master['n_methods'] >= 1].copy()
    df_flagged.to_csv(PRIORITY_PATH, index=False, encoding='utf-8-sig')
    
    return df_flagged


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f'Загрузка словаря: {WORDS_PATH}')
    df = load_words(WORDS_PATH)
    print(f'  Строк: {len(df)}')

    # 1. Морфология
    print('\n[1/3] Морфология (pymorphy3)...')
    morph_flags = run_morphology(df)
    print(f'  Найдено расхождений: {len(morph_flags)}')

    # 2. Эмбеддинги
    print('\n[2/3] Эмбеддинги (rubert-tiny2)...')
    emb_flags = compute_embeddings_anomalies(df)
    print(f'  Найдено аномалий: {len(emb_flags)}')

    # 3. Хеши
    print('\n[3/3] Хеши...')
    hash_df = run_hashes(df)
    print(f'  Уникальных hash_norm: {hash_df["hash_norm"].nunique()}')

    # Сохранение флагов
    morph_path = OUTPUT_DIR / 'heuristics_flags.parquet'
    emb_path = OUTPUT_DIR / 'embeddings_flags.parquet'

    # Допишем морфологию к существующим эвристикам
    if morph_path.exists():
        existing = pd.read_parquet(morph_path)
        morph_flags = pd.concat([existing, morph_flags], ignore_index=True).drop_duplicates()
    morph_flags.to_parquet(morph_path, index=False, engine='pyarrow')
    print(f'\n[OK] Сохранено: {morph_path} ({len(morph_flags)} записей)')

    emb_flags.to_parquet(emb_path, index=False, engine='pyarrow')
    print(f'[OK] Сохранено: {emb_path} ({len(emb_flags)} записей)')

    print(f'[OK] Сохранено: {CHECKSUMS_PATH}')

    # 4. Генерация priority_list.csv 
    print('\n[4/4] Генерация priority_list.csv (2 метода)...')
    df_priority = create_priority_list(df, morph_flags, emb_flags)
    print(f'  Всего слов в списке: {len(df_priority)}')
    print(f'  🔴 Критичный (2 метода): {(df_priority["n_methods"] == 2).sum()}')
    print(f'  🟡 Средний (1 метод): {(df_priority["n_methods"] == 1).sum()}')
    print(f'[OK] Сохранено: {PRIORITY_PATH}')


if __name__ == '__main__':
    main()