"""
LLM-валидация категорий через локальную модель qwen2.5:3b (Ollama).
Калибровка: прогон эталонных слов из gold_standard.csv → Precision & Recall.
Полный прогон: 196 слов из priority_list.csv.
Сохранение: обновляет priority_list.csv с сохранением всех флагов.
Запуск: python -m src.llm_check
"""
import sys
import time
import re
from pathlib import Path
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Пути
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if not (PROJECT_ROOT / 'data').exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT_DIR = DATA_DIR / 'output'
PRIORITY_PATH = OUTPUT_DIR / 'priority_list.csv'
GOLD_PATH = OUTPUT_DIR / 'gold_standard.csv'
LLM_FLAGS_PATH = OUTPUT_DIR / 'llm_flags.parquet'
PRIORITY_BACKUP_PATH = OUTPUT_DIR / 'priority_list_with_llm_backup.csv'

OLLAMA_URL = 'http://localhost:11434/api/generate'
MODEL_NAME = 'qwen2.5:3b'

# ---------------------------------------------------------------------------
# Системный промпт — задаёт роль и правило «по умолчанию Да»
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "Ты строгий, но справедливый лингвист-методист. "
    "Проверяешь словарь для детей с особенностями развития. "
    "Твоя задача — оценить только СМЫСЛОВОЕ соответствие слова категории. "
    "Часть речи НЕ проверяй — это делает другой метод. "
    "По умолчанию считай, что слово подходит к категории (Да). "
    "Говори «Нет» ТОЛЬКО при явной смысловой ошибке (например, «врач» в «Семье», "
    "«скатерть» в «Еде», «кресло-мешок» в «Игрушках»)."
)

# ---------------------------------------------------------------------------
# Промпт с few-shot (перебалансирован: 6 «Да» и 4 «Нет») + CoT
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = """Проверь, относится ли слово к указанной категории.
Сначала напиши ОДНО короткое предложение-обоснование, затем на новой строке ответь строго «Да» или «Нет».

Примеры:
- «вилка» в «Блюда» → Обоснование: вилка — столовый прибор, подходит к блюдам.
Да
- «яблоко» в «Еда» → Обоснование: яблоко — фрукт, это еда.
Да
- «стол» в «Мебель» → Обоснование: стол — предмет мебели.
Да
- «морковный суп» в «Еда» → Обоснование: суп — блюдо, это еда.
Да
- «два» в «Числа и формы» → Обоснование: два — число, относится к числам.
Да
- «библиотека» в «Места» → Обоснование: библиотека — общественное место.
Да
- «врач» в «Семья» → Обоснование: врач — это профессия, а не член семьи; должен быть в «Люди».
Нет
- «скатерть» в «Еда» → Обоснование: скатерть — предмет дома, а не еда; категория «Дом».
Нет
- «кресло-мешок» в «Игрушки и игры» → Обоснование: это мебель для сидения, а не игрушка; категория «Мебель».
Нет
- «тост» в «Блюда» → Обоснование: тост — это еда (хлеб), а не блюдо/посуда; категория «Еда».
Нет

Проверь:
Слово: «{word}»
Категория: «{category}»

Обоснование:"""

# ---------------------------------------------------------------------------
# Проверка Ollama
# ---------------------------------------------------------------------------
def check_ollama() -> bool:
    try:
        r = requests.get('http://localhost:11434/api/tags', timeout=5)
        r.raise_for_status()
        models = [m['name'] for m in r.json().get('models', [])]
        if not any(MODEL_NAME in m for m in models):
            print(f"[!] Модель {MODEL_NAME} не найдена. Установи: ollama pull {MODEL_NAME}")
            return False
        return True
    except requests.ConnectionError:
        print("[!] Ollama недоступна (http://localhost:11434). Запусти Ollama.")
        return False
    except Exception as e:
        print(f"[!] Ошибка проверки Ollama: {e}")
        return False

# ---------------------------------------------------------------------------
# Парсинг ответа модели — ищем последнее «Да» или «Нет»
# ---------------------------------------------------------------------------
def parse_llm_answer(raw: str) -> str:
    """Извлекает финальный вердикт из ответа с CoT."""
    if not raw:
        return 'Неясно'
    text = raw.strip().lower()
    # Ищем последнее вхождение «да» или «нет» как отдельного слова
    matches = re.findall(r'\b(да|нет)\b', text)
    if not matches:
        # Фоллбэк — если модель не использовала формат
        if 'да' in text:
            return 'Да'
        if 'нет' in text:
            return 'Нет'
        return f'Неясно: {raw[:60]}'
    last = matches[-1]
    return 'Да' if last == 'да' else 'Нет'

# ---------------------------------------------------------------------------
# Запрос к модели (с system-промптом и CoT)
# ---------------------------------------------------------------------------
def ask_llm(word: str, category: str) -> tuple[str, str]:
    """Возвращает (вердикт, сырой ответ)."""
    prompt = PROMPT_TEMPLATE.format(word=word, category=category)
    payload = {
        'model': MODEL_NAME,
        'system': SYSTEM_PROMPT,
        'prompt': prompt,
        'stream': False,
        'options': {
            'temperature': 0.0,
            'num_predict': 120,   # достаточно для обоснования + ответа
            'top_p': 0.9,
        },
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=60)
        r.raise_for_status()
        raw = r.json().get('response', '').strip()
        verdict = parse_llm_answer(raw)
        return verdict, raw
    except Exception as e:
        return f'Ошибка', str(e)

# ---------------------------------------------------------------------------
# Прогон списка слов через LLM (с кэшем)
# ---------------------------------------------------------------------------
def run_llm_on_list(df: pd.DataFrame, df_llm_cache: pd.DataFrame, label: str) -> pd.DataFrame:
    """Прогоняет df через LLM, пропуская уже проверенные слова из df_llm_cache."""
    checked_ids = set(df_llm_cache['id'].tolist()) if not df_llm_cache.empty else set()
    to_check = df[~df['id'].isin(checked_ids)].copy()

    if to_check.empty:
        print(f"  [{label}] Все слова уже проверены.")
        return df_llm_cache

    new_rows = []
    for idx, row in to_check.iterrows():
        word = row['Перевод (ru)']
        category = row['Категория']
        word_id = row['id']

        verdict, raw = ask_llm(word, category)
        is_anomaly = (verdict == 'Нет')

        new_rows.append({
            'id': word_id,
            'Перевод (ru)': word,
            'Категория': category,
            'llm_answer': verdict,
            'llm_reasoning': raw,
            'is_llm_anomaly': is_anomaly,
            'flag_type': 'llm_category_mismatch',
        })

        if (len(new_rows) % 5 == 0) or (len(new_rows) == len(to_check)):
            anomalies_so_far = sum(1 for r in new_rows if r['is_llm_anomaly'])
            print(f"  [{label}] Обработано: {len(new_rows)}/{len(to_check)} (аномалий: {anomalies_so_far})")

        time.sleep(0.2)

    df_new = pd.DataFrame(new_rows)
    return pd.concat([df_llm_cache, df_new], ignore_index=True)

# ---------------------------------------------------------------------------
# Основной пайплайн
# ---------------------------------------------------------------------------
def main():
    print('=' * 70)
    print('LLM-ВАЛИДАЦИЯ: КАЛИБРОВКА + ПОЛНЫЙ ПРОГОН')
    print('=' * 70)

    if not check_ollama():
        print('\n[!] Пропускаем — Ollama недоступна.')
        return

    # -----------------------------------------------------------------------
    # ШАГ 1: Калибровка на эталоне
    # -----------------------------------------------------------------------
    print('\n[ШАГ 1/3] Калибровка на gold_standard.csv')
    print('-' * 70)

    if not GOLD_PATH.exists():
        print(f"Скрипт ищет файл по пути: {GOLD_PATH.resolve()}")
        print(f"[!] Файл эталона не найден: {GOLD_PATH}")
        print("    Сначала создай его через test_10_gold_standard.ipynb")
        return

    df_gold = pd.read_csv(GOLD_PATH, encoding='utf-8-sig')
    print(f"  Загружено эталонных слов: {len(df_gold)}")

    # Приводим к формату, который ожидает run_llm_on_list
    df_gold_for_llm = df_gold.rename(columns={
        'Код карточки': 'id',
        'Перевод (ru)': 'Перевод (ru)',
        'Текущая категория': 'Категория',
    })[['id', 'Перевод (ru)', 'Категория']].copy()

    df_llm_empty = pd.DataFrame(columns=['id', 'Перевод (ru)', 'Категория',
                                          'llm_answer', 'llm_reasoning',
                                          'is_llm_anomaly', 'flag_type'])
    df_llm_gold = run_llm_on_list(df_gold_for_llm, df_llm_empty, 'Эталон')

    # В df_gold должна быть колонка is_anomaly (ground truth)
    tp = int(((df_llm_gold['is_llm_anomaly'] == True) & (df_gold['is_anomaly'] == True)).sum())
    fp = int(((df_llm_gold['is_llm_anomaly'] == True) & (df_gold['is_anomaly'] == False)).sum())
    fn = int(((df_llm_gold['is_llm_anomaly'] == False) & (df_gold['is_anomaly'] == True)).sum())
    tn = int(((df_llm_gold['is_llm_anomaly'] == False) & (df_gold['is_anomaly'] == False)).sum())

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    accuracy = (tp + tn) / len(df_llm_gold) if len(df_llm_gold) > 0 else 0

    print(f"\n  РЕЗУЛЬТАТ КАЛИБРОВКИ:")
    print(f"    Accuracy:  {accuracy:.0%}")
    print(f"    Precision: {precision:.0%}  (сколько из помеченных — реально аномалии)")
    print(f"    Recall:    {recall:.0%}  (сколько аномалий поймано)")
    print(f"    TP={tp} FP={fp} FN={fn} TN={tn}")

    # Целевые пороги
    if recall < 0.7 or precision < 0.6:
        print("\n  ⚠️  Качество низкое. Скорректируй промпт или добавь примеры.")
    else:
        print(f"\n  ✅ Качество приемлемо. Продолжаем.")

    # -----------------------------------------------------------------------
    # ШАГ 2: Полный прогон priority_list.csv
    # -----------------------------------------------------------------------
    print('\n[ШАГ 2/3] Полный прогон priority_list.csv (201 слово)')
    print('-' * 70)

    if not PRIORITY_PATH.exists():
        print(f"[!] Файл не найден: {PRIORITY_PATH}")
        print("    Сначала запусти: python -m src.clean_dictionary")
        return

    df_priority = pd.read_csv(PRIORITY_PATH, encoding='utf-8-sig')
    print(f"  Загружено слов на проверку: {len(df_priority)}")

    # Бэкап текущего priority_list
    df_priority.to_csv(PRIORITY_BACKUP_PATH, index=False, encoding='utf-8-sig')
    print(f"  Бэкап сохранён: {PRIORITY_BACKUP_PATH.name}")

    # Загружаем кэш LLM (если есть)
    if LLM_FLAGS_PATH.exists():
        df_llm_cache = pd.read_parquet(LLM_FLAGS_PATH)
        print(f"  Кэш LLM: {len(df_llm_cache)} слов уже проверено")
    else:
        df_llm_cache = pd.DataFrame(columns=['id', 'Перевод (ru)', 'Категория',
                                              'llm_answer', 'llm_reasoning',
                                              'is_llm_anomaly', 'flag_type'])

    # Прогоняем все слова (с учётом кэша)
    df_llm_full = run_llm_on_list(df_priority, df_llm_cache, 'Полный')

    # Сохраняем полный кэш LLM
    df_llm_full.to_parquet(LLM_FLAGS_PATH, index=False, engine='pyarrow')
    print(f"\n  [OK] Сохранено: {LLM_FLAGS_PATH.name} ({len(df_llm_full)} записей)")

    # -----------------------------------------------------------------------
    # ШАГ 3: Обновление priority_list.csv с сохранением всех флагов
    # -----------------------------------------------------------------------
    print('\n[ШАГ 3/3] Обновление priority_list.csv')
    print('-' * 70)

    anomaly_ids = set(df_llm_full[df_llm_full['is_llm_anomaly'] == True]['id'].tolist())
    df_priority['is_llm'] = df_priority['id'].isin(anomaly_ids)

    flag_cols = [c for c in ['is_heuristic', 'is_embedding', 'is_llm'] if c in df_priority.columns]
    df_priority['n_methods'] = df_priority[flag_cols].sum(axis=1)

    def get_methods(row):
        methods = []
        if row.get('is_heuristic'): methods.append('Эвристика')
        if row.get('is_embedding'): methods.append('Эмбеддинг')
        if row.get('is_llm'): methods.append('LLM')
        return ' + '.join(methods) if methods else 'Нет'

    df_priority['Методы'] = df_priority.apply(get_methods, axis=1)
    df_priority = df_priority.sort_values(['n_methods', 'Перевод (ru)'], ascending=[False, True])
    df_priority.to_csv(PRIORITY_PATH, index=False, encoding='utf-8-sig')
    print(f"  [OK] Обновлён: {PRIORITY_PATH.name}")

    # -----------------------------------------------------------------------
    # ИТОГ
    # -----------------------------------------------------------------------
    print('\n' + '=' * 70)
    print('ИТОГ LLM-ПРОВЕРКИ')
    print('=' * 70)
    total_llm = len(df_llm_full)
    anomalies_llm = int(df_llm_full['is_llm_anomaly'].sum())
    print(f"  Проверено LLM:        {total_llm}")
    print(f"  Найдено аномалий:     {anomalies_llm} ({anomalies_llm/max(total_llm,1)*100:.1f}%)")
    print(f"  Recall на эталоне:    {recall:.0%} ({tp}/{tp + fn})")
    print(f"  Precision на эталоне: {precision:.0%}")

    print('\nРаспределение по приоритетам (после LLM):')
    for n in sorted(df_priority['n_methods'].unique(), reverse=True):
        cnt = int((df_priority['n_methods'] == n).sum())
        icon = ['🟢', '🟡', '🟠', '🔴'][min(int(n), 3)]
        print(f"  {icon} {n} метод(ов): {cnt} слов")

    print('\n[OK] Готово. Откройте Streamlit UI для ревью:')
    print('     streamlit run src/ui/words_review.py')

if __name__ == '__main__':
    main()