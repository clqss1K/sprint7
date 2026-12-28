from src.processing import DataProcessor


def build_report(processor, retention, hypotheses, corr):
    up = processor.user_profile
    h1 = hypotheses['hypothesis_1']
    h2 = hypotheses['hypothesis_2']
    cs = corr['corr_with_segment']

    lines = []
    lines.append('=== ИТОГОВЫЙ ОТЧЁТ: лояльность пользователей Яндекс Афиши ===')
    lines.append('')
    lines.append('Данные после предобработки:')
    lines.append(f'  Заказов: {processor.df.shape[0]}')
    lines.append(f'  Пользователей: {up.shape[0]}')
    lines.append(f'  Доля вернувшихся (2+ заказа): {up["is_two"].mean():.2%}')
    lines.append('')
    lines.append('Точки входа по первому заказу (возврат выше среднего):')
    ev = retention['event_type'].sort_values('return_rate', ascending=False)
    for _, r in ev.head(3).iterrows():
        lines.append(f'  {r["first_event_type"]}: {r["return_rate"]:.1%} (n={r["users"]})')
    lines.append('')
    lines.append('Гипотеза 1 (спорт чаще концертов возвращается):')
    lines.append(f'  Спорт {h1["sport_rate"]:.2%} против концертов {h1["concerts_rate"]:.2%}')
    concl_1 = 'НЕ подтверждается' if h1['difference'] < 0 else 'подтверждается'
    lines.append(f'  Вывод: {concl_1}')
    lines.append('')
    lines.append('Гипотеза 2 (в крупных регионах возврат выше):')
    lines.append(f'  Топ-10 регионов: {h2["top10_avg_return"]:.2%}, остальные: {h2["rest_avg_return"]:.2%}')
    lines.append(f'  Корреляция Спирмена: {h2["spearman_correlation"]:.3f}')
    lines.append('')
    lines.append('Корреляция признаков с числом заказов (phi_k, через сегменты):')
    for name, val in cs.items():
        lines.append(f'  {name}: {val:.3f}')
    lines.append('')
    lines.append('Рекомендации маркетингу:')
    lines.append('  1. Усиливать привлечение через концерты и театр.')
    lines.append('  2. Тестировать таргетинг на desktop: возврат выше, чем mobile.')
    lines.append('  3. Опора на Каменевский регион и Североярскую область.')
    lines.append('  4. Триггерные коммуникации в первые 7-14 дней после 1 заказа.')
    lines.append('  5. Отдельная проверка гипотез по спорту и нишевым жанрам.')
    return '\n'.join(lines)


def main():
    processor = DataProcessor()

    # Загрузка (CSV быстрее и не требует сети; при желании - load_data_from_sql)
    processor.load_data_from_csv('data/afisha_orders.csv')
    processor.load_currency_rates('data/final_tickets_tenge_df.csv')

    processor.preprocess()
    processor.create_user_profile()

    retention = processor.get_retention_by_segments()
    hypotheses = processor.test_hypotheses()
    corr = processor.correlation_analysis()

    print(build_report(processor, retention, hypotheses, corr))


if __name__ == '__main__':
    main()