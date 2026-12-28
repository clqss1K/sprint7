def __init__(self):
    self.df = None
    self.tenge_df = None
    self.user_profile = None

def load_data_from_csv(self, filepath: str) -> pd.DataFrame:
    """Загрузка данных из CSV-файла"""
    self.df = pd.read_csv(filepath)
    return self.df

def load_data_from_sql(self, db_config: dict) -> pd.DataFrame:
    """Загрузка данных из базы данных PostgreSQL"""
    engine = create_engine(
        f"postgresql://{db_config['user']}:{db_config['password']}@"
        f"{db_config['host']}:{db_config['port']}/{db_config['dbname']}"
    )
    
    query = """
    SELECT 
        user_id,
        order_id,
        order_dt,
        order_ts,
        device_type_canonical,
        service_name,
        event_id,
        tickets_count,
        revenue,
        currency_code,
        operator_name,
        region_name,
        city_name,
        days_since_prev
    FROM afisha.purchases
    WHERE service_name != 'фильм'
        AND device_type_canonical IN ('desktop', 'mobile')
    ORDER BY user_id, order_ts
    """
    
    self.df = pd.read_sql(query, engine)
    return self.df

def load_currency_rates(self, filepath: str) -> pd.DataFrame:
    """Загрузка файла с курсами валют"""
    self.tenge_df = pd.read_csv(filepath)
    return self.tenge_df

def preprocess_data(self) -> pd.DataFrame:
    """Предобработка данных: приведение типов, конвертация валют, базовая очистка"""
    if self.df is None:
        raise ValueError("Данные не загружены. Сначала вызовите load_data_from_csv или load_data_from_sql")
    
    # Приведение дат к правильному типу
    self.df['order_dt'] = pd.to_datetime(self.df['order_dt'])
    self.df['order_ts'] = pd.to_datetime(self.df['order_ts'])
    
    # Проверка и удаление неявных дубликатов
    subset_cols = ['user_id', 'order_ts', 'device_type_canonical', 
                  'service_name', 'event_id', 'revenue']
    implicit_duplicates = self.df.duplicated(subset=subset_cols, keep=False)
    n_duplicates = implicit_duplicates.sum()
    print(f'Найдено строк с неявными дубликатами: {n_duplicates}')
    
    if n_duplicates > 0:
        self.df = self.df.drop_duplicates(subset=subset_cols, keep='first')
        print(f'Удалено неявных дубликатов: {n_duplicates} строк')
    
    # Исключение заказов с неположительной выручкой
    negative_revenue = self.df[self.df['revenue'] <= 0]
    print(f'Заказов с неположительной выручкой: {len(negative_revenue)}')
    
    if len(negative_revenue) > 0:
        self.df = self.df[self.df['revenue'] > 0].copy()
        print(f'Удалено заказов с revenue <= 0: {len(negative_revenue)} строк')
    
    # Загрузка курсов валют и конвертация
    if self.tenge_df is not None:
        self.tenge_df = self.tenge_df.rename(columns={'data': 'order_dt', 'curs': 'kzt_rate'})
        self.tenge_df['order_dt'] = pd.to_datetime(self.tenge_df['order_dt'], format='%Y-%m-%d')
        
        # Присоединяем курс к заказам
        self.df = self.df.merge(self.tenge_df, on='order_dt', how='left')
        
        # Создаем столбец revenue_rub
        is_kzt = self.df['currency_code'] == 'kzt'
        self.df['revenue_rub'] = self.df['revenue'].copy()
        self.df.loc[is_kzt, 'revenue_rub'] = (
            self.df.loc[is_kzt, 'revenue'] / 
            self.df.loc[is_kzt, 'nominal'] * 
            self.df.loc[is_kzt, 'kzt_rate']
        )
        
        # Удаляем временные столбцы
        self.df = self.df.drop(columns=['nominal', 'kzt_rate', 'cdx'], errors='ignore')
    else:
        # Если курсов нет, используем revenue как есть
        self.df['revenue_rub'] = self.df['revenue']
    
    # Фильтрация выбросов по 99 перцентилю
    p99 = self.df['revenue_rub'].quantile(0.99)
    rows_before = self.df.shape[0]
    self.df = self.df[self.df['revenue_rub'] <= p99].copy()
    rows_after = self.df.shape[0]
    print(f'Порог 99 перцентиля: {p99:.2f} руб.')
    print(f'Отфильтровано: {rows_before - rows_after} строк ({(rows_before - rows_after) / rows_before:.2%})')
    
    # Сокращение разрядности числовых столбцов
    for column in ['order_id', 'event_id', 'tickets_count']:
        self.df[column] = pd.to_numeric(self.df[column], downcast='integer')
    
    for column in ['revenue', 'revenue_rub', 'days_since_prev']:
        self.df[column] = pd.to_numeric(self.df[column], downcast='float')
    
    return self.df

def create_user_profile(self) -> pd.DataFrame:
    """Создание профиля пользователя"""
    if self.df is None:
        raise ValueError("Данные не предобработаны. Сначала вызовите preprocess_data")
    
    # Сортируем заказы по времени
    self.df = self.df.sort_values('order_ts')
    
    # Агрегируем заказы по каждому пользователю
    self.user_profile = self.df.groupby('user_id').agg(
        first_order_dt=('order_dt', 'min'),
        last_order_dt=('order_dt', 'max'),
        first_device=('device_type_canonical', 'first'),
        first_region=('region_name', 'first'),
        first_event_type=('event_type_main', 'first'),
        total_orders=('order_id', 'count'),
        avg_revenue_rub=('revenue_rub', 'mean'),
        avg_days_between=('days_since_prev', 'mean'),
    ).reset_index()
    
    # Бинарный признак возврата
    self.user_profile['is_two'] = (self.user_profile['total_orders'] >= 2).astype(int)
    
    # Создание сегментов по числу заказов
    def make_segment(n):
        if n == 1:
            return '1 заказ'
        elif n == 2:
            return '2 заказа'
        elif 3 <= n <= 4:
            return '3-4 заказа'
        else:
            return '5+ заказов'
    
    self.user_profile['segment'] = self.user_profile['total_orders'].apply(make_segment)
    
    print(f'Размер профиля: {self.user_profile.shape}')
    
    return self.user_profile

def calculate_retention_by_segments(self) -> dict:
    """Расчёт Retention по сегментам"""
    if self.user_profile is None:
        raise ValueError("Профиль не создан. Сначала вызовите create_user_profile")
    
    results = {}
    
    # По типу первого мероприятия
    event_stats = self.user_profile.groupby('first_event_type').agg(
        users=('is_two', 'count'),
        return_rate=('is_two', 'mean')
    ).reset_index()
    results['event_type'] = event_stats
    
    # По устройству первого заказа
    device_stats = self.user_profile.groupby('first_device').agg(
        users=('is_two', 'count'),
        return_rate=('is_two', 'mean')
    ).reset_index()
    results['device'] = device_stats
    
    # По региону первого заказа (топ-10)
    region_stats = self.user_profile.groupby('first_region').agg(
        users=('is_two', 'count'),
        return_rate=('is_two', 'mean')
    ).reset_index()
    region_stats = region_stats.sort_values('users', ascending=False).head(10)
    results['region_top10'] = region_stats
    
    return results

def test_hypotheses(self) -> dict:
    """Проверка гипотез"""
    if self.user_profile is None:
        raise ValueError("Профиль не создан. Сначала вызовите create_user_profile")
    
    results = {}
    
    # Гипотеза 1: спорт против концертов
    sport = self.user_profile.loc[self.user_profile['first_event_type'] == 'спорт', 'is_two']
    concerts = self.user_profile.loc[self.user_profile['first_event_type'] == 'концерты', 'is_two']
    
    sport_rate = sport.mean()
    concerts_rate = concerts.mean()
    diff = sport_rate - concerts_rate
    
    results['hypothesis_1'] = {
        'sport_rate': sport_rate,
        'concerts_rate': concerts_rate,
        'difference': diff,
        'sport_users': len(sport),
        'concerts_users': len(concerts)
    }
    
    # Гипотеза 2: зависимость доли возврата от размера региона
    region_stats = self.user_profile.groupby('first_region').agg(
        users=('is_two', 'count'),
        return_rate=('is_two', 'mean')
    ).sort_values('users', ascending=False)
    
    top10 = region_stats.head(10)
    rest = region_stats.tail(len(region_stats) - 10)
    
    correlation = region_stats['users'].corr(region_stats['return_rate'], method='spearman')
    
    results['hypothesis_2'] = {
        'top10_avg_return': top10['return_rate'].mean(),
        'rest_avg_return': rest['return_rate'].mean(),
        'spearman_correlation': correlation,
        'top10_regions': top10
    }
    
    return results

def correlation_analysis(self) -> dict:
    """Корреляционный анализ"""
    if self.user_profile is None:
        raise ValueError("Профиль не создан. Сначала вызовите create_user_profile")
    
    results = {}
    
    # Выбираем признаки профиля для анализа
    cols_for_corr = [
        'first_device', 'first_region', 'first_event_type',
        'avg_revenue_rub', 'avg_days_between', 'total_orders'
    ]
    
    # Интервальные (числовые) столбцы
    interval_cols = ['avg_revenue_rub', 'avg_days_between', 'total_orders']
    
    # Считаем матрицу корреляций phi_k для всего датасета
    phi_full = self.user_profile[cols_for_corr].phik_matrix(interval_cols=interval_cols)
    results['phi_full'] = phi_full
    
    # Корреляции с total_orders
    corr_with_orders = phi_full['total_orders'].drop('total_orders').sort_values(ascending=False)
    results['corr_with_orders'] = corr_with_orders
    
    # Категориализуем перекоc в total_orders: phi_k устойчивее к skew,
    # когда целевая числовая переменная разбита на категории (сегменты)
    cols_for_corr_seg = [
        'first_device', 'first_region', 'first_event_type',
        'avg_revenue_rub', 'avg_days_between', 'segment'
    ]
    interval_cols_seg = ['avg_revenue_rub', 'avg_days_between']
    
    phi_seg = self.user_profile[cols_for_corr_seg].phik_matrix(interval_cols=interval_cols_seg)
    results['phi_seg'] = phi_seg
    
    # Связь признаков профиля с числом заказов (через сегменты)
    corr_with_segment = phi_seg['segment'].drop('segment').sort_values(ascending=False)
    results['corr_with_segment'] = corr_with_segment
    
    return results