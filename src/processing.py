import os

import pandas as pd
import numpy as np
from dotenv import load_dotenv
from sqlalchemy import create_engine
import phik  # регистрирует метод DataFrame.phik_matrix


class DataProcessor:
    """Загрузка, предобработка и анализ данных Яндекс Афиши."""

    def __init__(self):
        self.df = None
        self.tenge_df = None
        self.user_profile = None

    # ------------------------------------------------------------------
    # Задача 3.1: загрузка и предобработка
    # ------------------------------------------------------------------
    def load_data_from_csv(self, path):
        """Загрузка сырой выгрузки заказов из CSV."""
        self.df = pd.read_csv(path)
        self.df['order_dt'] = pd.to_datetime(self.df['order_dt'])
        self.df['order_ts'] = pd.to_datetime(self.df['order_ts'])
        return self.df

    def load_data_from_sql(self):
        """Загрузка заказов из PostgreSQL. Доступы берутся из .env."""
        load_dotenv()
        engine = create_engine(
            'postgresql://{user}:{pwd}@{host}:{port}/{db}'.format(
                user=os.getenv('DB_USER'),
                pwd=os.getenv('DB_PASSWORD'),
                host=os.getenv('DB_HOST'),
                port=os.getenv('DB_PORT'),
                db=os.getenv('DB_NAME'),
            )
        )
        query = """
        SELECT
            p.user_id, p.order_id, p.order_dt, p.order_ts,
            p.device_type_canonical, p.service_name, p.event_id,
            p.tickets_count, p.revenue, p.currency_code,
            p.operator_name, r.region_name, c.city_name,
            p.days_since_prev, e.event_type_main, e.event_name
        FROM afisha.purchases AS p
        INNER JOIN afisha.events AS e ON p.event_id = e.event_id
        LEFT JOIN afisha.city AS c ON e.city_id = c.city_id
        LEFT JOIN afisha.regions AS r ON c.region_id = r.region_id
        WHERE p.device_type_canonical IN ('mobile', 'desktop')
          AND e.event_type_main != 'фильм'
        """
        self.df = pd.read_sql_query(query, con=engine)
        self.df['order_dt'] = pd.to_datetime(self.df['order_dt'])
        self.df['order_ts'] = pd.to_datetime(self.df['order_ts'])
        return self.df

    def load_currency_rates(self, source):
        """Загрузка файла с курсами тенге (локальный путь или URL)."""
        self.tenge_df = pd.read_csv(source)
        self.tenge_df = self.tenge_df.rename(
            columns={'data': 'order_dt', 'curs': 'kzt_rate'}
        )
        self.tenge_df['order_dt'] = pd.to_datetime(
            self.tenge_df['order_dt'], format='%Y-%m-%d'
        )
        return self.tenge_df

    def preprocess(self):
        """Типы, чистка, конвертация валют, фильтр по перцентилю."""
        if self.df is None:
            raise ValueError('Сначала загрузите данные.')

        # 1. Неявные дубликаты по содержательным полям заказа
        subset_cols = [
            'user_id', 'order_ts', 'device_type_canonical',
            'service_name', 'event_id', 'revenue',
        ]
        n_dup = self.df.duplicated(subset=subset_cols, keep=False).sum()
        if n_dup > 0:
            self.df = self.df.drop_duplicates(subset=subset_cols, keep='first')
        print(f'Удалено неявных дубликатов: {n_dup}')

        # 2. Возвраты и невозможные значения выручки
        n_neg = (self.df['revenue'] <= 0).sum()
        self.df = self.df[self.df['revenue'] > 0].copy()
        print(f'Удалено заказов с revenue <= 0: {n_neg}')

        # 3. Конвертация тенге в рубли
        if self.tenge_df is not None:
            self.df = self.df.merge(self.tenge_df, on='order_dt', how='left')
            is_kzt = self.df['currency_code'] == 'kzt'
            if self.df.loc[is_kzt, 'kzt_rate'].isna().any():
                self.df = self.df.sort_values('order_ts')
                self.df['kzt_rate'] = self.df['kzt_rate'].ffill().bfill()
                self.df = self.df.sort_index()
            self.df['revenue_rub'] = self.df['revenue'].copy()
            self.df.loc[is_kzt, 'revenue_rub'] = (
                self.df.loc[is_kzt, 'revenue']
                / self.df.loc[is_kzt, 'nominal']
                * self.df.loc[is_kzt, 'kzt_rate']
            )
            self.df = self.df.drop(
                columns=['nominal', 'kzt_rate', 'cdx'], errors='ignore'
            )
        else:
            self.df['revenue_rub'] = self.df['revenue']

        # 4. Выбросы выручки по 99 перцентилю
        p99 = self.df['revenue_rub'].quantile(0.99)
        before = self.df.shape[0]
        self.df = self.df[self.df['revenue_rub'] <= p99].copy()
        print(f'Порог 99 перцентиля: {p99:.2f} руб.')
        print(f'Удалено по перцентилю: {before - self.df.shape[0]}')

        # 5. Разрядность числовых столбцов
        for col in ['order_id', 'event_id', 'tickets_count']:
            self.df[col] = pd.to_numeric(self.df[col], downcast='integer')
        for col in ['revenue', 'revenue_rub', 'days_since_prev']:
            self.df[col] = pd.to_numeric(self.df[col], downcast='float')

        return self.df

    # ------------------------------------------------------------------
    # Задача 3.2: профиль, retention, гипотезы, корреляции
    # ------------------------------------------------------------------
    def create_user_profile(self):
        """Профиль пользователя, признак возврата и сегменты."""
        if self.df is None:
            raise ValueError('Сначала выполните preprocess.')

        self.df = self.df.sort_values('order_ts')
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

        self.user_profile['is_two'] = (
            self.user_profile['total_orders'] >= 2
        ).astype(int)

        def make_segment(n):
            if n == 1:
                return '1 заказ'
            elif n == 2:
                return '2 заказа'
            elif 3 <= n <= 4:
                return '3-4 заказа'
            else:
                return '5+ заказов'

        self.user_profile['segment'] = (
            self.user_profile['total_orders'].apply(make_segment)
        )
        return self.user_profile

    def get_retention_by_segments(self):
        """Доля вернувшихся по признакам первого заказа."""
        if self.user_profile is None:
            raise ValueError('Сначала создайте профиль.')

        def _ret(col):
            return (
                self.user_profile.groupby(col)
                .agg(users=('is_two', 'count'), return_rate=('is_two', 'mean'))
                .reset_index()
            )

        region = _ret('first_region').sort_values('users', ascending=False)
        return {
            'event_type': _ret('first_event_type'),
            'device': _ret('first_device'),
            'region_top10': region.head(10),
        }

    def test_hypotheses(self):
        """Проверка двух продуктовых гипотез."""
        if self.user_profile is None:
            raise ValueError('Сначала создайте профиль.')

        up = self.user_profile
        sport = up.loc[up['first_event_type'] == 'спорт', 'is_two']
        concerts = up.loc[up['first_event_type'] == 'концерты', 'is_two']

        region_stats = (
            up.groupby('first_region')
            .agg(users=('is_two', 'count'), return_rate=('is_two', 'mean'))
            .sort_values('users', ascending=False)
        )
        top10 = region_stats.head(10)
        rest = region_stats.tail(len(region_stats) - 10)
        spearman = region_stats['users'].corr(
            region_stats['return_rate'], method='spearman'
        )

        return {
            'hypothesis_1': {
                'sport_rate': sport.mean(),
                'concerts_rate': concerts.mean(),
                'difference': sport.mean() - concerts.mean(),
                'sport_users': len(sport),
                'concerts_users': len(concerts),
            },
            'hypothesis_2': {
                'top10_avg_return': top10['return_rate'].mean(),
                'rest_avg_return': rest['return_rate'].mean(),
                'spearman_correlation': spearman,
            },
        }

    def correlation_analysis(self):
        """Матрицы phi_k: по сырым заказам и через сегменты."""
        if self.user_profile is None:
            raise ValueError('Сначала создайте профиль.')

        up = self.user_profile
        cols_full = [
            'first_device', 'first_region', 'first_event_type',
            'avg_revenue_rub', 'avg_days_between', 'total_orders',
        ]
        phi_full = up[cols_full].phik_matrix(
            interval_cols=['avg_revenue_rub', 'avg_days_between', 'total_orders']
        )

        cols_seg = [
            'first_device', 'first_region', 'first_event_type',
            'avg_revenue_rub', 'avg_days_between', 'segment',
        ]
        phi_seg = up[cols_seg].phik_matrix(
            interval_cols=['avg_revenue_rub', 'avg_days_between']
        )

        return {
            'phi_full': phi_full,
            'corr_with_orders': (
                phi_full['total_orders'].drop('total_orders')
                .sort_values(ascending=False)
            ),
            'phi_seg': phi_seg,
            'corr_with_segment': (
                phi_seg['segment'].drop('segment')
                .sort_values(ascending=False)
            ),
        }