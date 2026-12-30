import numpy as np
import pandas as pd
import plotly.express as px


REQUIRED_COLUMNS = ('transacao_id', 'data', 'valor', 'categoria')
COLUMN_ALIASES = {
    'pedido_id': 'transacao_id',
    'receita': 'valor',
}
COMPLETED_STATUSES = ('concluido', 'concluído')


def normalize_columns(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip().str.lower()
    rename_map = {
        alias: canonical
        for alias, canonical in COLUMN_ALIASES.items()
        if alias in df.columns and canonical not in df.columns
    }
    return df.rename(columns=rename_map)


def has_pix_data(df):
    return 'tipo' in df.columns


def is_orders_dataset(df):
    return any(column in df.columns for column in ('status', 'canal', 'produto'))


def filter_by_category(df, categories=None):
    if not categories:
        return df.copy()
    normalized = {
        str(category).strip().capitalize()
        for category in categories
        if str(category).strip()
    }
    if not normalized:
        return df.copy()
    return df[df['categoria'].isin(normalized)].copy()


def clean_data(df):
    df = normalize_columns(df)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {', '.join(missing)}.")
    if 'status' in df.columns:
        status = df['status'].astype('string').str.strip().str.lower()
        df = df[status.isin(COMPLETED_STATUSES).fillna(False)].copy()
    df['data'] = pd.to_datetime(df['data'], errors='coerce')
    df['valor'] = pd.to_numeric(df['valor'], errors='coerce')
    df['categoria'] = (
        df['categoria'].astype('string').str.strip().str.capitalize().replace('', pd.NA)
    )
    df = df.dropna(subset=list(REQUIRED_COLUMNS))
    valid_values = df['valor'].gt(0) & np.isfinite(df['valor'])
    df = df[valid_values].drop_duplicates(subset='transacao_id').copy()
    df['mes'] = df['data'].dt.strftime('%Y-%m')
    return df


def summarize(df):
    return {'transacoes': len(df), 'volume_brl': round(float(df['valor'].sum()), 2),
            'ticket_medio_brl': round(float(df['valor'].mean()), 2)}


def by_category(df):
    return df.groupby('categoria')['valor'].sum().sort_values(ascending=False).round(2)


def by_month(df):
    return df.groupby('mes')['valor'].agg(['sum', 'count']).round(2).rename(columns={'sum':'volume_brl','count':'transacoes'})


def pix_by_month(df):
    pix = df['tipo'].astype('string').str.strip().str.lower().eq('pix').fillna(False)
    return df.assign(pix=pix).groupby('mes')['pix'].mean().mul(100).round(2)


def by_column(df, column):
    if column not in df.columns:
        raise ValueError(f"Coluna '{column}' não está disponível neste dataset.")
    return (
        df.groupby(column)['valor']
        .agg(['sum', 'count'])
        .round(2)
        .rename(columns={'sum': 'volume_brl', 'count': 'transacoes'})
        .sort_values('volume_brl', ascending=False)
    )


def create_charts(df):
    value_label = 'Receita' if is_orders_dataset(df) else 'Volume'
    categories = by_category(df).reset_index()
    monthly = by_month(df).reset_index()
    return (
        px.bar(
            categories,
            x='categoria',
            y='valor',
            title=f'{value_label} por categoria (R$)',
            labels={'categoria': 'Categoria', 'valor': f'{value_label} (R$)'},
        ),
        px.line(
            monthly,
            x='mes',
            y='volume_brl',
            markers=True,
            title=f'{value_label} mensal (R$)',
            labels={'mes': 'Mês', 'volume_brl': f'{value_label} (R$)'},
        ),
    )
