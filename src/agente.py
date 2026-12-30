import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from src.analise import (
    by_category,
    by_column,
    by_month,
    filter_by_category,
    has_pix_data,
    is_orders_dataset,
    pix_by_month,
    summarize,
)

load_dotenv()


def _resolve_scope(df, category):
    if category is None or not str(category).strip():
        return df, None
    scoped = filter_by_category(df, [category])
    if scoped.empty:
        available = sorted(df['categoria'].dropna().unique().tolist())
        return None, {
            'erro': f"Categoria '{category}' não encontrada nos dados ativos.",
            'categorias_disponiveis': available,
        }
    return scoped, None


def extract_tools_used(messages):
    calls = []
    for message in messages:
        for call in getattr(message, 'tool_calls', None) or []:
            calls.append({
                'name': call.get('name', ''),
                'args': call.get('args', {}),
            })
    return calls


def create_data_agent(df):
    @tool
    def indicators(category: str | None = None) -> dict:
        """Retorna total de pedidos/transações, receita/volume total e ticket médio em reais.

        Use o argumento opcional category para filtrar por uma categoria específica.
        """
        scoped, error = _resolve_scope(df, category)
        if error:
            return error
        return summarize(scoped)

    @tool
    def categories() -> dict:
        """Retorna a receita/volume total em reais por categoria."""
        return by_category(df).to_dict()

    @tool
    def months(category: str | None = None) -> dict:
        """Retorna receita/volume em reais e quantidade de pedidos/transações por mês.

        Use o argumento opcional category para filtrar por uma categoria específica.
        """
        scoped, error = _resolve_scope(df, category)
        if error:
            return error
        return by_month(scoped).to_dict(orient='index')

    @tool
    def pix_share(category: str | None = None) -> dict:
        """Retorna o percentual das transações feitas por Pix em cada mês.

        Use o argumento opcional category para filtrar por uma categoria específica.
        """
        scoped, error = _resolve_scope(df, category)
        if error:
            return error
        return pix_by_month(scoped).to_dict()

    @tool
    def channels(category: str | None = None) -> dict:
        """Retorna receita em reais e quantidade de pedidos por canal de venda."""
        scoped, error = _resolve_scope(df, category)
        if error:
            return error
        return by_column(scoped, 'canal').to_dict(orient='index')

    @tool
    def cities(category: str | None = None) -> dict:
        """Retorna receita em reais e quantidade de pedidos por cidade."""
        scoped, error = _resolve_scope(df, category)
        if error:
            return error
        return by_column(scoped, 'cidade').to_dict(orient='index')

    @tool
    def products(category: str | None = None, limit: int = 10) -> dict:
        """Retorna os produtos com maior receita em reais e quantidade de pedidos."""
        scoped, error = _resolve_scope(df, category)
        if error:
            return error
        top_n = max(1, min(int(limit), 50))
        return by_column(scoped, 'produto').head(top_n).to_dict(orient='index')

    tools = [indicators, categories, months]
    subject = 'pedidos e receita' if is_orders_dataset(df) else 'transações e volume financeiro'
    system_prompt = (
        f'Você é um analista de dados especializado em {subject}. Responda em português. '
        'Escolha e consulte as ferramentas disponíveis antes de fazer afirmações numéricas. '
        'Cite números, períodos e unidades; não invente dados. '
        'Diferencie observação de hipótese e informe limitações. '
        'Não faça recomendações individuais de crédito.'
    )
    if has_pix_data(df):
        tools.append(pix_share)
    else:
        system_prompt += (
            ' Este dataset não possui a coluna de meio de pagamento ("tipo"), '
            'portanto a análise de participação de Pix não está disponível.'
        )
    if 'canal' in df.columns:
        tools.append(channels)
    if 'cidade' in df.columns:
        tools.append(cities)
    if 'produto' in df.columns:
        tools.append(products)
    if 'status' in df.columns:
        system_prompt += (
            ' Os dados já foram filtrados para considerar apenas registros com status concluído.'
        )

    return create_agent(
        model=ChatOpenAI(
            model=os.getenv('OPENROUTER_MODEL', 'openrouter/free'),
            api_key=os.environ['OPENROUTER_API_KEY'],
            base_url='https://openrouter.ai/api/v1',
        ),
        tools=tools,
        system_prompt=system_prompt
    )
