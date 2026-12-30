import hashlib
import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agente import create_data_agent, extract_tools_used
from src.analise import (
    clean_data,
    create_charts,
    filter_by_category,
    has_pix_data,
    is_orders_dataset,
    summarize,
)

st.set_page_config(page_title="Assistente de análise", layout="wide")
st.title("Assistente inteligente de análise de dados")
st.caption("Demonstração educacional • use somente dados fictícios")
uploaded_file = st.file_uploader("CSV no formato da aula", type="csv")
content = (
    uploaded_file.getvalue()
    if uploaded_file
    else Path(__file__).with_name("transacoes.csv").read_bytes()
)
try:
    df = clean_data(pd.read_csv(io.BytesIO(content)))
    if df.empty or "cliente_id" not in df.columns:
        raise ValueError("Dados vazios ou colunas ausentes.")
except (ValueError, KeyError, AttributeError, pd.errors.ParserError) as e:
    st.error(f"CSV incompatível: {e}")
    st.stop()

if "status" in df.columns:
    st.caption("Exibindo apenas pedidos com status concluído.")
if not has_pix_data(df):
    st.caption("Percentual de Pix indisponível: coluna 'tipo' ausente neste CSV.")

available_categories = sorted(df["categoria"].dropna().unique().tolist())
selected_categories = st.multiselect(
    "Filtrar por categoria",
    options=available_categories,
    placeholder="Todas as categorias",
)
filtered_df = filter_by_category(df, selected_categories)

orders_mode = is_orders_dataset(df)
count_label = "Pedidos" if orders_mode else "Transações"
total_label = "Receita total (R$)" if orders_mode else "Volume (R$)"

summary = summarize(filtered_df)
transactions_column, volume_column, average_column = st.columns(3)
transactions_column.metric(count_label, summary["transacoes"])
volume_column.metric(total_label, f"{summary['volume_brl']:,.2f}")
average_column.metric("Ticket médio (R$)", f"{summary['ticket_medio_brl']:,.2f}")

category_fig, monthly_fig = create_charts(filtered_df)
monthly_column, category_column = st.columns(2)
with monthly_column:
    st.plotly_chart(monthly_fig, width="stretch")
with category_column:
    st.plotly_chart(category_fig, width="stretch")

st.subheader("Converse com seus dados")
if selected_categories:
    st.caption(
        f"Conversa filtrada por categoria: {', '.join(selected_categories)}."
    )
if not os.getenv("OPENROUTER_API_KEY"):
    st.info("Configure OPENROUTER_API_KEY no terminal para ativar o agente.")
    st.stop()


def render_tools_used(tools_used):
    if not tools_used:
        return
    with st.expander("Funções consultadas pelo modelo"):
        for tool_call in tools_used:
            args = tool_call.get("args") or {}
            formatted_args = ", ".join(f"{k}={v!r}" for k, v in args.items())
            st.markdown(f"- `{tool_call['name']}({formatted_args})`")


dataset_id = hashlib.sha256(
    content + "|".join(sorted(selected_categories)).encode("utf-8")
).hexdigest()
if st.session_state.get("dataset_id") != dataset_id:
    st.session_state.dataset_id = dataset_id
    st.session_state.history = []
for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        render_tools_used(message.get("tools_used"))

chat_placeholder = (
    "Qual categoria gerou mais receita?"
    if orders_mode
    else "Quais categorias movimentaram mais dinheiro?"
)
if question := st.chat_input(chat_placeholder):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Consultando os indicadores..."):
                history_messages = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.history
                ]
                agent = create_data_agent(filtered_df)
                result = agent.invoke({"messages": history_messages})
                new_messages = result["messages"][len(history_messages):]
                tools_used = extract_tools_used(new_messages)
                response = result["messages"][-1].content
                if not isinstance(response, str):
                    response = "\n".join(
                        x.get("text", "") for x in response if isinstance(x, dict)
                    )
            st.write(response)
            render_tools_used(tools_used)
            st.session_state.history.append(
                {
                    "role": "assistant",
                    "content": response,
                    "tools_used": tools_used,
                }
            )
        except Exception:
            st.error("Falha na consulta. Verifique a chave, o modelo e a conexão.")
            st.session_state.history.pop()
