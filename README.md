# Data Pilot (Do Dataset ao Insight)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-Agents-1C3C3C?logo=langchain&logoColor=white)](https://docs.langchain.com/)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-Free%20Models-6366F1)](https://openrouter.ai/openrouter/free)

Aplicação de análise de dados financeiros e de pedidos com Python e agentes de IA, construída sobre o projeto **Do Dataset ao Insight** (formação DIO + Santander).

O **Data Pilot** lê um CSV (o dataset padrão incluído ou um arquivo enviado por upload), aplica limpeza e validação com Pandas, exibe um painel interativo com KPIs e gráficos Plotly filtráveis por categoria e disponibiliza um chat em linguagem natural no qual um agente LangChain decide sozinho quais funções Python chamar para responder.

> Use somente dados fictícios. As perguntas, o histórico enviado e os resultados das ferramentas são encaminhados ao OpenRouter.

---

## 1. O que o Data Pilot faz e de onde vêm os dados

### Funcionalidades principais

- **Leitura e limpeza de CSVs (ETL):** normaliza nomes de colunas (`strip().lower()`), mapeia aliases (`pedido_id → transacao_id` e `receita → valor`), valida colunas obrigatórias, remove datas/valores inválidos, valores não positivos ou infinitos, categorias em branco e IDs duplicados, e cria a coluna `mes` (`YYYY-MM`).
- **Compatibilidade com dois formatos:** aceita tanto o CSV de transações bancárias (`transacoes.csv`) quanto CSVs de pedidos (com `pedido_id`, `receita`, `status`, `canal`, `cidade` e `produto`). Quando existe a coluna `status`, apenas registros `concluido` / `concluído` entram na análise.
- **Painel interativo:**
  - Filtro por categoria (`st.multiselect`) — vazio significa todas as categorias.
  - Três indicadores principais adaptados ao dataset carregado: **Pedidos**, **Receita total (R$)** e **Ticket médio (R$)** (ou **Transações**, **Volume (R$)** e **Ticket médio (R$)** para `transacoes.csv`).
  - Dois gráficos Plotly lado a lado: **receita/volume mensal** e **receita/volume por categoria**, ambos sincronizados com o filtro.
- **Conversa com os dados (agente de IA):** chat construído com Streamlit e LangChain (`create_agent`) conectado ao OpenRouter. O modelo escolhe automaticamente quais ferramentas chamar e a interface exibe, logo abaixo de cada resposta, o expander **Funções consultadas pelo modelo** com os nomes e argumentos utilizados.
- **Contexto sincronizado:** o histórico de conversa é reiniciado automaticamente ao trocar o CSV ou o filtro de categoria.

### De onde vêm os dados

| Origem | Descrição |
| --- | --- |
| `transacoes.csv` (padrão) | Dataset sintético de transações bancárias fictícias (jan–dez/2025) gerado localmente por `scripts/gerar_dataset.py` com semente aleatória `42`. Possui 10.025 registros brutos (com problemas propositais de qualidade para ETL) e 9.970 após a limpeza (volume de R$ 1.385.862,08 e ticket médio de R$ 139,00). |
| Upload de CSV personalizado | Arquivo `.csv` enviado na interface pelo componente `st.file_uploader`. Suporta, por exemplo, planilhas de pedidos fictícios com as colunas `pedido_id`, `data`, `produto`, `categoria`, `cliente_id`, `cidade`, `canal`, `quantidade`, `preco_unitario`, `status` e `receita`. |

Colunas obrigatórias após a normalização: `transacao_id` (ou `pedido_id`), `data`, `valor` (ou `receita`), `categoria` e `cliente_id`.

---

## 2. Como instalar, configurar o `.env` e rodar o app

### Pré-requisitos

- Python 3.11 ou 3.12 (recomendado).
- Uma chave de API do [OpenRouter](https://openrouter.ai/keys) para ativar o chat (o painel funciona mesmo sem a chave).
- Conexão com a internet para instalar dependências e consultar o modelo de IA.

### Instalação

Na raiz do projeto (`do-dataset-ao-insight/`):

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

> Se o arquivo `.env` já existir, preserve-o em vez de sobrescrevê-lo.

### Configuração do `.env`

Edite o arquivo `.env` na raiz do projeto com sua chave do OpenRouter (baseado em [`.env.example`](.env.example)):

```dotenv
OPENROUTER_API_KEY=sua_chave_aqui
OPENROUTER_MODEL=openrouter/free
```

| Variável | Descrição |
| --- | --- |
| `OPENROUTER_API_KEY` | Chave obrigatória para habilitar o chat com o agente. |
| `OPENROUTER_MODEL` | Modelo utilizado via OpenRouter. O padrão `openrouter/free` seleciona automaticamente um modelo gratuito compatível com *tool calling*. |

> Nunca publique ou faça commit do `.env` (ele já está listado no `.gitignore`). Compartilhe apenas o `.env.example`.

### Como rodar o app

Com o ambiente virtual ativo:

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Acesse [http://localhost:8501](http://localhost:8501).

**Scripts de inicialização automática** (criam o `.venv`, instalam dependências e sobem o Streamlit):

- Linux / macOS: `./iniciar.sh`
- Windows: `.\iniciar.bat`

### Comandos úteis

```bash
# Executar os testes unitários
python -m unittest discover -v

# Regenerar o dataset padrão transacoes.csv (sobrescreve o arquivo atual)
python scripts/gerar_dataset.py
```

---

## 3. Ferramentas do modelo e melhoria escolhida

O agente é criado em `src/agente.py` com `create_agent` (LangChain) e `ChatOpenAI` apontando para `https://openrouter.ai/api/v1`. Ele **não executa código Python arbitrário**: o acesso aos dados acontece exclusivamente pelas funções decoradas com `@tool`, reutilizando as funções de `src/analise.py`.

### Ferramentas que o modelo pode chamar

| Ferramenta | Parâmetros | Quando é registrada | O que retorna |
| --- | --- | --- | --- |
| `indicators` | `category: str \| None` | Sempre | Total de pedidos/transações, receita/volume total e ticket médio em reais (geral ou filtrado por categoria). |
| `categories` | — | Sempre | Receita/volume total em reais agrupado por categoria. |
| `months` | `category: str \| None` | Sempre | Receita/volume em reais e quantidade de pedidos/transações por mês (geral ou filtrado por categoria). |
| `pix_share` | `category: str \| None` | Se existir a coluna `tipo` | Percentual de transações feitas por Pix em cada mês (geral ou filtrado por categoria). |
| `channels` | `category: str \| None` | Se existir a coluna `canal` | Receita em reais e quantidade de pedidos por canal de venda. |
| `cities` | `category: str \| None` | Se existir a coluna `cidade` | Receita em reais e quantidade de pedidos por cidade. |
| `products` | `category: str \| None`, `limit: int = 10` | Se existir a coluna `produto` | Produtos com maior receita e quantidade de pedidos (`limit` limitado entre 1 e 50). |

Se o modelo informar uma categoria inexistente em qualquer ferramenta filtrável, a função retorna um dicionário estruturado com `erro` e `categorias_disponiveis`, permitindo que ele corrija a chamada automaticamente.

### Melhoria escolhida

**Adaptação multi-schema com validação antecipada, filtro sincronizado por categoria e transparência das chamadas do agente:**

1. **Compatibilidade real com CSVs de pedidos e mensagens de erro claras:** em vez de falhar com `KeyError: 'valor'` durante a limpeza, `src/analise.py` normaliza o cabeçalho, mapeia aliases (`pedido_id → transacao_id`, `receita → valor`), valida antecipadamente todas as colunas obrigatórias (listando as ausentes em um `ValueError`), filtra pedidos com status `concluido`/`concluído` e oculta/desativa a análise de Pix quando a coluna `tipo` não existe (avisando tanto na interface quanto no *system prompt* do agente).
2. **Ferramentas dinâmicas e filtráveis por categoria:** além de suportar o filtro global da interface, o agente recebe ferramentas específicas conforme as colunas disponíveis (`channels`, `cities`, `products`, `pix_share`) e pode filtrar consultas por `category` sem perder coerência com o painel.
3. **Transparência de *tool calling*:** `extract_tools_used` registra exatamente quais funções e argumentos o modelo escolheu invocar em cada turno, exibidos no expander **Funções consultadas pelo modelo** abaixo da resposta no chat.

---

## Estrutura do projeto

```text
do-dataset-ao-insight/
├── .env.example                 # Modelo de variáveis de ambiente
├── .gitignore
├── AGENTS.md                    # Diretrizes do repositório
├── app.py                       # Interface Streamlit (painel, filtro e chat)
├── src/
│   ├── agente.py                # Agente LangChain, ferramentas e extração de chamadas
│   └── analise.py               # Normalização, ETL, filtros, indicadores e gráficos
├── scripts/
│   └── gerar_dataset.py         # Gerador do dataset sintético transacoes.csv
├── tests/
│   ├── __init__.py
│   ├── test_agente.py           # Testes do agente e das ferramentas
│   ├── test_analise.py          # Testes de limpeza, aliases, filtros e indicadores
│   └── test_dataset_generator.py # Teste de geração do dataset
├── transacoes.csv               # Dataset padrão fictício
├── iniciar.sh                   # Inicialização automática (Linux/macOS)
├── iniciar.bat                  # Inicialização automática (Windows)
├── requirements.txt             # Dependências Python
├── slides.html                  # Apresentação da aula
└── README.md
```

## Limitações

- Aplicação educacional, não indicada para uso em produção ou decisões individuais de crédito.
- Modelos gratuitos do OpenRouter podem variar em disponibilidade, tempo de resposta e limite de requisições.
- Os números são sempre calculados em Python pelas ferramentas, mas a interpretação textual do modelo deve ser conferida com o painel e os gráficos.
