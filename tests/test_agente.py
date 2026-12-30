import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src.agente import create_data_agent, extract_tools_used
from src.analise import clean_data


class TestAgent(TestCase):
    def test_extract_tools_used_collects_name_and_args(self) -> None:
        messages = [
            SimpleNamespace(tool_calls=[]),
            SimpleNamespace(tool_calls=[
                {'name': 'months', 'args': {'category': 'Eletrônicos'}},
            ]),
            SimpleNamespace(tool_calls=[
                {'name': 'indicators', 'args': {}},
            ]),
        ]

        self.assertEqual(extract_tools_used(messages), [
            {'name': 'months', 'args': {'category': 'Eletrônicos'}},
            {'name': 'indicators', 'args': {}},
        ])

    def test_registers_tools_matching_orders_dataset_and_filters_by_category(self) -> None:
        orders = clean_data(pd.DataFrame({
            'pedido_id': ['PED-0001', 'PED-0002', 'PED-0003'],
            'data': ['2025-07-05', '2025-07-25', '2025-05-30'],
            'produto': ['Mouse', 'Notebook', 'Garrafa'],
            'categoria': ['Acessórios', 'Eletrônicos', 'Utilidades'],
            'cliente_id': ['CLI-019', 'CLI-049', 'CLI-071'],
            'cidade': ['Manaus', 'Recife', 'Manaus'],
            'canal': ['marketplace', 'aplicativo', 'loja física'],
            'status': ['concluido', 'concluido', 'cancelado'],
            'receita': [369.7, 2763.9, 1483.04],
        }))

        with (
            patch.dict(os.environ, {'OPENROUTER_API_KEY': 'test-key'}),
            patch('src.agente.ChatOpenAI'),
            patch('src.agente.create_agent') as mock_create,
        ):
            create_data_agent(orders)

        tools = {tool.name: tool for tool in mock_create.call_args.kwargs['tools']}
        self.assertEqual(
            set(tools),
            {'indicators', 'categories', 'months', 'channels', 'cities', 'products'},
        )
        self.assertEqual(
            tools['indicators'].invoke({'category': 'eletrônicos'}),
            {'transacoes': 1, 'volume_brl': 2763.9, 'ticket_medio_brl': 2763.9},
        )
        self.assertEqual(
            tools['channels'].invoke({}),
            {
                'aplicativo': {'volume_brl': 2763.9, 'transacoes': 1},
                'marketplace': {'volume_brl': 369.7, 'transacoes': 1},
            },
        )
        error_result = tools['indicators'].invoke({'category': 'Inexistente'})
        self.assertIn('erro', error_result)
        self.assertEqual(
            error_result['categorias_disponiveis'],
            ['Acessórios', 'Eletrônicos'],
        )

