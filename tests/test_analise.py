from unittest import TestCase

import pandas as pd

from src.analise import clean_data, has_pix_data, pix_by_month, summarize


class TestAnalysis(TestCase):
    def test_clean_data_drops_infinite_values(self) -> None:
        df = pd.DataFrame({
            'transacao_id': [1, 2, 3],
            'data': '2025-01-01',
            'valor': ['inf', '-inf', '10'],
            'categoria': 'Compras',
        })

        self.assertEqual(clean_data(df)['transacao_id'].tolist(), [3])

    def test_clean_data_drops_blank_category(self) -> None:
        df = pd.DataFrame({
            'transacao_id': [1, 2],
            'data': '2025-01-01',
            'valor': 10,
            'categoria': [' \t ', ' compras '],
        })

        self.assertEqual(clean_data(df)['categoria'].tolist(), ['Compras'])

    def test_pix_by_month_ignores_case_and_surrounding_spaces(self) -> None:
        df = pd.DataFrame({
            'mes': '2025-01',
            'tipo': ['Pix', '  pIX\t', 'crédito', None],
        })

        self.assertEqual(pix_by_month(df).to_dict(), {'2025-01': 50.0})

    def test_clean_data_supports_orders_csv_schema_and_filters_completed(self) -> None:
        df = pd.DataFrame({
            ' pedido_id ': ['PED-0001', 'PED-0002', 'PED-0003'],
            'DATA': ['2025-07-05', '2025-07-25', '2025-05-30'],
            'categoria': ['Acessórios', 'Eletrônicos', 'Utilidades'],
            'cliente_id': ['CLI-019', 'CLI-049', 'CLI-071'],
            'status': ['concluido', ' Concluído ', 'cancelado'],
            'Receita': [369.7, 2763.9, 1483.04],
        })

        cleaned = clean_data(df)
        self.assertEqual(cleaned['transacao_id'].tolist(), ['PED-0001', 'PED-0002'])
        self.assertEqual(summarize(cleaned), {
            'transacoes': 2,
            'volume_brl': 3133.6,
            'ticket_medio_brl': 1566.8,
        })
        self.assertFalse(has_pix_data(cleaned))

    def test_clean_data_reports_missing_required_columns(self) -> None:
        df = pd.DataFrame({'data': ['2025-01-01'], 'cliente_id': ['CLI-001']})

        with self.assertRaisesRegex(ValueError, 'transacao_id.*valor.*categoria'):
            clean_data(df)

    def test_clean_data_prefers_canonical_columns_over_aliases(self) -> None:
        df = pd.DataFrame({
            'transacao_id': [1],
            'pedido_id': ['PED-0001'],
            'data': ['2025-01-01'],
            'valor': [100.0],
            'receita': [999.0],
            'categoria': ['Compras'],
        })

        cleaned = clean_data(df)
        self.assertEqual(cleaned['transacao_id'].tolist(), [1])
        self.assertEqual(cleaned['valor'].tolist(), [100.0])
