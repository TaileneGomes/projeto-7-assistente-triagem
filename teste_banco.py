
from database import (
    DB_NAME,
    init_db,
    gerar_dados_treino,
    carregar,
    carregar_historico
)

try:
    print("Banco utilizado:", DB_NAME)

    init_db()
    print("\nTabelas criadas!")

    quantidade = gerar_dados_treino()
    print("Dados de treinamento:", quantidade)

    df = carregar()
    historico = carregar_historico()

    print("\nRegistros de treinamento:", len(df))
    print("Registros no histórico:", len(historico))

    print("\nPrimeiros registros:")
    print(df.head())

except Exception as erro:
    print("ERRO:", erro)
