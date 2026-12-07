
# ==========================================
# TREINAMENTO DOS MODELOS DE TRIAGEM
# Projeto 7
# Regressão Logística + Rede Neural MLP
# ==========================================

from database import gerar_dados_treino, carregar
from ml_model import treinar as treinar_ml
from nn_model import treinar as treinar_mlp

from sklearn.preprocessing import LabelEncoder

import joblib
import torch
from pathlib import Path


# Pasta para armazenar os modelos
PASTA_MODELOS = Path(__file__).resolve().parent / "models"
PASTA_MODELOS.mkdir(exist_ok=True)


def executar_treinamento():

    try:
        print("\n================================")
        print(" ASSISTENTE DE TRIAGEM - TREINO")
        print("================================")

        # 1. Gera os dados sintéticos
        quantidade = gerar_dados_treino()

        print(f"\nDados disponíveis: {quantidade}")

        # 2. Carrega os dados do banco
        df = carregar()

        if df.empty:
            raise ValueError("Não existem dados para treinamento.")

        # 3. Separa as variáveis de entrada
        colunas = [
            "idade",
            "temperatura",
            "pressao_alta",
            "dor_intensity",
            "falta_ar"
        ]

        X = df[colunas]

        # 4. Codifica os resultados
        encoder_esp = LabelEncoder()
        encoder_urg = LabelEncoder()

        y_esp = encoder_esp.fit_transform(df["especialidade"])
        y_urg = encoder_urg.fit_transform(df["urgencia"])

        # 5. Treina a Regressão Logística
        print("\nTreinando Regressão Logística...")

        modelo_esp, modelo_urg, _, _ = treinar_ml(df)

        # 6. Treina a Rede Neural MLP
        print("\nTreinando Rede Neural MLP...")

        modelo_mlp_esp = treinar_mlp(
            X,
            y_esp,
            len(encoder_esp.classes_)
        )

        modelo_mlp_urg = treinar_mlp(
            X,
            y_urg,
            len(encoder_urg.classes_)
        )

        # 7. Salva os modelos da MLP
        torch.save(
            modelo_mlp_esp.state_dict(),
            PASTA_MODELOS / "mlp_especialidade.pth"
        )

        torch.save(
            modelo_mlp_urg.state_dict(),
            PASTA_MODELOS / "mlp_urgencia.pth"
        )

        # 8. Salva os codificadores
        joblib.dump(
            encoder_esp,
            PASTA_MODELOS / "encoder_mlp_esp.joblib"
        )

        joblib.dump(
            encoder_urg,
            PASTA_MODELOS / "encoder_mlp_urg.joblib"
        )

        print("\n================================")
        print(" TREINAMENTO FINALIZADO!")
        print("================================")

        print("\nModelos salvos na pasta models.")

    except Exception as erro:
        print("\nERRO NO TREINAMENTO:")
        print(erro)


if __name__ == "__main__":
    executar_treinamento()
