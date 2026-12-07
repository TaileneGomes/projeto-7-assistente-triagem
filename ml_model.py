
# ==========================================
# MODELO DE MACHINE LEARNING
# Regressão Logística Multiclasse
# Projeto 7 - Assistente de Triagem Clínica
# ==========================================

import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Caminho da pasta de modelos
PASTA_MODELOS = Path(__file__).resolve().parent / "models"
PASTA_MODELOS.mkdir(exist_ok=True)

# Variáveis utilizadas pelo modelo
COLUNAS = [
    "idade",
    "temperatura",
    "pressao_alta",
    "dor_intensity",
    "falta_ar"
]


def treinar(df):
    """
    Treina dois classificadores:
    1. Previsão da especialidade
    2. Previsão do nível de urgência

    Utiliza 80% dos dados para treinamento
    e 20% para teste.
    """

    # Separa as variáveis de entrada
    X = df[COLUNAS].copy()

    # Codifica as categorias em números
    le_esp = LabelEncoder()
    le_urg = LabelEncoder()

    y_esp = le_esp.fit_transform(df["especialidade"])
    y_urg = le_urg.fit_transform(df["urgencia"])

    # Separa os dados para treinamento e teste
    X_train, X_test, y_esp_train, y_esp_test, y_urg_train, y_urg_test = (
        train_test_split(
            X,
            y_esp,
            y_urg,
            test_size=0.20,
            random_state=42,
            stratify=y_urg
        )
    )

    # Cria os modelos com padronização
    m_esp = Pipeline([
        ("scaler", StandardScaler()),
        ("modelo", LogisticRegression(max_iter=2000, random_state=42))
    ])

    m_urg = Pipeline([
        ("scaler", StandardScaler()),
        ("modelo", LogisticRegression(max_iter=2000, random_state=42))
    ])

    # Treina os classificadores
    m_esp.fit(X_train, y_esp_train)
    m_urg.fit(X_train, y_urg_train)

    # Realiza previsões com dados de teste
    pred_esp = m_esp.predict(X_test)
    pred_urg = m_urg.predict(X_test)

    # Exibe os resultados da avaliação
    print("\n========== RESULTADOS DA REGRESSÃO LOGÍSTICA ==========")

    print("\n--- CLASSIFICAÇÃO DE ESPECIALIDADES ---")
    print("Acurácia:", round(accuracy_score(y_esp_test, pred_esp), 4))
    print(classification_report(
        y_esp_test,
        pred_esp,
        labels=list(range(len(le_esp.classes_))),
        target_names=le_esp.classes_,
        zero_division=0
    ))

    print("Matriz de confusão:")
    print(confusion_matrix(y_esp_test, pred_esp))

    print("\n--- CLASSIFICAÇÃO DE URGÊNCIA ---")
    print("Acurácia:", round(accuracy_score(y_urg_test, pred_urg), 4))
    print(classification_report(
        y_urg_test,
        pred_urg,
        labels=list(range(len(le_urg.classes_))),
        target_names=le_urg.classes_,
        zero_division=0
    ))

    print("Matriz de confusão:")
    print(confusion_matrix(y_urg_test, pred_urg))

    # Salva os modelos treinados
    joblib.dump(m_esp, PASTA_MODELOS / "ml_triagem_esp.joblib")
    joblib.dump(m_urg, PASTA_MODELOS / "ml_triagem_urg.joblib")

    joblib.dump(le_esp, PASTA_MODELOS / "encoder_esp.joblib")
    joblib.dump(le_urg, PASTA_MODELOS / "encoder_urg.joblib")

    print("\nModelos salvos com sucesso!")

    # Mantém compatibilidade com a interface principal
    return m_esp, m_urg, le_esp, le_urg
