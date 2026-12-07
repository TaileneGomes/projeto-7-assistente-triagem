
# ==========================================
# REDE NEURAL MLP - TRIAGEM CLINICA
# Projeto 7
# PyTorch + CrossEntropyLoss
# ==========================================

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


class MLPTriagem(nn.Module):

    def __init__(self, input_size, n_classes, media, escala):

        super().__init__()

        # Normalização incorporada ao modelo
        self.register_buffer(
            "media",
            torch.tensor(media, dtype=torch.float32)
        )

        self.register_buffer(
            "escala",
            torch.tensor(escala, dtype=torch.float32)
        )

        # Arquitetura da rede neural
        self.net = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, n_classes)
        )

    def forward(self, x):

        # Padroniza os dados uma única vez
        x = (x - self.media) / self.escala

        return self.net(x)


def treinar(X, y_encoded, n_classes, epochs=100):

    torch.manual_seed(42)

    # Mantém os dados originais, sem padronizar previamente
    X = X.to_numpy() if hasattr(X, "to_numpy") else X

    # Divide os dados em treinamento e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.20,
        random_state=42,
        stratify=y_encoded
    )

    # Calcula média e escala somente com os dados de treino
    scaler = StandardScaler()
    scaler.fit(X_train)

    # Converte os dados originais em tensores
    # A normalização será feita dentro do modelo
    X_train_t = torch.tensor(
        X_train, dtype=torch.float32
    )

    X_test_t = torch.tensor(
        X_test, dtype=torch.float32
    )

    y_train_t = torch.tensor(
        y_train, dtype=torch.long
    )

    y_test_t = torch.tensor(
        y_test, dtype=torch.long
    )

    # Cria os lotes de treinamento
    dataset = TensorDataset(X_train_t, y_train_t)

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True
    )

    # Cria a rede neural
    model = MLPTriagem(
        input_size=X_train.shape[1],
        n_classes=n_classes,
        media=scaler.mean_,
        escala=scaler.scale_
    )

    # Função de perda e otimizador
    criterio = nn.CrossEntropyLoss()

    otimizador = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # Treinamento
    for epoca in range(epochs):

        model.train()

        for xb, yb in loader:

            otimizador.zero_grad()

            saida = model(xb)

            perda = criterio(saida, yb)

            perda.backward()

            otimizador.step()

    # Avaliação
    model.eval()

    with torch.no_grad():

        previsoes = model(X_test_t).argmax(dim=1)

    y_real = y_test_t.numpy()
    y_previsto = previsoes.numpy()

    print("\n========== RESULTADOS DA REDE NEURAL MLP ==========")

    print(
        "\nAcurácia:",
        round(accuracy_score(y_real, y_previsto), 4)
    )

    print("\nRelatório de classificação:")

    print(
        classification_report(
            y_real,
            y_previsto,
            zero_division=0
        )
    )

    print("\nMatriz de confusão:")

    print(confusion_matrix(y_real, y_previsto))

    print("\nTreinamento da rede neural concluído!")

    return model
