
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

# Caminho fixo do banco na pasta do projeto
DB_NAME = Path(__file__).resolve().parent / "triagem.db"


def conectar():
    """Abre uma conexão com o banco de dados."""
    return sqlite3.connect(DB_NAME)


def init_db():
    """Cria as tabelas necessárias para o projeto."""

    with conectar() as conn:

        # Dados utilizados no treinamento dos modelos
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dados_treinamento (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                idade INTEGER NOT NULL,
                temperatura REAL NOT NULL,
                pressao_alta INTEGER NOT NULL,
                dor_intensity INTEGER NOT NULL,
                falta_ar INTEGER NOT NULL,
                especialidade TEXT NOT NULL,
                urgencia TEXT NOT NULL
            )
        """)

        # Histórico das triagens simuladas
        conn.execute("""
            CREATE TABLE IF NOT EXISTS triagens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                idade INTEGER NOT NULL,
                temperatura REAL NOT NULL,
                pressao_alta INTEGER NOT NULL,
                dor_intensity INTEGER NOT NULL,
                falta_ar INTEGER NOT NULL,
                especialidade TEXT,
                urgencia TEXT,
                data_hora TEXT NOT NULL
            )
        """)


def gerar_dados_treino():
    """Gera dados sintéticos para treinamento acadêmico."""

    init_db()

    with conectar() as conn:

        quantidade = conn.execute(
            "SELECT COUNT(*) FROM dados_treinamento"
        ).fetchone()[0]

        # Evita duplicar os mesmos dados a cada execução
        if quantidade > 0:
            return quantidade

        rng = np.random.default_rng(42)
        dados = []

        for _ in range(500):

            idade = int(rng.integers(1, 90))
            temperatura = round(float(rng.uniform(35.5, 40)), 1)
            pressao_alta = int(rng.integers(0, 2))
            dor = int(rng.integers(1, 11))
            falta_ar = int(rng.integers(0, 2))

            # Regras sintéticas para fins didáticos
            if falta_ar or temperatura > 38.5:
                urgencia = "alta"
                especialidade = "Emergência"

            elif dor > 7 or pressao_alta:
                urgencia = "media"
                especialidade = "Clínica Geral"

            else:
                urgencia = "baixa"
                especialidade = "Atendimento Básico"

            dados.append((
                idade,
                temperatura,
                pressao_alta,
                dor,
                falta_ar,
                especialidade,
                urgencia
            ))

        conn.executemany("""
            INSERT INTO dados_treinamento (
                idade, temperatura, pressao_alta,
                dor_intensity, falta_ar, especialidade, urgencia
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, dados)

        return len(dados)


def carregar():
    """Carrega exclusivamente os dados de treinamento."""

    init_db()

    with conectar() as conn:
        return pd.read_sql_query(
            "SELECT * FROM dados_treinamento",
            conn
        )


def salvar_triagem(dados):
    """Registra uma triagem simulada no histórico."""

    with conectar() as conn:
        conn.execute("""
            INSERT INTO triagens (
                idade, temperatura, pressao_alta,
                dor_intensity, falta_ar,
                especialidade, urgencia, data_hora
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, dados)


def carregar_historico():
    """Retorna o histórico de triagens."""

    with conectar() as conn:
        return pd.read_sql_query(
            "SELECT * FROM triagens ORDER BY id DESC",
            conn
        )
