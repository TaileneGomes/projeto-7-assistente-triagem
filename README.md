# Projeto 7 — Assistente de Triagem Clínica

**Projeto de Conclusão de Curso — SENAC-RS**

Aplicação desktop desenvolvida em Python, utilizando Inteligência Artificial, Aprendizado de Máquina e Redes Neurais para demonstrar a classificação experimental de urgência e especialidade de atendimento.

A proposta integra conhecimentos de programação, banco de dados, processamento de dados e treinamento de modelos de Machine Learning.

A solução implementa dois classificadores:

- **Regressão Logística:** utilizando Scikit-learn.
- **Rede Neural MLP:** desenvolvida com PyTorch.

## Tecnologias utilizadas

- Python
- Tkinter
- SQLite
- Pandas e NumPy
- Scikit-learn
- PyTorch
- Matplotlib
- Joblib

## Funcionalidades

- Painel inicial com indicadores do sistema.
- Cadastro de novas simulações de triagem.
- Classificação experimental de urgência.
- Classificação experimental de especialidade.
- Treinamento dos modelos de Machine Learning.
- Treinamento de rede neural MLP.
- Histórico de simulações armazenadas no SQLite.
- Visualização de métricas de desempenho.

## Estrutura do projeto

- `main.py` — interface principal.
- `database.py` — gerenciamento do banco SQLite.
- `ml_model.py` — modelos de Regressão Logística.
- `nn_model.py` — implementação da rede neural MLP.
- `train.py` — treinamento dos modelos.
- `models/` — modelos treinados e codificadores.
- `requirements.txt` — dependências do projeto.

## Instalação e execução

1. Baixe ou clone o repositório.
2. Abra a pasta no VS Code.
3. Crie e ative um ambiente virtual.
4. Instale as dependências:

```bash
python -m pip install -r requirements.txt
```

5. Execute a aplicação:

```bash
python main.py
```

O banco de dados SQLite é criado automaticamente na primeira execução.

## Finalidade e limitações

O projeto tem finalidade demonstrativa e educacional, utilizando dados sintéticos e rótulos gerados por regras artificiais.

Os modelos não possuem validação clínica e suas classificações não devem ser utilizadas para diagnóstico, priorização real de pacientes ou decisões assistenciais.

**Desenvolvimento:** Projeto de Conclusão de Curso — SENAC-RS.