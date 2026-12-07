# Projeto 7 — Assistente de Triagem Clínica (protótipo acadêmico)

Aplicação desktop em Python/Tkinter para demonstrar classificação experimental com dados sintéticos.

## Tecnologias
- Python e Tkinter (interface)
- SQLite (base de treinamento e histórico)
- Scikit-learn: Regressão Logística multiclasse
- PyTorch: rede neural MLP

## Instalação
1. Extraia todo o ZIP em uma pasta.
2. Abra a pasta no VS Code.
3. Crie/ative seu ambiente virtual (opcional, recomendado).
4. Instale: `python -m pip install -r requirements.txt`
5. Execute: `python main.py`

## Navegação
- **Início:** indicadores do banco e status dos modelos.
- **Nova simulação:** formulário para os cinco atributos de entrada.
- **Treinamento:** geração da base e treinamento dos algoritmos.
- **Histórico:** consulta aos registros armazenados no SQLite.
- **Desempenho:** explicação das métricas impressas no terminal durante o treinamento.
- **Sobre:** tecnologias, objetivo e limitações.

## Observação acadêmica e de segurança
Os registros de treinamento são sintéticos e os rótulos são definidos por regras artificiais. Portanto, métricas e previsões servem exclusivamente para demonstrar o funcionamento dos algoritmos. O programa não foi validado clinicamente, não é dispositivo médico e não deve ser utilizado para diagnóstico, classificação real de pacientes ou decisão de atendimento.

O banco `triagem.db` é criado automaticamente na primeira execução. Os modelos ficam em `models/`.
