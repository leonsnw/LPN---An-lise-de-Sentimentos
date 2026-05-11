## Como rodar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Se o Ubuntu reclamar que `ensurepip` nao esta disponivel, instale
`python3-venv` pelo gerenciador de pacotes ou use a instalacao no usuario:

```bash
python3 -m pip install --user --break-system-packages -r requirements.txt
python3 main.py
```

Comandos uteis:

```bash
python main.py --fastfood
python main.py --chapter
python main.py --slide19
python main.py --texto "O atendimento foi excelente e rapido"
python main.py --interativo
python3 -m unittest discover
```

Na primeira execucao, o NLTK pode baixar os recursos `stopwords` e `rslp`.

## Estrutura

- `sentiment_analysis.py`: funcoes e implementacoes principais.
- `main.py`: ponto de entrada.
- `data/avaliacoes_area.csv`: base rotulada para o exercicio do slide 19.
- `tests/test_sentiment_analysis.py`: testes automatizados com `unittest`.
