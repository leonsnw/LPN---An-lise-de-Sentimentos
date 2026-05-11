"""Sentiment analysis exercises for the NLP chapter and slide 19.

The chapter implementation follows the pipeline shown in the PDF:
stopword removal, stemming, word frequency, Naive Bayes classification and
confusion matrix evaluation.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "avaliacoes_area.csv"
TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


FASTFOOD_TRAINING_DATA: list[tuple[str, str]] = [
    ("eu amo este lanche novo", "alegria"),
    ("a demora na entrega esta me irritando", "raiva"),
    ("eu desaprovo este gerente", "desgosto"),
    ("o lanche sempre me surpreende", "alegria"),
    ("este preco do lanche me assusta", "medo"),
    ("que dia lindo para sair com as amigas para comer", "alegria"),
    ("o lanche esta lindo amo isso", "alegria"),
    ("este refrigerante esta horrivel", "desgosto"),
    ("amei nossa janta hoje", "alegria"),
    ("estou amedrontado com as calorias deste lanche", "medo"),
    ("esta fila esta assustadora", "medo"),
]


CHAPTER_TRAINING_DATA: list[tuple[str, str]] = [
    ("eu sou querido por muitos", "alegria"),
    ("me acho completamente amado", "alegria"),
    ("amo e tremendo", "alegria"),
    ("estou me sentindo muito animado novamente", "alegria"),
    ("eu estou perfeito hoje", "alegria"),
    ("que lindo dia para dirigir um carro novo", "alegria"),
    ("o dia esta muito bonito", "alegria"),
    ("estou contente com o resultado do teste que fiz no dia de ontem", "alegria"),
    ("o amor e lindo", "alegria"),
    ("nossa amizade e amor vai durar para sempre", "alegria"),
    ("vou ser achado meu deus", "pavor"),
    ("receio de sair", "pavor"),
    ("a noite e muito estranha", "pavor"),
    ("estou estremecendo com essa casa", "pavor"),
    ("isso me apavora", "pavor"),
    ("estou apavorado", "pavor"),
    ("ele esta me ameacando a dias", "pavor"),
    ("isso me deixa apavorada", "pavor"),
    ("este lugar e apavorante", "pavor"),
    ("estou tremendo de pavor", "pavor"),
    ("eu tenho muito pavor dele", "pavor"),
    ("estou abatida", "tristeza"),
    ("a ansiedade tomou conta de mim", "tristeza"),
    ("as pessoas nao gostam do meu jeito", "tristeza"),
    ("adeus passamos bons momentos juntos", "tristeza"),
    ("acho sua falta", "tristeza"),
    ("ele nao gostou da minha comida", "tristeza"),
    ("como me acho culpado", "tristeza"),
    ("nao quero ficar sozinha", "tristeza"),
    ("nessa cidade tem muita angustia", "tristeza"),
    ("alguem me angustiou", "tristeza"),
]


CHAPTER_TEST_DATA: list[tuple[str, str]] = [
    ("me acho completamente amado", "alegria"),
    ("amar e tremendo", "alegria"),
    ("estou me sentindo muito animado novamente", "alegria"),
    ("eu estou perfeito hoje", "alegria"),
    ("estou apavorado", "pavor"),
    ("ele esta me ameacando a dias", "pavor"),
    ("isso me deixa apavorada", "pavor"),
    ("este lugar e apavorante", "pavor"),
    ("estou tremendo de pavor", "pavor"),
    ("eu tenho muito pavor dele", "pavor"),
    ("estou com pavor do resultado dos meus testes", "pavor"),
    ("estou abatida", "tristeza"),
    ("a dor tomou conta de mim", "tristeza"),
    ("as pessoas nao gostam do meu jeito", "tristeza"),
    ("adeus passamos bons momentos juntos", "tristeza"),
    ("acho sua falta", "tristeza"),
    ("ele nao gostou da minha comida", "tristeza"),
]


EXTRA_STOPWORDS = {
    "a",
    "agora",
    "algum",
    "alguma",
    "aquele",
    "aqueles",
    "as",
    "com",
    "da",
    "de",
    "dele",
    "deu",
    "do",
    "dos",
    "e",
    "em",
    "esta",
    "este",
    "eu",
    "foi",
    "ir",
    "me",
    "meu",
    "meus",
    "minha",
    "muito",
    "nao",
    "no",
    "nossa",
    "o",
    "os",
    "ou",
    "para",
    "por",
    "que",
    "sem",
    "seu",
    "sua",
    "tenha",
    "teve",
    "tive",
    "todo",
    "um",
    "uma",
    "umas",
    "uns",
    "vou",
}


POSITIVE_WORDS = {
    "adorei",
    "agradavel",
    "amei",
    "bom",
    "boa",
    "cordial",
    "eficiente",
    "eficiencia",
    "excelente",
    "gostei",
    "ajudou",
    "correto",
    "limpo",
    "organizado",
    "otimo",
    "perfeito",
    "pontual",
    "qualidade",
    "quente",
    "rapido",
    "recomendo",
    "resolveu",
    "saboroso",
    "satisfeito",
    "justo",
}


NEGATIVE_WORDS = {
    "atrasado",
    "atrasada",
    "atrasou",
    "caro",
    "decepcionado",
    "demora",
    "demorado",
    "demorou",
    "desagradavel",
    "errado",
    "falhou",
    "fria",
    "frio",
    "horrivel",
    "lento",
    "pessima",
    "pessimo",
    "problema",
    "quebrado",
    "queimado",
    "reclamacao",
    "ruim",
    "sujo",
}


NEGATORS = {"nao", "nunca", "jamais", "nem"}


SLIDE19_EXAMPLES = [
    "O atendimento foi rapido e cordial.",
    "A comida chegou fria e atrasada.",
    "Recebi apenas a confirmacao do pedido.",
    "O suporte resolveu meu problema e recomendo o servico.",
    "O pedido veio errado e o restaurante demorou para responder.",
]


def require_nltk():
    try:
        import nltk
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "NLTK nao esta instalado. Rode: pip install -r requirements.txt"
        ) from exc
    return nltk


def ensure_nltk_resource(package: str, resource_path: str) -> None:
    nltk = require_nltk()
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(package, quiet=True)


def build_stopwords() -> set[str]:
    ensure_nltk_resource("stopwords", "corpora/stopwords")
    from nltk.corpus import stopwords

    words = set(stopwords.words("portuguese"))
    words.update(EXTRA_STOPWORDS)
    words.update(strip_accents(word) for word in list(words))
    return words


def build_stemmer():
    ensure_nltk_resource("rslp", "stemmers/rslp")
    from nltk.stem import RSLPStemmer

    return RSLPStemmer()


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def tokenize(text: str, *, remove_accents: bool = False) -> list[str]:
    value = text.lower()
    if remove_accents:
        value = strip_accents(value)
    return TOKEN_RE.findall(value)


def preprocess_sentence(text: str, stop_words: set[str], stemmer) -> list[str]:
    tokens = tokenize(text)
    tokens = [token for token in tokens if token not in stop_words]
    return [stemmer.stem(token) for token in tokens]


def preprocess_dataset(
    dataset: Sequence[tuple[str, str]], stop_words: set[str], stemmer
) -> list[tuple[list[str], str]]:
    return [
        (preprocess_sentence(text, stop_words, stemmer), label)
        for text, label in dataset
    ]


def flatten_words(dataset: Iterable[tuple[Sequence[str], str]]) -> list[str]:
    return [word for words, _label in dataset for word in words]


def word_features(words: Sequence[str], vocabulary: Sequence[str]) -> dict[str, bool]:
    document_words = set(words)
    return {word: word in document_words for word in vocabulary}


@dataclass(frozen=True)
class ChapterModel:
    classifier: object
    vocabulary: tuple[str, ...]
    stop_words: set[str]
    stemmer: object
    frequencies: object
    processed_training: list[tuple[list[str], str]]


@dataclass(frozen=True)
class Evaluation:
    expected: list[str]
    predicted: list[str]
    labels: list[str]
    matrix: list[list[int]]
    accuracy: float


@dataclass(frozen=True)
class Slide19Result:
    model: object
    expected: list[str]
    predicted: list[str]
    labels: list[str]
    matrix: list[list[int]]
    accuracy: float


def build_chapter_model(
    dataset: Sequence[tuple[str, str]] = CHAPTER_TRAINING_DATA,
) -> ChapterModel:
    nltk = require_nltk()
    stop_words = build_stopwords()
    stemmer = build_stemmer()
    processed_training = preprocess_dataset(dataset, stop_words, stemmer)
    words = flatten_words(processed_training)
    frequencies = nltk.FreqDist(words)
    vocabulary = tuple(frequencies.keys())
    training_features = [
        (word_features(tokens, vocabulary), label)
        for tokens, label in processed_training
    ]
    classifier = nltk.NaiveBayesClassifier.train(training_features)
    return ChapterModel(
        classifier=classifier,
        vocabulary=vocabulary,
        stop_words=stop_words,
        stemmer=stemmer,
        frequencies=frequencies,
        processed_training=processed_training,
    )


def classify_chapter_text(
    text: str, model: ChapterModel | None = None
) -> tuple[str, dict[str, float]]:
    model = model or build_chapter_model()
    tokens = preprocess_sentence(text, model.stop_words, model.stemmer)
    features = word_features(tokens, model.vocabulary)
    distribution = model.classifier.prob_classify(features)
    probabilities = {
        label: round(distribution.prob(label), 4) for label in distribution.samples()
    }
    return distribution.max(), dict(sorted(probabilities.items()))


def evaluate_chapter_model(
    model: ChapterModel,
    test_data: Sequence[tuple[str, str]] = CHAPTER_TEST_DATA,
) -> Evaluation:
    processed_test = preprocess_dataset(test_data, model.stop_words, model.stemmer)
    expected: list[str] = []
    predicted: list[str] = []
    for tokens, label in processed_test:
        expected.append(label)
        predicted.append(model.classifier.classify(word_features(tokens, model.vocabulary)))

    labels = sorted(set(expected) | set(predicted))
    matrix = confusion_table(expected, predicted, labels)
    accuracy = sum(a == b for a, b in zip(expected, predicted)) / len(expected)
    return Evaluation(expected, predicted, labels, matrix, accuracy)


def confusion_table(
    expected: Sequence[str], predicted: Sequence[str], labels: Sequence[str]
) -> list[list[int]]:
    positions = {label: index for index, label in enumerate(labels)}
    matrix = [[0 for _label in labels] for _label in labels]
    for real, guess in zip(expected, predicted):
        matrix[positions[real]][positions[guess]] += 1
    return matrix


def format_matrix(labels: Sequence[str], matrix: Sequence[Sequence[int]]) -> str:
    width = max(10, *(len(label) for label in labels))
    header = " " * (width + 1) + " ".join(label.rjust(width) for label in labels)
    rows = [header]
    for label, values in zip(labels, matrix):
        rows.append(
            label.ljust(width)
            + " "
            + " ".join(str(value).rjust(width) for value in values)
        )
    return "\n".join(rows)


def lexical_sentiment(text: str) -> tuple[str, int, list[tuple[str, int]]]:
    tokens = tokenize(text, remove_accents=True)
    lexicon = {word: 1 for word in POSITIVE_WORDS}
    lexicon.update({word: -1 for word in NEGATIVE_WORDS})

    score = 0
    hits: list[tuple[str, int]] = []
    for index, token in enumerate(tokens):
        value = lexicon.get(token, 0)
        if value and index > 0 and tokens[index - 1] in NEGATORS:
            value *= -1
        if value:
            score += value
            hits.append((token, value))

    if score > 0:
        label = "positivo"
    elif score < 0:
        label = "negativo"
    else:
        label = "neutro"
    return label, score, hits


def load_domain_dataset(path: Path = DATA_PATH) -> list[tuple[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return [(row["texto"], row["rotulo"]) for row in reader]


def train_slide19_model(
    dataset: Sequence[tuple[str, str]] | None = None,
) -> Slide19Result:
    try:
        from scipy.sparse import csr_matrix
        from sklearn.base import BaseEstimator, TransformerMixin
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import train_test_split
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import FeatureUnion, Pipeline
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "scikit-learn nao esta instalado. Rode: pip install -r requirements.txt"
        ) from exc

    class LexicalFeatureExtractor(BaseEstimator, TransformerMixin):
        def fit(self, texts, labels=None):
            return self

        def transform(self, texts):
            rows = []
            for text in texts:
                _label, score, hits = lexical_sentiment(text)
                positive_hits = sum(1 for _word, value in hits if value > 0)
                negative_hits = sum(1 for _word, value in hits if value < 0)
                rows.append(
                    [
                        positive_hits * 3,
                        negative_hits * 3,
                        int(score == 0) * 3,
                        max(score, 0) * 2,
                        max(-score, 0) * 2,
                    ]
                )
            return csr_matrix(rows)

    dataset = list(dataset or load_domain_dataset())
    texts = [text for text, _label in dataset]
    labels = [label for _text, label in dataset]
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.35,
        random_state=42,
        stratify=labels,
    )
    model = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "bow",
                            CountVectorizer(
                                lowercase=True,
                                strip_accents="unicode",
                                binary=True,
                                ngram_range=(1, 2),
                            ),
                        ),
                        ("lexical", LexicalFeatureExtractor()),
                    ]
                ),
            ),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]
    )
    model.fit(x_train, y_train)
    predicted = list(model.predict(x_test))
    ordered_labels = ["negativo", "neutro", "positivo"]
    matrix = confusion_table(y_test, predicted, ordered_labels)
    accuracy = accuracy_score(y_test, predicted)
    return Slide19Result(
        model=model,
        expected=list(y_test),
        predicted=predicted,
        labels=ordered_labels,
        matrix=matrix,
        accuracy=accuracy,
    )


def run_chapter_demo() -> None:
    print("=== Capitulo do livro: pipeline com NLTK e Naive Bayes ===")
    model = build_chapter_model()
    print("\n30 palavras mais frequentes apos stopwords + stemming:")
    print(model.frequencies.most_common(30))

    print("\nTeste de presenca de radicais:")
    for word in ["bonit", "hoj", "apavor"]:
        print(f"- {word}: {word in model.vocabulary}")

    print("\nClassificacao de frases curtas:")
    for text in [
        "o dia esta muito bonito",
        "estou apavorado",
        "a ansiedade tomou conta de mim",
    ]:
        label, probabilities = classify_chapter_text(text, model)
        print(f"- {text!r}: {label} {probabilities}")

    evaluation = evaluate_chapter_model(model)
    print(f"\nAcuracia na base de teste: {evaluation.accuracy:.2%}")
    print("Matriz de confusao (linhas=real, colunas=previsto):")
    print(format_matrix(evaluation.labels, evaluation.matrix))


def run_fastfood_demo() -> None:
    print("=== Exemplo inicial: comentarios de fast food ===")
    model = build_chapter_model(FASTFOOD_TRAINING_DATA)
    print("30 palavras mais frequentes:")
    print(model.frequencies.most_common(30))
    for text in ["o lanche esta bonito", "estou amedrontado", "hoje adorei o lanche"]:
        label, probabilities = classify_chapter_text(text, model)
        print(f"- {text!r}: {label} {probabilities}")


def run_slide19_exercise() -> None:
    print("=== Exercicio do slide 19: abordagem lexica e machine learning ===")
    dataset = load_domain_dataset()
    print(f"Base usada: {DATA_PATH.name} ({len(dataset)} textos rotulados)")

    print("\nAbordagem lexica:")
    for text in SLIDE19_EXAMPLES:
        label, score, hits = lexical_sentiment(text)
        print(f"- {text} -> {label} (score={score}, termos={hits})")

    result = train_slide19_model(dataset)
    print("\nAbordagem de aprendizado de maquina: CountVectorizer + atributos lexicos + Naive Bayes")
    print(f"Acuracia no conjunto de teste: {result.accuracy:.2%}")
    print("Matriz de confusao (linhas=real, colunas=previsto):")
    print(format_matrix(result.labels, result.matrix))

    print("\nClassificacao de novas frases pelo modelo treinado:")
    for text in SLIDE19_EXAMPLES:
        print(f"- {text} -> {result.model.predict([text])[0]}")


def classify_free_text(text: str) -> None:
    print(f"Texto: {text}")
    chapter_model = build_chapter_model()
    emotion, probabilities = classify_chapter_text(text, chapter_model)
    print(f"Emocao pelo modelo do capitulo: {emotion} {probabilities}")

    lexical_label, score, hits = lexical_sentiment(text)
    print(f"Sentimento lexico: {lexical_label} (score={score}, termos={hits})")

    slide_model = train_slide19_model().model
    print(f"Sentimento por ML do slide 19: {slide_model.predict([text])[0]}")


def interactive_loop() -> None:
    print("Digite uma frase para classificar, ou pressione Enter para sair.")
    while True:
        text = input("> ").strip()
        if not text:
            break
        classify_free_text(text)
        print()


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Implementacao de analise de sentimentos do PDF e do slide 19."
    )
    parser.add_argument("--chapter", action="store_true", help="roda o exemplo do capitulo")
    parser.add_argument("--fastfood", action="store_true", help="roda a base inicial do capitulo")
    parser.add_argument("--slide19", action="store_true", help="roda o exercicio do slide 19")
    parser.add_argument("--texto", help="classifica uma frase livre")
    parser.add_argument("--interativo", action="store_true", help="abre classificacao interativa")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv or sys.argv[1:])
    selected = any([args.chapter, args.fastfood, args.slide19, args.texto, args.interativo])

    if args.fastfood or not selected:
        run_fastfood_demo()
        print()
    if args.chapter or not selected:
        run_chapter_demo()
        print()
    if args.slide19 or not selected:
        run_slide19_exercise()
        print()
    if args.texto:
        classify_free_text(args.texto)
    if args.interativo:
        interactive_loop()


if __name__ == "__main__":
    main()
