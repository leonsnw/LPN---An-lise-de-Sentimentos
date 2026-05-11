import unittest

from sentiment_analysis import (
    DATA_PATH,
    build_chapter_model,
    classify_chapter_text,
    lexical_sentiment,
    load_domain_dataset,
    train_slide19_model,
)


class SentimentAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chapter_model = build_chapter_model()

    def test_chapter_model_classifies_known_emotions(self):
        pavor, _ = classify_chapter_text("estou apavorado", self.chapter_model)
        tristeza, _ = classify_chapter_text(
            "a ansiedade tomou conta de mim", self.chapter_model
        )

        self.assertEqual(pavor, "pavor")
        self.assertEqual(tristeza, "tristeza")

    def test_lexical_sentiment(self):
        positive, positive_score, _ = lexical_sentiment("Atendimento excelente e rapido")
        negative, negative_score, _ = lexical_sentiment("Entrega fria e demorada")
        neutral, neutral_score, _ = lexical_sentiment("Pedido registrado no sistema")

        self.assertEqual(positive, "positivo")
        self.assertGreater(positive_score, 0)
        self.assertEqual(negative, "negativo")
        self.assertLess(negative_score, 0)
        self.assertEqual(neutral, "neutro")
        self.assertEqual(neutral_score, 0)

    def test_slide19_dataset_and_model(self):
        dataset = load_domain_dataset(DATA_PATH)
        result = train_slide19_model(dataset)

        self.assertEqual(len(dataset), 30)
        self.assertGreaterEqual(result.accuracy, 0.5)
        self.assertEqual(result.model.predict(["O atendimento foi excelente"])[0], "positivo")


if __name__ == "__main__":
    unittest.main()
