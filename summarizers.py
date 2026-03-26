from abc import ABC, abstractmethod
import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
import re


# --- 1. Базовый класс (Интерфейс) ---
class BaseSummarizer(ABC):
    """
    Абстрактный базовый класс для всех методов конспектирования.
    """

    @abstractmethod
    def summarize(self, text: str, **kwargs) -> str:
        pass


# --- 2. Класс Extractive (TF-IDF) ---
class TFIDFSummarizer(BaseSummarizer):
    """
    Выделяет самые важные предложения из текста на основе их статистического веса.
    """

    def __init__(self, num_sentences: int = 3):
        self.num_sentences = num_sentences
        # Загружаем модуль для разбиения на предложения, если его нет
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            print("Загрузка необходимых компонентов NLTK...")
            nltk.download('punkt')
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            print("Загрузка необходимых компонентов NLTK...")
            nltk.download('punkt_tab')  # Это решит твою ошибку

    def summarize(self, text: str, **kwargs) -> str:
        # Разбиваем текст на предложения
        sentences = nltk.sent_tokenize(text, language="russian")

        # Если текст и так короткий, возвращаем как есть
        if len(sentences) <= self.num_sentences:
            return text

        # Считаем TF-IDF
        vectorizer = TfidfVectorizer()
        X = vectorizer.fit_transform(sentences)

        # Оцениваем важность каждого предложения (сумма весов слов)
        scores = np.array(X.sum(axis=1)).flatten()

        # Находим индексы предложений с самыми высокими оценками
        top_indices = scores.argsort()[-self.num_sentences:][::-1]
        top_indices.sort()  # Сортируем, чтобы сохранить оригинальный порядок текста

        # Склеиваем результат
        return " ".join([sentences[i] for i in top_indices])


# --- 3. Класс Abstractive (Нейросеть) ---
class NeuralSummarizer(BaseSummarizer):
    def __init__(self, model_name: str = "IlyaGusev/rut5_base_sum_gazeta"):
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def summarize(self, text: str, **kwargs) -> str:
        sentences = text.split(".")
        sentences_in_block = kwargs.get('sentences_in_block', 7)
        sentences_blocks = [sentences[i*5:i*5+5] for i in range(len(sentences)//sentences_in_block + 1)]
        summary_parts = []

        for block in sentences_blocks:
            # Увеличиваем чистоту входа
            input_text = ".".join(block)
            if len(input_text) < 5:
                continue
            inputs = self.tokenizer(input_text,
                                    return_tensors="pt",
                                    max_length=1024,
                                    truncation=True
                                    ).to(self.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],

                    # --- ГЛАВНЫЕ ИЗМЕНЕНИЯ ---
                    max_length=250,  # Сильно ограничиваем выход
                    min_length=1,
                    num_beams=8,
                    do_sample=False,  # ВКЛЮЧАЕМ случайность, чтобы уйти от цитирования
                    temperature=0.5,  # Делаем модель чуть более "смелой"
                    top_k=70,  # Ограничиваем выбор только топ-словами
                    top_p=0.9,

                    repetition_penalty=1.,  # Огромный штраф за повтор слов из текста
                    length_penalty=1,  # ШТРАФ ЗА ДЛИНУ (чем меньше 1.0, тем короче результат)
                    no_repeat_ngram_size=3,  # Запрещаем копировать связки по 2 слова
                    encoder_no_repeat_ngram_size=10,
                    early_stopping=True
                )

            out = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

            # --- ЖЕСТКАЯ ЧИСТКА МУСОРА ---
            # Убираем галлюцинации новостного стиля
            garbage = [
                r"По мнению (экспертов|родителей|автора)",
                r"В сети появилась информация",
                r"Суммарize", r"Summarize",
                r"один из самых (богатых|слабых|известных)",
                r"сообщает газета.ru", r"как стало известно"
            ]
            for pattern in garbage:
                out = re.sub(pattern, "", out, flags=re.IGNORECASE)

            out = out.strip().capitalize()
            if len(out) > 5:
                summary_parts.append(out)

        # Удаляем дубликаты
        seen = set()
        final_summary = [x for x in summary_parts if not (x in seen or seen.add(x))]

        return " ".join(final_summary)


# --- 4. Класс Hybrid (Объединение подходов) ---
class HybridSummarizer(BaseSummarizer):
    """
    Сначала очищает текст от воды через TF-IDF, затем делает связный пересказ через нейросеть.
    """

    def __init__(self, extractive_summarizer: BaseSummarizer, abstractive_summarizer: BaseSummarizer):
        self.extractive = extractive_summarizer
        self.abstractive = abstractive_summarizer

    def summarize(self, text: str, **kwargs) -> str:
        # Шаг 1: Извлекаем "скелет" текста
        core_text = self.extractive.summarize(text, **kwargs)

        # Шаг 2: Нейросеть пишет красивый конспект на основе скелета
        final_summary = self.abstractive.summarize(core_text, **kwargs)

        return final_summary