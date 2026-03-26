from summarizers import TFIDFSummarizer, NeuralSummarizer, HybridSummarizer
import demo_texts

def main():
    # Текст для теста (начало "Капитанской дочки")
    text = demo_texts.FA_NEWS

    print("--- Инициализация моделей ---")
    tfidf_model = TFIDFSummarizer(num_sentences=text.count('.') // 5)
    neural_model = NeuralSummarizer()
    tfidf_model_for_hybrid = TFIDFSummarizer(num_sentences=int(text.count('.') // 2))
    hybrid_model = HybridSummarizer(extractive_summarizer=tfidf_model_for_hybrid, abstractive_summarizer=neural_model)

    print("\n1. Результат TF-IDF (Только извлечение):")
    print(tfidf_model.summarize(text))

    print("\n2. Результат T5 (Сырая нейросеть):")
    print(neural_model.summarize(text))

    print("\n3. Результат Гибридного метода (TF-IDF + T5):")
    print(hybrid_model.summarize(text, sentences_in_block=5))

if __name__ == "__main__":
    main()