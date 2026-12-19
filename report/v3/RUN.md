# Дополнительные расчёты к курсовой

Ноутбуки отчёта соответствуют коммиту 452aa9d. Для запуска скриптов со страницы 37 используйте каталог report/v3 из ветки main. Запускайте команды из корня проекта в отдельном окружении Python. Для повторного запуска нужны numpy, pandas, scipy, threadpoolctl, matplotlib (от 3.8), scikit-learn (проверено на 1.8.0) и для диагностики CatBoost (проверено на 1.2.10).

- После № 01 выполните `python report/v3/check_text.py путь_к_reviews_clean.csv`. Скрипт проверяет шесть составов, пять блоков и тест с опечатками.
- Для повторного обучения классификаторов и построения кривых потерь на CPU выполните `python report/v3/diagnostics.py путь_к_reviews_clean.csv`. Это отдельный запуск, значения CatBoost могут отличаться от исходных результатов Colab.
- Для проверки 100 пар рамок по экспортам из annotation/images выполните `python report/v3/verify_boxes.py`.
- Для диаграмм выполните `python report/v3/plots.py`. Понадобятся файлы из № 01 и 02 по путям .local-data/processed/text/reviews_clean.csv и .local-data/processed/images/pet_head_clean_manifest.csv.

Замените путь_к_reviews_clean.csv на путь к вашему файлу. Результаты записываются в report/v3. Повторный запуск заменяет sample112.json, text_robustness.csv, loss.csv и соответствующие PNG в fig. Исходные данные и ноутбуки остаются без изменений.
