# Сравнение обогащения данных

Курсовая сравнивает обучение моделей на исходных данных и после ручного или искусственного дополнения. Эксперименты используют английские отзывы и изображения кошек и собак.

## Ноутбуки

| Ноутбук | Назначение |
| --- | --- |
| [01_text_eda](notebooks/01_text_eda.ipynb) | Анализ и очистка отзывов UCI |
| [02_images_eda](notebooks/02_images_eda.ipynb) | Анализ Oxford-IIIT Pet и рамок голов |
| [03_prepare_manual_reviews](notebooks/03_prepare_manual_reviews.ipynb) | Подготовка дополнительных отзывов к разметке |
| [04_text_training](notebooks/04_text_training.ipynb) | TF-IDF + логистическая регрессия и CatBoost |
| [05_image_training_resume](notebooks/05_image_training_resume.ipynb) | YOLO11n и Faster R-CNN с продолжением обучения |
| [06_generate_synthetic_pet_heads](notebooks/06_generate_synthetic_pet_heads.ipynb) | Генерация фотографий животных и автоматическая разметка голов |
| [07_yolo_full](notebooks/07_yolo_full.ipynb) | Полный train Oxford Pet: исходный, с ручными и искусственными данными |
| [08_yolo_small](notebooks/08_yolo_small.ipynb) | Малая выборка без дополнений, с ручными фото, с синтетикой и с обоими дополнениями |

В № 07 и № 08 искусственное дополнение состоит на 75% из фотографий FLUX из № 06 и на 25% из горизонтальных отражений из архива № 05. Доля считается от числа добавленных искусственных примеров. Отражаются только оригиналы Oxford Pet из обучающей части конкретного эксперимента. Встроенные случайные отражения YOLO отключены.

| Ноутбук и вариант | Oxford Pet | Ручные | FLUX | Отражения | Всего в train |
| --- | ---: | ---: | ---: | ---: | ---: |
| 07 baseline | 2 936 | 0 | 0 | 0 | 2 936 |
| 07 manual | 2 936 | 100 | 0 | 0 | 3 036 |
| 07 synthetic | 2 936 | 0 | 2 250 | 750 | 5 936 |
| 07 combined | 2 936 | 100 | 2 250 | 750 | 6 036 |
| 08 baseline | 200 | 0 | 0 | 0 | 200 |
| 08 manual | 200 | 100 | 0 | 0 | 300 |
| 08 synthetic | 200 | 0 | 75 | 25 | 300 |
| 08 combined | 200 | 100 | 75 | 25 | 400 |

В № 08 оба варианта с синтетикой используют одни и те же 38 кошек и 37 собак FLUX, а также отражения 12 кошек и 13 собак из выбранных 200 оригиналов. В № 07 на каждый вид приходится 1 125 фото FLUX и 375 отражений. Состав вариантов сохраняется в `composition.csv`, ID источников в `flux_ids.json` и `flip_parent_ids.json`.

№ 07 и № 08 используют одинаковые варианты и ручные фотографии, но различаются количеством исходных и искусственных изображений. Модели обучаются независимо с нуля. Валидация и тест содержат по 367 оригиналов Oxford Pet. Веса, состав выборок, `test_metrics.csv` и `comparison.png` сохраняются в `results/images/<имя ноутбука>/<ID запуска>/`.

## Среда и данные

Ноутбуки рассчитаны на Google Colab и папку `MyDrive/data-enrichment-coursework/`. Исходные данные, синтетические изображения, веса и результаты обучения хранятся на Google Drive. Для генерации изображений используется FLUX.1 Schnell и автоматическая разметка YOLO11n.

В экспериментах № 07 и № 08 контрольные точки сохраняются после каждой эпохи; состав выборок и метрики сохраняются в `results/images/<имя ноутбука>/<ID запуска>/` на Drive.

## Данные и результаты

- UCI: 3 000 исходных отзывов, после очистки 2 979; фиксированное разбиение хранится в [data/text](data/text/README.md).
- Ручные отзывы: исходные экспорты двух участников и 112 совпавших меток лежат в [annotation/text](annotation/text/README.md). В экспорте A2 есть предсказания, поэтому независимость разметки по файлам не подтверждена.
- [3 000 синтетических отзывов](data/text/synthetic/README.md) предназначены только для обучения. Их метки и разнообразие не проходили независимую проверку.
- Oxford-IIIT Pet: из 3 680 trainval ID пригодны 3 670. Разбиение и отражения описаны в [data/images](data/images/README.md).
- [100 ручных рамок](annotation/images/README.md): при IoU > 0,9 координаты A1 и A2 усредняются, иначе выбирается A1. Это автоматическое правило, а не дополнительная проверка правильности.
- `results/` содержит таблицы и сводки анализа; графики и сохранённые выводы находятся в ноутбуках. Исходные большие файлы и веса хранятся на Drive, а `.local-data/` и модельные веса исключены из Git.

## Источники

- [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) - CC BY 4.0, Kotzias (2015), [DOI](https://doi.org/10.24432/C57604).
- [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) - указана CC BY-SA 4.0; права на фотографии принадлежат их владельцам.
- [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) - источник ручных текстовых дополнений, на странице указана CC0.
- [Codebook](https://docs.google.com/document/d/1oGWzIBoeM9-Aeiu76H8AaAjfqK590-XYjxsKgj3P0Tc/edit) и [журнал](https://docs.google.com/document/d/1E4ee6-DXGrVtCHyEyz7J7g2HPwOV_6p_nQEP5hmiVmE/edit).
