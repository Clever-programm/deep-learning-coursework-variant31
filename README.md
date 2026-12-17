# Variant 31 — coursework project

Курсовая работа по классификации архитектурных стилей методом transfer learning и генерации пошаговых кулинарных инструкций.

## Материалы

- `coursework_variant_31_executed.ipynb` — выполненный ноутбук с результатами экспериментов.
- `coursework_variant_31.ipynb` — исходный ноутбук.
- `coursework_variant_31_report.docx` — итоговый отчёт.
- `recipe_experiment.py`, `llm_experiment.py` — код экспериментов с генерацией рецептов и языковыми моделями.
- `prepare_variant31_archive.py`, `data/monumai_variant31.zip` — подготовка и рабочий архив датасета MonuMAI (299 пикселей, JPEG 62).
- `prepare_transfer_archive.py` — функции извлечения атрибуции и отдельный вариант архива с папками train/val.
- `recipe_data/`, `recipe_outputs/`, `llm_results/`, `report_assets/` — использованные данные и результаты.

Эксперименты обучения рассчитаны на CUDA и NVIDIA RTX 3090 Ti; параметры, метрики и артефакты сохранены в ноутбуке и каталогах результатов.
