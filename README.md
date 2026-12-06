# Predictive Maintenance

Учебное веб-приложение для прогноза отказа оборудования по рабочим параметрам. Модель Random Forest обучается на загруженном CSV, а интерфейс Streamlit показывает оценку и позволяет проверить отдельный набор параметров.

**Python · pandas · scikit-learn · Streamlit · Matplotlib · Seaborn**

[Видеодемонстрация](demo.mp4) · [Код модели](analysis_and_model.py)

## Возможности

- Загрузка CSV с данными оборудования.
- Обучение Random Forest на обучающей выборке после стратифицированного разделения 80/20.
- Оценка Accuracy, ROC-AUC, Average Precision и доли обнаруженных отказов (recall), визуализация матрицы ошибок.
- Ручной ввод параметров: тип оборудования, температуры, скорость вращения, крутящий момент и износ инструмента.
- Прогноз класса и вероятности отказа.

## Запуск

Рекомендуемая среда — Python 3.10 с отдельным виртуальным окружением. Версии библиотек заданы в `requirements.txt`.

```bash
git clone https://github.com/ROMPEL2000/predictive_maintenance_project.git
cd predictive_maintenance_project
python -m venv .venv
```

Активируйте окружение:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Установите зависимости и запустите приложение:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Данные

Приложение рассчитано на CSV со схемой **AI4I 2020 Predictive Maintenance**. Скачайте архив по кнопке **Download** на [официальной странице UCI](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), распакуйте и загрузите `ai4i2020.csv` в интерфейсе. Данные синтетические и не включены в репозиторий.

Столбцы исходного файла UCI:

```text
UDI, Product ID, Type, Air temperature [K], Process temperature [K],
Rotational speed [rpm], Torque [Nm], Tool wear [min], Machine failure,
TWF, HDF, PWF, OSF, RNF
```

`Type` принимает значения `L`, `M`, `H`; целевой признак `Machine failure` — `0` или `1`. Для обучения нужны шесть входных признаков и целевой столбец. Идентификаторы, признаки видов отказа и прочие дополнительные столбцы игнорируются. Числовые признаки должны быть конечными числами без пропусков; обучающая и тестовая части должны содержать оба класса.

## Структура

| Файл | Назначение |
| --- | --- |
| `app.py` | Точка входа и навигация Streamlit |
| `analysis_and_model.py` | Загрузка CSV, оценка и форма прогноза |
| `pdm_model.py` | Проверка признаков, разделение данных и обучение |
| `presentation.py` | Презентация проекта внутри приложения |
| `requirements.txt` | Зависимости |
| `demo.mp4` | Видеодемонстрация |

## Ограничения

Это учебная реализация. Модель обучается заново на загруженном наборе данных. Оценка на случайной тестовой части синтетического набора не показывает качество модели на другом оборудовании или в будущем периоде.

## Проверка

```bash
python -m unittest discover -s tests -v
```
