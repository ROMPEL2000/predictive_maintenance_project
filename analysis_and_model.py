import streamlit as st
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, recall_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from pdm_model import prepare_features, train_and_split


def analysis_and_model_page():
    st.title("Анализ и модель")

    uploaded_file = st.file_uploader("Загрузите CSV-файл", type="csv")
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
            model, X_test, y_test = train_and_split(data)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            st.error("Не удалось прочитать CSV. Проверьте кодировку UTF-8, запятые и заголовки.")
            return
        except ValueError as exc:
            st.error(str(exc))
            return

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)

        st.subheader("Результаты оценки модели")
        st.write(f"**Accuracy:** {accuracy:.2f}")
        st.write(f"**ROC-AUC:** {auc:.2f}")
        st.write(f"**Average precision:** {average_precision_score(y_test, y_proba):.2f}")
        st.write(f"**Доля обнаруженных отказов (recall):** {recall_score(y_test, y_pred):.2f}")

        fig, ax = plt.subplots()
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', ax=ax)
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Ввод данных для прогноза")
        with st.form("input_form"):
            input_type = st.selectbox("Тип (Type)", options=['L', 'M', 'H'])
            air_temp = st.number_input("Температура воздуха [K]", value=300.0)
            process_temp = st.number_input("Температура процесса [K]", value=310.0)
            rotation_speed = st.number_input("Скорость вращения [rpm]", value=1500.0)
            torque = st.number_input("Крутящий момент [Nm]", value=40.0)
            tool_wear = st.number_input("Износ инструмента [min]", value=100.0)
            submitted = st.form_submit_button("Сделать прогноз")

        if submitted:
            # Преобразование данных в DataFrame
            input_dict = {
                'Type': [input_type],
                'Air temperature [K]': [air_temp],
                'Process temperature [K]': [process_temp],
                'Rotational speed [rpm]': [rotation_speed],
                'Torque [Nm]': [torque],
                'Tool wear [min]': [tool_wear],
            }

            input_df = prepare_features(pd.DataFrame(input_dict))

            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1]

            st.markdown("### Результат предсказания:")
            st.write("**Отказ оборудования**" if prediction == 1 else "**Оборудование работает нормально**")
            st.write(f"**Вероятность отказа:** {probability:.2f}")
