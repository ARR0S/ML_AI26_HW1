from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
# Приложение принимает признаки в том же формате, что X_train_fe/X_test_fe.
# Все обученные преобразования (StandardScaler, OneHotEncoder) находятся в Pipeline.


def load_model(path=BASE_DIR / "models" / "model.pickle"):
    with open(path, "rb") as file:
        return pickle.load(file)


def predict(df, model):
    required_columns = list(model.feature_names_in_)
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            "В CSV отсутствуют признаки: " + ", ".join(missing_columns)
        )

    return model.predict(df[required_columns])


# Интерфейс Streamlit
def main():
    st.set_page_config(
        page_title="Car Price Prediction",
        page_icon="🚗",
        layout="wide"
    )

    @st.cache_resource
    def get_model():
        return load_model()

    @st.cache_data
    def get_data():
        return pd.read_csv(BASE_DIR / "data" / "eda_data.csv")

    model = get_model()
    df = get_data()

    st.title("Прогнозирование стоимости автомобилей")
    st.markdown(
        "Анализ данных и прогнозирование стоимости автомобилей "
        "с помощью Ridge-регрессии."
    )

    eda_tab, prediction_tab, model_tab = st.tabs([
        "Анализ данных",
        "Прогнозирование",
        "Анализ модели"
    ])

    # 1. EDA
    with eda_tab:
        st.header("Exploratory Data Analysis")
        st.caption(
            "Графики строятся на предобработанной обучающей выборке. "
            "Пользовательский CSV используется только для прогнозирования."
        )

        @st.cache_data
        def get_correlation(data, method):
            if method == "PhiK (quantile binning)":
                import phik

                interval_cols = data.select_dtypes(include="number").columns.tolist()
                return data.phik_matrix(
                    interval_cols=interval_cols,
                    bins=10,
                    quantile=True,
                    njobs=1
                )
            return data.corr(method=method.lower(), numeric_only=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Количество автомобилей", len(df))
        col2.metric("Средняя стоимость", f"{df['selling_price'].mean():,.0f}")
        col3.metric("Медианная стоимость", f"{df['selling_price'].median():,.0f}")

        with st.expander("Обзор данных и описательные статистики"):
            st.dataframe(df.head(20))
            st.dataframe(df.describe().T)
            st.dataframe(df.describe(include="object").T)

        section = st.radio(
            "Раздел EDA",
            ["Числовые признаки", "Корреляции", "Категориальные признаки"],
            horizontal=True
        )

        if section == "Числовые признаки":
            st.subheader("Распределение цены и основные зависимости")
            fig, axes = plt.subplots(2, 2, figsize=(13, 9))
            sns.histplot(data=df, x="selling_price", bins=50, kde=True, ax=axes[0, 0])
            axes[0, 0].set_title("Распределение стоимости")
            axes[0, 0].set_xlabel("Стоимость")
            axes[0, 0].set_ylabel("Количество")

            for ax, col, title in zip(
                [axes[0, 1], axes[1, 0], axes[1, 1]],
                ["year", "max_power", "km_driven"],
                ["Год выпуска", "Мощность двигателя", "Пробег"]
            ):
                sns.scatterplot(data=df, x=col, y="selling_price", alpha=0.3, s=15, ax=ax)
                ax.set_title(f"Стоимость и {title.lower()}")
                ax.set_xlabel(title)
                ax.set_ylabel("Стоимость")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "Распределение цены скошено вправо. Более новые и мощные автомобили "
                "обычно стоят дороже, а увеличение пробега связано со снижением цены. "
                "Зависимость от года выпуска выглядит нелинейной."
            )

        elif section == "Корреляции":
            st.subheader("Корреляционные матрицы")
            method = st.selectbox(
                "Метод корреляции",
                ["Pearson", "Spearman", "PhiK (quantile binning)"]
            )
            with st.spinner("Расчёт корреляционной матрицы…"):
                matrix = get_correlation(df, method)
            is_phik = method.startswith("PhiK")
            fig, ax = plt.subplots(figsize=(15, 12) if is_phik else (12, 9))
            sns.heatmap(
                matrix, annot=True, fmt=".2f" if is_phik else ".3f",
                cmap="Reds" if is_phik else "coolwarm",
                vmin=0 if is_phik else -1, vmax=1,
                center=None if is_phik else 0, square=True, ax=ax
            )
            ax.set_title(f"{method} correlation matrix")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            explanations = {
                "Pearson": "Линейная связь между числовыми признаками. Особенно заметна связь мощности, объёма двигателя и крутящего момента.",
                "Spearman": "Монотонная связь по рангам. Зависимость цены от года выпуска выражена сильнее, чем по Пирсону.",
                "PhiK (quantile binning)": "Нелинейные связи числовых и категориальных признаков. Используется квантильное разбиение на 10 интервалов, как в ноутбуке. Высокие значения для name нужно интерпретировать осторожно из-за большого числа уникальных названий."
            }
            st.caption(explanations[method])
            with st.expander("Числовые значения матрицы"):
                st.dataframe(matrix.round(3))

        else:
            st.subheader("Распределение стоимости по категориям")
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            for col, ax in zip(["transmission", "owner", "fuel"], axes):
                sns.boxplot(data=df, x=col, y="selling_price", ax=ax, showfliers=False)
                ax.set_title(f"Selling price by {col}")
                ax.tick_params(axis="x", labelrotation=25)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                "Автомобили с автоматической коробкой обычно дороже, "
                "а медианная стоимость снижается с увеличением количества владельцев. "
                "Выбросы скрыты только на графиках, но не удалены из данных."
            )

    # 2. Prediction
    with prediction_tab:
        st.header("Прогнозирование стоимости")
        st.markdown(
            "Загрузите CSV-файл с подготовленными признаками "
            "в формате X_train_fe / X_test_fe из ноутбука. "
            "Масштабирование и кодирование car_model выполняет обученный Pipeline."
        )

        st.download_button(
            label="Скачать пример CSV",
            data=(BASE_DIR / "data" / "example.csv").read_bytes(),
            file_name="example.csv",
            mime="text/csv"
        )

        uploaded_file = st.file_uploader("Загрузите CSV-файл", type=["csv"])

        if uploaded_file is not None:
            try:
                file_bytes = uploaded_file.getvalue()
                input_df = pd.read_csv(uploaded_file)
                st.subheader("Загруженные данные")
                st.dataframe(input_df.head(20))

                if input_df.empty:
                    st.warning("CSV-файл не содержит объектов.")
                else:
                    # Сбрасываем старый результат при загрузке другого CSV.
                    if st.session_state.get("prediction_input") != file_bytes:
                        st.session_state.pop("prediction_result", None)
                        st.session_state["prediction_input"] = file_bytes

                    if st.button("Предсказать стоимость", type="primary"):
                        st.session_state.pop("prediction_result", None)
                        predictions = predict(input_df, model)
                        result = input_df.copy()
                        result["predicted_price"] = predictions.round(2)
                        st.session_state["prediction_result"] = result

                    if "prediction_result" in st.session_state:
                        result = st.session_state["prediction_result"]
                        st.success("Прогнозирование успешно завершено.")
                        st.subheader("Результаты прогнозирования")
                        st.dataframe(result)
                        st.download_button(
                            label="Скачать предсказания",
                            data=result.to_csv(index=False).encode("utf-8"),
                            file_name="predictions.csv",
                            mime="text/csv"
                        )
            except Exception as error:
                st.error(f"Ошибка обработки данных: {error}")
        else:
            st.session_state.pop("prediction_input", None)
            st.session_state.pop("prediction_result", None)

    # 3. Model Analysis
    with model_tab:
        st.header("Анализ обученной модели")

        pipeline = model
        preprocessor = pipeline.named_steps["preprocessor"]
        ridge_model = pipeline.named_steps["ridge"]

        col1, col2, col3 = st.columns(3)
        col1.metric("Модель", "Ridge")
        col2.metric("Alpha", ridge_model.alpha)
        col3.metric("Количество коэффициентов", len(ridge_model.coef_))

        st.subheader("Коэффициенты модели")

        weights = pd.DataFrame({
            "Feature": preprocessor.get_feature_names_out(),
            "Coefficient": ridge_model.coef_
        })

        weights["Feature"] = weights["Feature"].str.replace(
            r"^(num|model_name|remainder)__", "", regex=True
        )
        weights["Absolute coefficient"] = weights["Coefficient"].abs()
        weights = weights.sort_values("Absolute coefficient", ascending=False)

        top_n = st.slider(
            "Количество отображаемых признаков",
            min_value=5,
            max_value=len(weights),
            value=min(20, len(weights))
        )

        top_weights = weights.head(top_n).sort_values("Coefficient")
        colors = [
            "seagreen" if value >= 0 else "indianred"
            for value in top_weights["Coefficient"]
        ]

        fig, ax = plt.subplots(figsize=(12, max(5, top_n * 0.3)))
        ax.barh(top_weights["Feature"], top_weights["Coefficient"], color=colors)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_xlabel("Коэффициент")
        ax.set_ylabel("Признак")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Зелёным обозначены положительные коэффициенты, "
            "красным - отрицательные. Величины коэффициентов "
            "зависят от масштаба и способа кодирования признаков."
        )

        st.subheader("Таблица всех коэффициентов")
        st.dataframe(weights.reset_index(drop=True))



if __name__ == "__main__":
    main()
