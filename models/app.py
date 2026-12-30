import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns

from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="News Article Classification",
    page_icon="📰",
    layout="wide"
)

st.title("📰 News Article Classification Dashboard")

st.write(
    "An NLP and Machine Learning application "
    "for automatically classifying news articles."
)

st.divider()

# ==========================================
# 2. SIDEBAR
# ==========================================

st.sidebar.title("Project Navigation")

st.sidebar.info(
    "Upload your news dataset and explore "
    "the classification results."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload News Dataset (CSV)",
    type=["csv"]
)

# ==========================================
# 3. TEXT PREPROCESSING FUNCTION
# ==========================================

def clean_text(text):

    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    # Remove punctuation and special characters
    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ==========================================
# 4. DATASET UPLOAD AND LOADING
# ==========================================

if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.header("1. Dataset Overview")

        # Select columns
        st.subheader("Select Dataset Columns")

        columns = df.columns.tolist()

        default_text = (
            "headline" if "headline" in columns
            else columns[0]
        )

        default_category = (
            "category" if "category" in columns
            else columns[-1]
        )

        text_column = st.selectbox(
            "Select News Headline Column",
            columns,
            index=columns.index(default_text)
        )

        summary_column = st.selectbox(
            "Select News Summary Column",
            ["None"] + columns,
            index=(
                columns.index("summary") + 1
                if "summary" in columns else 0
            )
        )

        category_column = st.selectbox(
            "Select Category Column",
            columns,
            index=columns.index(default_category)
        )

        if (
            text_column == category_column
            or summary_column == category_column
        ):
            st.error(
                "Please select different text and category columns."
            )
            st.stop()

        # Dataset preview
        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # ==========================================
        # 5. DATA CLEANING
        # ==========================================

        st.header("2. Data Preprocessing")

        original_rows = len(df)

        required_columns = [text_column, category_column]

        if summary_column != "None":
            required_columns.append(summary_column)

        df = df.dropna(subset=required_columns).copy()

        # Convert text and labels to strings
        df[text_column] = df[text_column].astype(str)
        df[category_column] = df[category_column].astype(str)

        if summary_column != "None":
            df[summary_column] = df[summary_column].astype(str)

            df["news_text"] = (
                df[text_column] + " " + df[summary_column]
            )
        else:
            df["news_text"] = df[text_column]

        # Remove duplicate articles
        df = df.drop_duplicates(
            subset=["news_text"]
        ).copy()

        # Clean news text
        df["cleaned_text"] = (
            df["news_text"].apply(clean_text)
        )

        # Remove empty text
        df = df[df["cleaned_text"].str.len() > 0].copy()

        # Remove empty category labels
        df = df[
            df[category_column].str.strip() != ""
        ].copy()

        st.success("Data preprocessing completed!")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Original Articles",
            original_rows
        )

        col2.metric(
            "Clean Articles",
            len(df)
        )

        col3.metric(
            "Removed Rows",
            original_rows - len(df)
        )

        st.subheader("Cleaned Dataset")

        st.dataframe(
            df[["news_text", "cleaned_text", category_column]].head(10),
            use_container_width=True
        )

        # Download cleaned dataset
        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Cleaned Dataset",
            data=csv_data,
            file_name="cleaned_news.csv",
            mime="text/csv"
        )

        # ==========================================
        # 6. EXPLORATORY DATA ANALYSIS
        # ==========================================

        st.header("3. Exploratory Data Analysis")

        st.subheader("News Category Distribution")

        category_counts = df[category_column].value_counts()

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.barplot(
            x=category_counts.index,
            y=category_counts.values,
            ax=ax
        )

        ax.set_xlabel("News Categories")
        ax.set_ylabel("Number of Articles")
        ax.set_title("News Articles by Category")

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # Pie chart
        st.subheader("Category Percentage")

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.pie(
            category_counts.values,
            labels=category_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title("News Category Percentage")

        st.pyplot(fig)
        plt.close(fig)

        # Word cloud
        st.subheader("News Word Cloud")

        all_text = " ".join(df["cleaned_text"].tolist())

        if all_text.strip():

            wordcloud = WordCloud(
                width=1000,
                height=400,
                background_color="white"
            ).generate(all_text)

            fig, ax = plt.subplots(figsize=(12, 5))

            ax.imshow(
                wordcloud,
                interpolation="bilinear"
            )

            ax.axis("off")

            st.pyplot(fig)
            plt.close(fig)

        # ==========================================
        # 7. PREPARE DATA FOR MACHINE LEARNING
        # ==========================================

        st.header("4. TF-IDF Vectorization")

        X = df["cleaned_text"]
        y = df[category_column]

        class_counts = y.value_counts()

        if len(class_counts) < 2:
            st.error(
                "At least two different categories are required."
            )
            st.stop()

        if class_counts.min() < 2:
            st.error(
                "Each category must contain at least two articles. "
                "Please check your dataset."
            )
            st.stop()

        st.write(
            "TF-IDF converts news articles into numerical "
            "features that machine learning models can understand."
        )

        st.info(
            "We use the same TF-IDF settings for all models "
            "to make the comparison fair."
        )

        # ==========================================
        # 8. TRAIN TEST SPLIT
        # ==========================================

        st.header("5. Training and Testing")

        number_of_classes = y.nunique()

        test_count = max(
            number_of_classes,
            int(np.ceil(len(df) * 0.2))
        )

        test_count = min(
            test_count,
            len(df) - number_of_classes
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_count,
            random_state=42,
            stratify=y
        )

        st.write("Training articles:", len(X_train))
        st.write("Testing articles:", len(X_test))

        # ==========================================
        # 9. MACHINE LEARNING MODELS
        # ==========================================

        st.header("6. Machine Learning Model Training")

        models = {

            "Naive Bayes": MultinomialNB(),

            "Logistic Regression": LogisticRegression(
                max_iter=1000
            ),

            "Support Vector Machine": LinearSVC(
                random_state=42
            )
        }

        results = {}
        trained_models = {}

        for model_name, classifier in models.items():

            pipeline = Pipeline([

                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=10000,
                        ngram_range=(1, 2),
                        stop_words="english"
                    )
                ),

                ("classifier", classifier)

            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            results[model_name] = accuracy

            trained_models[model_name] = pipeline

        st.success("All machine learning models trained successfully!")

        # ==========================================
        # 10. MODEL ACCURACY COMPARISON
        # ==========================================

        st.header("7. Model Performance Comparison")

        results_df = pd.DataFrame({

            "Model": list(results.keys()),

            "Accuracy": [
                round(value * 100, 2)
                for value in results.values()
            ]

        })

        st.dataframe(
            results_df,
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.barplot(
            data=results_df,
            x="Model",
            y="Accuracy",
            ax=ax
        )

        ax.set_title("Machine Learning Model Accuracy")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)

        plt.xticks(rotation=15)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # Best model
        best_model_name = max(
            results,
            key=results.get
        )

        best_model = trained_models[best_model_name]

        st.success(
            f"Best Model: {best_model_name} "
            f"({results[best_model_name] * 100:.2f}% accuracy)"
        )

        # ==========================================
        # 11. MODEL EVALUATION
        # ==========================================

        st.header("8. Model Evaluation")

        selected_model_name = st.selectbox(
            "Select Model for Detailed Evaluation",
            list(trained_models.keys())
        )

        selected_model = trained_models[selected_model_name]

        predictions = selected_model.predict(X_test)

        st.subheader("Classification Report")

        report = classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

        st.subheader("Confusion Matrix")

        labels = selected_model.classes_

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=labels
        )

        fig, ax = plt.subplots(figsize=(9, 6))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax
        )

        ax.set_xlabel("Predicted Category")
        ax.set_ylabel("Actual Category")
        ax.set_title("Confusion Matrix")

        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # ==========================================
        # 12. NEWS CATEGORY PREDICTION
        # ==========================================

        st.header("9. Predict News Category")

        st.write(
            "Enter a news headline and summary "
            "to predict its category."
        )

        with st.form("prediction_form"):

            headline = st.text_input(
                "News Headline"
            )

            summary = st.text_area(
                "News Summary"
            )

            submit = st.form_submit_button(
                "Predict News Category"
            )

        if submit:

            if not headline.strip() and not summary.strip():

                st.warning("Please enter news text.")

            else:

                new_news = clean_text(
                    headline + " " + summary
                )

                prediction = best_model.predict(
                    [new_news]
                )[0]

                st.success(
                    f"Predicted News Category: {prediction}"
                )

        st.divider()

        st.success(
            "News Article Classification Dashboard "
            "completed successfully!"
        )

    except Exception as e:

        st.error(f"An error occurred: {e}")

        st.info(
            "Check your CSV file, selected columns, "
            "and dataset contents."
        )

else:

    st.info(
        "Please upload your news CSV file using "
        "the sidebar to start the project."
    )

    st.subheader("Project Features")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            ### 📊 Data Analysis

            - Dataset preview
            - Data cleaning
            - Category distribution
            - Word cloud
            """
        )

    with col2:

        st.markdown(
            """
            ### 🤖 Machine Learning

            - TF-IDF
            - Naive Bayes
            - Logistic Regression
            - Support Vector Machine
            - News prediction
            """
        )

    
    
    
    
    
    
    
    
    
    
    
    
    