import pandas as pd
import re

# 1. Load dataset
df = pd.read_csv(r"C:\Users\sdash\Downloads\india_news_2026-12-23.csv")

# 2. Check column names
print("Dataset Column:")
print(df.columns.tolist())

# IMPORTANT:
# Change 'text' to your actual news article column name.
# Change 'category' to your actual category column name.

TEXT_COLUMN = "Description"
CATEGORY_COLUMN = "category"

# 3. Remove missing values
df = df.dropna(subset=["headline","summary","category"])

# 4. Remove duplicate article
df = df.drop_duplicates(subset=["headline","summary"])

# 5. Combine headline and summary
df["news_text"]=(
    df["headline"].astype(str) + " " +
    df["summary"].astype(str)
)

# 6. Create text cleaning function
def clean_text(text):

    # Convert text into lowercase
    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', '',text)

    # Remove URLs
    text= re.sub(r'http\s+|www\s+', '',text)
    # Remove punctuation and special characters
    text = re.sub(r'[^a-zA-Z0-9\s]', '',text)
    # Remove extra space
    text = re.sub(r'\s+','',text).strip()
    return text
# 7. Apply cleaning
df["cleaned_text"]=df["news_text"].apply(clean_text)

# 8. Display cleaned data
print("\nOriginal and Cleaned News:")
print(df[["news_text", "cleaned_text", "caregory"]].head())

# 9. Save cleaned dataset
df.to_csv("dataset/cleaned_news.csv",index=False)
print("\nPreproccessing completed successfully!")
print("Cleaned dataset saved as cleaned_news.csv")

# 10. Display dataset information
print("\nFinal Dataset Shape:")
print(df.shape)

print("\nCategory Distribution:")
print(df["category"].value_counts())