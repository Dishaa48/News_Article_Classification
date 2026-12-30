# PROJECT : SEARCH INDIAN NEWS HEADLINES
# STEP 1:GET THE CSV

# STEP 2:CHECK THAT PYTHON IS INSTALLED
# step 3:make a python is installed

# import csv
# file_path = r"C:\Users\sdash\Downloads\india_news_2026-12-23.csv"

# with open(file_path,encoding="utf-8-sig",newline="") as file:
#     news = list(csv.DictReader(file))

# print(f"Loaded {len(news)} news stories.")

# search_word = input("search the news:").strip().lower()

# matches = []
# for story in news:
#     searchable_text =" ".join([
#         story["category"] ,
#         story["headline"] ,
#         story["summary"] 
#     ]).lower()

#     if search_word and search_word in searchable_text:
#         matches.append(story)

# if matches:
#     for story in matches:
#         print(f"\n{story.get('headline', '')}")
#         print(story.get("summary", ''))
#         print(f"Category: {story.get('category', '')}")
# else:
#     print("No matching stories found.")


import pandas as pd
import numpy as np

# Step 1: Lord the dataset
df = pd.read_csv("dataset/news.csv")

# Step 2:Display first five rows
print("First five rows:")
print(df.head())

# Step 3: Display dataset shape
print("\nDataset shape:")
print(df.shape)

#  Step 4: Display column Names
print("\nColumn Names:")
print(df.columns)

# Step 5: Check dataset information
print("\nDataset Information:") 
df.info()

# step 6: Check missing values
print("\nMissing Vlaues:")
print(df.isnull().sum())

# Step 7: Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicate().sum())



