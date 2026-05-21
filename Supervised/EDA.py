import pandas as pd
import matplotlib.pyplot as mat


df = pd.read_csv(r"student_exam_scores.csv")
print(df.head())
print(df.describe())

print(df['attendance_percent'].corr(df['exam_score']))
print(df['hours_studied'].corr(df['exam_score']))
print(df['sleep_hours'].corr(df['exam_score']))
print(df['previous_scores'].corr(df['exam_score']))