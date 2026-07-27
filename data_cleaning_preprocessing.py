import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind


df = pd.read_csv("../data/raw-healthcare-dataset-stroke-data.csv")

# Display the first few rows of the dataset
print(df.head())


print(df.isnull().sum())

# duplicates kontrolü
duplicates = df.duplicated().sum()
print(f"Duplicate rows: {duplicates}")

# columnları yazdır isimleriyle birlikte
for col in df.columns:
    print(f"Column: {col}, Unique values: {df[col].nunique()}")

# unique değerleri yazdır
# gender için
print("Unique values in 'gender':", df["gender"].unique())
# kaç tane "other" var genderda say
print("Count of 'Other' in 'gender':", df["gender"].value_counts().get("Other", 0))
# other ı sil genderdan
df = df[df["gender"] != "Other"]
print(df.shape[0])
# age sütunundaki tam sayı olmayan değerleri say
non_integer_ages = df[df["age"] % 1 != 0]
print(non_integer_ages["age"].shape[0])
clean_non_integer_ages = non_integer_ages["age"].dropna()
print(clean_non_integer_ages.max())
print(clean_non_integer_ages.min())
# age sütunundaki clean non integer ages değerkerini sil
df = df[~df["age"].isin(clean_non_integer_ages)]
df.shape[0]

# unique değerleri yazdır
print(df["hypertension"].unique())
print(df["heart_disease"].unique())
print(df["ever_married"].unique())
print(df["work_type"].unique())
print(df["Residence_type"].unique())
print(df["smoking_status"].unique())
# smoking_status sütunundaki "Unknown" değerlerini say
unknown_smoking_status = df["smoking_status"].value_counts().get("Unknown", 0)
print(f"Count of 'Unknown' in 'smoking_status': {unknown_smoking_status}")
print(df.shape[0])
# smoking_status sütunundaki "Unknown" değerlerini nan yap
df["smoking_status"] = df["smoking_status"].replace("Unknown", np.nan)
print(df["smoking_status"].unique())
# eksik değerleri yazdır
print(df.isnull().sum())

# Eksikliklerin Matrisini Çizdir
plt.figure(figsize=(10, 6))
sns.heatmap(
    df[["bmi", "smoking_status"]].isnull(),
    cbar=False,
    yticklabels=False,
    cmap="viridis",
)
plt.title("BMI ve Smoking Status Eksiklik Dağılımı")
plt.show()

# Korelasyonuna Bak (İkisi birlikte mi kayboluyor?)
nullity_corr = df[["bmi", "smoking_status"]].isnull().corr()
print("\nEksiklik Korelasyon Matrisi:\n", nullity_corr)
# ikisi arasında bir benzerlik yok


# sadece sayısal değer olan sütunları seç
numeric_df = df.select_dtypes(include=[np.number])
# bu datayı bmi nan olan ve olmayan olarak ayır
bmi_missing = numeric_df[numeric_df["bmi"].isnull()]
bmi_not_missing = numeric_df[numeric_df["bmi"].notnull()]
# 2 dataframe için id ve bmi hariç mean al
bmi_missing_mean = bmi_missing.drop(columns=["id", "bmi"]).mean()
bmi_not_missing_mean = bmi_not_missing.drop(columns=["id", "bmi"]).mean()
# bu 2 dataframe'in meanleri arasında t testi yap

t_stat, p_value = ttest_ind(
    bmi_missing.drop(columns=["id", "bmi"]).dropna(),
    bmi_not_missing.drop(columns=["id", "bmi"]).dropna(),
    nan_policy="omit",
)
print(f"\nT-test sonuçları: t-statistic = {t_stat}, p-value = {p_value}")
# mcar değil onu bulduk şimdi mar testi yapıcaz


def plot_missingness_correlation(dataframe, target_cols):
    """
    BMI ve Smoker'ın eksiklik durumunun (1/0), diğer sayısal değişkenlerin
    DEĞERLERİ ile olan korelasyonunu çizer.
    """
    df_temp = dataframe.copy()

    # 1. Hedef sütunları 1 (Eksik) ve 0 (Dolu) olarak kodla
    for col in target_cols:
        df_temp[f"{col}_NA"] = df_temp[col].isnull().astype(int)

    # 2. Sadece sayısal sütunları al
    numeric_cols = df_temp.select_dtypes(include=[np.number]).columns

    # 3. Korelasyon hesapla
    # Sadece _NA ile bitenlerin, diğer normal değişkenlerle ilişkisine bakacağız
    corr_matrix = df_temp[numeric_cols].corr()

    # Hedef satırları (BMI_NA, smoker_NA) ve Kaynak sütunları (Yas, Gelir vb.) seç
    target_rows = [f"{col}_NA" for col in target_cols]
    source_cols = [c for c in numeric_cols if not c.endswith("_NA")]

    final_corr = corr_matrix.loc[target_rows, source_cols]

    # 4. Çizdir
    plt.figure(figsize=(10, 3))
    sns.heatmap(final_corr, cmap="coolwarm", annot=True, center=0, vmin=-1, vmax=1)

    plt.title("Eksiklik - Değer Korelasyonu")
    plt.yticks(rotation=0)
    plt.show()


# KULLANIM:
plot_missingness_correlation(df, ["bmi", "smoking_status"])

# worktype göre smoke status missing oranı ne kadar
smoking_missing_by_worktype = df.groupby("work_type")["smoking_status"].apply(
    lambda x: x.isnull().mean()
)
print("\nWork Type'a göre Smoking Status missing oranı:\n", smoking_missing_by_worktype)
