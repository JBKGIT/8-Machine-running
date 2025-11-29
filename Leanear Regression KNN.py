#파일 임포트
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

#파일 위치
df = pd.read_csv("student_habits_performance.csv")#파일경로

#----------------------데이터 전처리 1-1 start------------------------
#student_id는 기본키니까 예측에 의미없으니 삭제 
df = df.drop("student_id", axis=1)

#걸측치를 최빈값으로
df["parental_education_level"] = df["parental_education_level"].fillna( df["parental_education_level"].mode()[0] )
#df["parental_education_level"] 부모 학력 컬럼 하나 선택
#.mode 가장 많이 나온 값을 돌려줌
#.mode()[0] 최빈값이 여러 개일 수 있으니까 첫 번째 값 꺼냄
#.fillna(값) NaN을 그 값으로 채움
#전체 1000개가 대졸:500 고졸:300 대학원:100 중졸:9 NAN:91 이라고 치면 많이나온 '대졸'로 채우는것임

#범주형들을 수치형으로 변환
# 범주형 컬럼 선택
categorical_cols = [
    'gender', 'part_time_job', 'diet_quality', 
    'parental_education_level', 'internet_quality', 
    'extracurricular_participation'
]

#pandas함수임 범주형 컬럼을 0과 1로 된 여러 컬럼으로 변화함
# One-Hot Encoding, int 타입으로 변환
df_encoded = pd.get_dummies(df, columns=categorical_cols, dtype=int)
#--------------------데이터 전처리 1-1 end----------------

#--------------------변수 탐색 및 시각화 통계처리 1-2,3 start------------------

#기본 통계량 로그확인
#print(df_encoded.describe())
#print(df_encoded["age"].describe())

#수치형 변수 분포(히스토그램)
#df_encoded.hist(figsize=(15, 12))
#plt.tight_layout()
#plt.show()

#상관관계 분석
#plt.figure(figsize=(14, 10))
#sns.heatmap(df_encoded.corr(), cmap="coolwarm", annot=False)
#plt.title("Correlation Heatmap")
#plt.show()

#이상치 탐색
numeric_cols = [
    "age", "study_hours_per_day", "social_media_hours",
    "netflix_hours", "attendance_percentage",
    "sleep_hours", "exercise_frequency",
    "mental_health_rating", "exam_score"
]

#plt.figure(figsize=(15, 10))
#df_encoded[numeric_cols].boxplot()
#plt.xticks(rotation=45)
#plt.title("Boxplots of Numeric Variables")
#plt.show()
#--------------------변수 탐색 및 시각화 통계처리 1-2,3 end-------------------

#------------------------파생변수 추가---------------------
#총 여가 시간 (Free time)소셜 + 넷플릭스 → 공부 방해 요인
df_encoded["free_time"] = df_encoded["social_media_hours"] + df_encoded["netflix_hours"]
#학습 효율 비율 (Study Efficiency) 공부시간이 많아도 여가시간이 많으면 효율이 떨어짐
df_encoded["study_efficiency"] = df_encoded["study_hours_per_day"] / (df_encoded["free_time"] + 1)
#잠 대비 공부시간 비율 (Sleep–Study Balance)잠을 너무 적게 자면 성적 떨어짐 → 교차 변수
df_encoded["sleep_study_ratio"] = df_encoded["sleep_hours"] / (df_encoded["study_hours_per_day"] + 1)
#출석 × 공부시간
df_encoded["attendance_study"] = df_encoded["attendance_percentage"] * df_encoded["study_hours_per_day"]
#출석 × 정신건강
df_encoded["attendance_mental"] = df_encoded["attendance_percentage"] * df_encoded["mental_health_rating"]
#나이 대비 공부량
df_encoded["age_study_ratio"] = df_encoded["study_hours_per_day"] / df_encoded["age"]
#운동 여부 & 공부시간 교차항
df_encoded["exercise_study"] = df_encoded["exercise_frequency"] * df_encoded["study_hours_per_day"]
#건강 관련 종합 지수
df_encoded["lifestyle_score"] = (
    df_encoded["sleep_hours"] +
    df_encoded["exercise_frequency"] +
    df_encoded["diet_quality_Good"] * 1 -
    df_encoded["free_time"] * 0.5
)
#------------------------파생변수-------------------------

#-------------------- model start-------------------------
#훈련/테스트 분리

#타겟 컬럼(exam_score)를 제외한 나머지 모든 컬럼을 특징 axis =1은 열 기준제거의미
#X는 입력 y는 출력
X = df_encoded.drop("exam_score", axis=1)
y = df_encoded["exam_score"]
#X_train->학습용 입력 변수 X_test->테스트용 입력 변수 y_train->학습용 타겟 y_test->테스트용 타겟
#학습한 데이터에만 잘맞는지 새로운 데이터에도 잘맞는지 확인위해 나눔
#학습에만 사용하면 외워서 잘맞추는 과적합 발생확률 높음.
#전체데이터의 20%를 테스트용으로 80%를 학습용으로 사용함
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Linear Regression

#선형 회귀 모델 객체 생성 
#목적: 입력(X)와 출력(y) 사이의 선형 관계를 찾아 예측
lr = LinearRegression()
#모델 학습 회귀계수와 절편계산
lr.fit(X_train, y_train)

#학습한 모델로 X_test 데이터를 입력하여 예측
#결과 y_pred는 X_test에 대한 예측 시험 점수
y_pred_lr = lr.predict(X_test)
#평균 제곱 오차 계산 값이 작을수록 모델이 실제 데이터를 잘 맞춘것임
#print("MSE:", mean_squared_error(y_test, y_pred_lr))
#데이터 변동성을 얼마나 설명하는지 1에 가까울수록 좋음
#print("R2:", r2_score(y_test, y_pred_lr))

# 실제 시험 점수(y_test) vs 예측 점수(y_pred_lr) 산점도
# plt.figure(figsize=(8, 6))
# plt.scatter(y_test, y_pred_lr, alpha=0.6, color='blue')
# plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
# plt.xlabel("Actual Exam Score")#실제시험점수
# plt.ylabel("Predicted Exam Score (Linear Regression)") #예측시험점수
# plt.title("Actual vs Predicted Exam Scores") #실제vs예측시험점수
# plt.show()

#K-Nearest Neighbors 회귀

#n_neighbors=5 가장 가까운 5개의 데이터 참고해서 계산
knn = KNeighborsRegressor(n_neighbors=40, weights='distance')
knn.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)
print("MSE:", mean_squared_error(y_test, y_pred_knn))
print("R2:", r2_score(y_test, y_pred_knn))


# MSE, R² 계산
mse = mean_squared_error(y_test, y_pred_knn)
r2 = r2_score(y_test, y_pred_knn)

# 산점도 그리기
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_knn, alpha=0.6, color='green', label='Predicted vs Actual')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction (y=x)')
plt.xlabel("Actual Exam Score")
plt.ylabel("Predicted Exam Score (KNN)")
plt.title("Actual vs Predicted Exam Scores (KNN)")
plt.legend()

# MSE, R² 텍스트 표시
plt.text(0.05, 0.95, f"MSE: {mse:.2f}\nR²: {r2:.2f}", transform=plt.gca().transAxes,
         fontsize=12, verticalalignment='top', bbox=dict(facecolor='white', alpha=0.6))

plt.show()
#-------------------- model end--------------------------
#테스트

#for col in categorical_cols:
#    print(f"{col}: {df[col].unique().tolist()}")

#print(df.head())
#print(df.info())
#print(df.describe())
#print(df.isnull().sum())

# 1) 남아있는 결측치 확인
#결측치 : NaN값을 의미함
#print(df["parental_education_level"].isna().sum())

# 2) 컬럼 값 분포 확인
#print(df["parental_education_level"].value_counts())

# 3) 최빈값 확인
#최빈값 : 제일 분포가 많은거 HIGH School로 나옴
#print(df["parental_education_level"].mode()[0])

#전처리 이후 
#print(df_encoded.info())
