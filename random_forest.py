import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import seaborn as sns

# 0. 파일 불러오기~~
df = pd.read_csv('student_habits_performance.csv')
#df.info()

# 1. 전처리 과정
# 기본키인 student_id는 제거합니다.
df = df.drop("student_id", axis=1)

# 범주형 데이터들을 모두 수치형으로 전환 (One-Hot encoding)
categorical_cols = df.select_dtypes(include=['object', 'category']).columns
df = pd.get_dummies(df, columns=categorical_cols, dtype=int)

# 2. X / y 나누기
target_col = 'exam_score'  # 타깃 컬럼 이름
X = df.drop(target_col, axis=1)
y = df[target_col]

# 3. 학습 / 테스트 세트 분리
# Decision Tree와 동일하게, 
# 별도의 데이터셋이 존재하지 않으므로 존재하는 데이터셋을 분할하여 검증/테스트 데이터로 나눔.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. 랜덤포레스트 회귀 모델 생성 및 학습
model = RandomForestRegressor(
    n_estimators=200,       #트리의 갯수
    max_depth=None,         #깊이 지정 (None = 지정 안함 = 계속 계층이 생길 수 있음.)
    random_state=42,        #랜덤 시드
    n_jobs=-1               #CPU (-1는 최대한,모든...)
)

model.fit(X_train, y_train)

# 5. 예측 및 평가
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# 회귀 평가 지표
# MSE(Mean Squared Error): 예측 오차의 제곱 평균. 값이 작을수록 좋음. 큰 오차에 더 민감함.
# R2(R-squared): 결정계수. 0~1 사이 값이며 1에 가까울수록 설명력이 높은 모델.
print(f"MSE : {mse:.3f}")
print(f"R2: {r2:.3f}")

# 6. 중요 특성 시각화, 산점도
# 6.1 중요 특성 시각화
# 이는 트리에서 어떤 feature가 중요한지 측정한걸 시각화하는 의미입니다.
# Decision Tree에 안한 이유는,,, 각각 하나씩 이미지를 띄우고 싶어서.
# 여튼 이러한 중요도 때문에, Tree에서는 낮은 Fetrue가 제외되는 경우도 종종 있습니다.
importances = model.feature_importances_        #중요도
indices = np.argsort(importances)[::-1]         #평균값

plt.figure(figsize=(10, 6))
plt.title("Feature Importances")
plt.bar(range(len(importances)), importances[indices])
plt.xticks(range(len(importances)), X.columns[indices], rotation=90)
plt.tight_layout()
plt.show()

# 6.2 산점도
plt.figure(figsize=(7,7))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Performance")
plt.ylabel("Predicted Performance")
plt.title("Random Forest : Actual vs Predicted Performance")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  # 대각선 기준선
plt.grid(True)
plt.show()
