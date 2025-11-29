import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split

# 0. 파일 불러오기~~
df = pd.read_csv('student_habits_performance.csv')
#df.info()
# 1. 전처리 과정
# 기본키인 student_id는 제거합니다.
df = df.drop("student_id", axis=1)

# 결측치를 최빈값을 대체하는 코드 
# ~> decision_tree에서는 해당 코드를 작성하여도 정확도 변화 없으므로 생략 시도.
#df["parental_education_level"] = df["parental_education_level"].fillna( df["parental_education_level"].mode()[0] )

# 범주형 데이터들을 모두 수치형으로 전환 (One-Hot encoding)
categorical_cols = df.select_dtypes(include=['object', 'category']).columns
df = pd.get_dummies(df, columns=categorical_cols, dtype=int)

# 2. 설정 (하이퍼 파라미터 부분)
TARGET_COLUMN = 'exam_score'
RANDOM_STATE = None     #랜덤 시드 
TEST_SIZE = 0.2         #테스트로 나눌 사이즈 0.2 = 20%
MAX_DEPTH = 4           #계층 깊이 

# 3. 데이터 분할 (별도의 데이터셋이 존재하지 않으므로 존재하는 데이터셋을 분할하여 검증/테스트 데이터로 나눔.)
x = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN].copy()

X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

# 4. 모델 학습
# # exam_score가 연속형 숫자이므로 DecisionTreeRegressor 사용
clf = DecisionTreeRegressor(max_depth=MAX_DEPTH, random_state=RANDOM_STATE)
clf.fit(X_train, y_train)

# 5. 예측 및 평가
y_pred = clf.predict(X_test)

# 회귀 평가 지표
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# 회귀 평가 지표
# MSE(Mean Squared Error): 예측 오차의 제곱 평균. 값이 작을수록 좋음. 큰 오차에 더 민감함.
# R2(R-squared): 결정계수. 0~1 사이 값이며 1에 가까울수록 설명력이 높은 모델.
print(f"MSE: {mse:.3f}")
print(f"R2: {r2:.3f}")

# 6. 결정트리 시각화, 산점도
# 6.1 트리 시각화
# 트리 모델에 별도로 설정이 없었기 때문에 완전 이진트리로 출력됨...
plt.figure(figsize=(40, 20))
plot_tree(
    clf,                        # 모델 변수명
    feature_names=x.columns,    # 구분된 feature
    filled=True,
    rounded=True,
    fontsize=8
)
plt.title(f"Decision Tree Regression Model (max_depth={MAX_DEPTH})", fontsize=20)
plt.tight_layout()# 그래프 잘림 방지
plt.show()

# 6.2 실제값 vs 예측값 산점도
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  # 대각선 라인
plt.xlabel("Actual exam_score")
plt.ylabel("Predicted exam_score")
plt.title("Decision Tree : Actual vs Predicted exam_score")
plt.grid(True)
plt.show()
