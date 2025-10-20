# Newton Optimizer

ニュートン法ベースの汎用最適化ライブラリ

A flexible Newton-method based optimization library for Python.

## 概要 (Overview)

**Newton Optimizer**は、ニュートン法および準ニュートン法による数値最適化ライブラリです。ロボティクス、制御システム、機械学習など、幅広い応用に対応できる汎用的な設計となっています。

This library provides various Newton-based optimization algorithms including:
- Standard Newton method
- BFGS (Broyden-Fletcher-Goldfarb-Shanno)
- L-BFGS (Limited-memory BFGS)

## 特徴 (Features)

- **汎用性**: 様々な最適化問題に対応
- **柔軟性**: ユーザー定義の目的関数・制約条件
- **シンプル**: 直感的なAPI
- **効率的**: 数値微分、解析的微分の両方をサポート
- **拡張可能**: モジュラー設計で容易に拡張可能

## インストール (Installation)

```bash
# Clone this repository
git clone <repository-url>
cd claude_web_test

# Install dependencies
pip install numpy scipy
```

## クイックスタート (Quick Start)

### 基本的な使用例

```python
from newton_optimizer import minimize
import numpy as np

# Define objective function
def rosenbrock(x):
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

# Minimize
result = minimize(rosenbrock, x0=[0, 0], method='bfgs')

print(f"Solution: {result.x}")
print(f"Function value: {result.fun}")
```

### 勾配を提供する場合

```python
def func(x):
    return x[0]**2 + x[1]**2

def grad(x):
    return np.array([2*x[0], 2*x[1]])

result = minimize(func, x0=[5, 5], jac=grad, method='newton')
```

## サポートされている手法 (Methods)

### 1. Newton法 (`method='newton'`)

標準的なニュートン法。ヘッセ行列を使用した二次収束。

```python
result = minimize(func, x0, method='newton', jac=grad, hess=hess)
```

**利点**:
- 高速な二次収束
- 高精度

**欠点**:
- ヘッセ行列の計算コストが高い
- 初期値に敏感

### 2. BFGS法 (`method='bfgs'`)

準ニュートン法。ヘッセ行列を勾配情報から近似。

```python
result = minimize(func, x0, method='bfgs')
```

**利点**:
- ヘッセ行列不要
- 良好な収束特性
- **推奨**: 一般的な問題に最適

**欠点**:
- O(n²)のメモリ使用量

### 3. L-BFGS法 (`method='lbfgs'`)

限定メモリBFGS。大規模問題向け。

```python
result = minimize(func, x0, method='lbfgs', options={'m': 10})
```

**利点**:
- 省メモリ
- 大規模問題に適用可能

**欠点**:
- BFGSより若干遅い収束

## オプション (Options)

最適化の動作を制御するオプション:

```python
options = {
    'max_iter': 100,        # 最大反復回数
    'tol_grad': 1e-6,       # 勾配の許容誤差
    'tol_step': 1e-8,       # ステップサイズの許容誤差
    'tol_func': 1e-10,      # 目的関数値の許容誤差
    'verbose': 1,           # 出力レベル (0: なし, 1: 標準, 2: 詳細)
    'callback': callback_func,  # 各反復後に呼ばれる関数
    'store_history': True,  # 最適化履歴を保存
}

result = minimize(func, x0, options=options)
```

### Newton法専用オプション

```python
options = {
    'line_search': True,     # 線探索を使用
    'alpha_init': 1.0,       # 初期ステップサイズ
    'regularization': 1e-8,  # ヘッセ行列の正則化
}
```

### L-BFGS専用オプション

```python
options = {
    'm': 10,  # 保存するベクトル対の数
}
```

## 応用例 (Applications)

### ロボティクス: 逆運動学

```python
def forward_kinematics(theta):
    # 順運動学の計算
    ...
    return position

def ik_objective(theta):
    pos = forward_kinematics(theta)
    error = pos - target_position
    return np.sum(error**2)

# 逆運動学を解く
result = minimize(ik_objective, x0=initial_angles, method='bfgs')
joint_angles = result.x
```

### 軌道最適化

```python
def trajectory_cost(waypoints):
    # エネルギー + 滑らかさ
    energy = compute_energy(waypoints)
    smoothness = compute_smoothness(waypoints)
    return energy + 0.1 * smoothness

result = minimize(trajectory_cost, x0=initial_trajectory, method='lbfgs')
optimal_trajectory = result.x
```

### パラメータ推定

```python
def prediction_error(params):
    predictions = model(params, input_data)
    return np.mean((predictions - measured_data)**2)

result = minimize(prediction_error, x0=initial_params, method='bfgs')
estimated_params = result.x
```

## サンプルコード (Examples)

詳細なサンプルコードは `examples/` ディレクトリにあります:

- `example_basic.py`: 基本的な使用例
- `example_robotics.py`: ロボティクス・制御応用例
  - 2D逆運動学
  - 軌道最適化
  - システム同定
  - 把持力最適化

実行方法:

```bash
python newton_optimizer/examples/example_basic.py
python newton_optimizer/examples/example_robotics.py
```

## テスト (Testing)

テストスイートを実行:

```bash
python newton_optimizer/tests/test_optimizer.py
```

## API リファレンス

### `minimize(func, x0, method='bfgs', jac=None, hess=None, options=None)`

目的関数を最小化します。

**パラメータ:**
- `func` (callable): 目的関数 f(x)
- `x0` (array_like): 初期値
- `method` (str): 最適化手法 ('newton', 'bfgs', 'lbfgs')
- `jac` (callable, optional): 勾配関数
- `hess` (callable, optional): ヘッセ行列関数 (Newton法のみ)
- `options` (dict, optional): オプション設定

**戻り値:**
- `result` (OptimizationResult): 最適化結果
  - `x`: 最適解
  - `fun`: 目的関数値
  - `success`: 収束成功フラグ
  - `message`: 終了メッセージ
  - `nit`: 反復回数
  - `nfev`: 関数評価回数
  - `njev`: 勾配評価回数

### `NewtonOptimizer` クラス

```python
optimizer = NewtonOptimizer(method='bfgs')
result = optimizer.minimize(func, x0, options=options)
```

## プロジェクト構成

```
newton_optimizer/
├── __init__.py              # メインパッケージ
├── core/                    # コアアルゴリズム
│   ├── newton.py           # 標準ニュートン法
│   ├── bfgs.py             # BFGS/L-BFGS
│   ├── line_search.py      # 線探索
│   ├── optimizer.py        # メインインターフェース
│   └── result.py           # 結果クラス
├── utils/                   # ユーティリティ
│   ├── derivatives.py      # 数値微分
│   ├── convergence.py      # 収束判定
│   └── regularization.py   # 正則化
├── examples/               # 使用例
│   ├── example_basic.py
│   └── example_robotics.py
└── tests/                  # テスト
    └── test_optimizer.py
```

## 今後の拡張 (Future Extensions)

Phase 2以降で以下の機能を追加予定:

- [ ] ボックス制約対応
- [ ] 等式・不等式制約 (SQP法)
- [ ] トラストリージョン法
- [ ] ガウス-ニュートン法
- [ ] 疎行列対応
- [ ] 並列計算サポート
- [ ] 自動微分連携

## ライセンス (License)

MIT License

## 貢献 (Contributing)

プルリクエストやイシューを歓迎します。

## 参考文献 (References)

- Nocedal, J., & Wright, S. (2006). Numerical Optimization. Springer.
- Dennis, J. E., & Schnabel, R. B. (1996). Numerical Methods for Unconstrained Optimization and Nonlinear Equations.

## 開発者 (Developer)

Newton Optimizer Development Team

---

**使いやすく、拡張可能な最適化ライブラリを目指して開発しました。**
**フィードバックやご提案をお待ちしています！**
