
# ETF Pair Trading 模块中文说明文档

本文档基于以下 5 个源码文件整理：

- `backtest(23).py`：walk-forward / dynamic-rerank 回测编排层。
- `bar_config(1).py`：日线 / 分钟线频率配置。
- `entry_exit_rules(15).py`：入场、离场、预期收益、协整检查规则。
- `pair_engine(15).py`：单个 pair 的执行回测引擎。
- `reranking(21).py`：候选 pair 的信号生成、训练期回测、稳健排序和 rerank 辅助函数。

文档目标不是逐行翻译源码，而是解释每个模块在整个 pair trading 框架中的职责、关键参数、函数输入输出，以及实际使用中容易踩坑的地方。

---

## 0. 整体架构关系

这几个文件可以理解成从底层到上层的 5 层：

```text
bar_config.py
  定义时间频率假设：日线、5min、1min、annualization、signal lag

entry_exit_rules.py
  定义策略规则：z-score 入场、预期收益过滤、协整过滤、止盈/止损/最长持仓离场

pair_engine.py
  单 pair 执行引擎：把 signal 转成仓位、成交、成本、借券费、PnL

reranking.py
  对候选 pairs 做训练期回测、生成 filtered signal、稳健评分、排序

backtest.py
  顶层 walk-forward / dynamic rerank 编排：切窗口、训练、rerank、cap、聚合组合结果
```

典型运行路径是：

```text
run_sliding_window_robust_validation()
    -> make_sliding_windows_from_prices()
    -> run_walkforward_backtest()
        -> run_test_with_dynamic_rerank()
            -> rank_candidates_for_trading()
                -> run_one_pair_ranking_backtest()
                    -> generate_rule_based_pair_signal()
                    -> run_pair_signal_backtest()
            -> apply_dynamic_rerank_caps()
            -> run_pair_signal_backtest() on capped signals
        -> portfolio report aggregation
```

如果你只是测试一个 pair 的执行逻辑，直接看 `entry_exit_rules.py` + `pair_engine.py` 就够。
如果你要做完整 walk-forward 研究，核心入口是 `backtest.py` 里的 `run_sliding_window_robust_validation()`。

---

# 1. `bar_config.py` - 频率配置模块

## 1.1 模块作用

`bar_config.py` 的目标是把“日线还是分钟线”相关假设集中管理，避免在代码里到处写：

```python
normalize_dates=True
trading_days_per_year=252
signal_lag_bars=1
summary_resample='D'
```

这对你现在的框架很重要，因为你正在做：

```text
日线参数估计 + 分钟线执行
```

这种 hybrid 模式下，参数窗口和执行窗口的频率不同，不能混用同一套 annualization 和日期归一化逻辑。

## 1.2 `BarConfig` 类

```python
@dataclass(frozen=True)
class BarConfig:
    name: str = "1d"
    normalize_dates: bool = True
    bars_per_day: int = 1
    bars_per_year: int = 252
    summary_resample: str | None = None
    summary_annualization: int = 252
    signal_lag_bars: int = 0
```

### 字段解释

| 字段 | 含义 | 对你的策略的影响 |
|---|---|---|
| `name` | 频率名称，例如 `1d`、`5min` | 主要用于记录和 diagnostics |
| `normalize_dates` | 是否把 timestamp 压成日期 | 日线应为 True；分钟线应为 False |
| `bars_per_day` | 每个交易日有多少根 bar | 5min 欧股 RTH 常用 78 |
| `bars_per_year` | 年化用的 bar 数 | 分钟线通常是 252 * bars_per_day |
| `summary_resample` | 统计指标是否先重采样 | 分钟执行通常设为 `'D'`，先按天聚合 PnL |
| `summary_annualization` | 统计指标年化因子 | 日度聚合后通常仍用 252 |
| `signal_lag_bars` | signal 滞后几根 execution bar | 分钟线通常设为 1，避免 close-to-close lookahead |

### 关键 property

```python
@property
trading_days_per_year -> int
```

这是向后兼容用的名字，实际返回的是 `bars_per_year`。对分钟线来说，它不一定是真的“交易日数”，而是“每年 bar 数”。

### `engine_kwargs()`

```python
def engine_kwargs(self, **overrides) -> dict[str, Any]
```

作用：把 `BarConfig` 转换成 `pair_engine.run_pair_signal_backtest()` 可以直接使用的参数。

示例输入：

```python
from pair_trading.bar_config import DAILY_BARS, make_intraday_bar_config

execution_bar_config = make_intraday_bar_config(
    "5min",
    bars_per_day=78,
    signal_lag_bars=1,
)

engine_kwargs = execution_bar_config.engine_kwargs(
    borrow_day_count="calendar",
    force_close_at_end=True,
)
```

示例输出：

```python
{
    "normalize_dates": False,
    "trading_days_per_year": 19656,   # 252 * 78
    "summary_resample": "D",
    "summary_annualization": 252,
    "signal_lag_bars": 1,
    "borrow_day_count": "calendar",
    "force_close_at_end": True,
}
```

这个输出通常被传给 `run_pair_signal_backtest()` 或上层 backtest 函数。

## 1.3 `DAILY_BARS`

```python
DAILY_BARS = BarConfig(
    name="1d",
    normalize_dates=True,
    bars_per_day=1,
    bars_per_year=252,
    summary_resample=None,
    summary_annualization=252,
    signal_lag_bars=0,
)
```

适合日线回测。因为日线 signal 已经是按日期处理，通常不用再 lag 一根 bar。

## 1.4 `make_intraday_bar_config()`

```python
def make_intraday_bar_config(
    name: str,
    *,
    bars_per_day: int,
    trading_days_per_year: int = 252,
    signal_lag_bars: int = 1,
    summary_resample: str | None = "D",
    summary_annualization: int | None = None,
) -> BarConfig
```

作用：创建分钟线 / 小时线使用的 `BarConfig`。

示例：5 分钟线。

```python
execution_bar_config = make_intraday_bar_config(
    name="5min",
    bars_per_day=78,
)
```

输出重点：

```python
BarConfig(
    name="5min",
    normalize_dates=False,
    bars_per_day=78,
    bars_per_year=19656,
    summary_resample="D",
    summary_annualization=252,
    signal_lag_bars=1,
)
```

解释：

- 执行在 5min bar 上，所以 `normalize_dates=False`。
- 信号滞后一根 bar，所以 `signal_lag_bars=1`。
- 绩效统计先按天聚合，所以 `summary_resample='D'`，Sharpe 年化用 252。

## 1.5 `bars_from_calendar_days()`

```python
def bars_from_calendar_days(days: float, bars_per_day: int) -> int
```

作用：把“天数”粗略转换成 bar 数。

示例输入：

```python
bars_from_calendar_days(5, bars_per_day=78)
```

示例输出：

```python
390
```

注意：这个函数只是简单乘法，不检查节假日和真实交易日。用于参数近似可以，严谨窗口切片仍应基于真实 price index。

## 1.6 常见配置建议

日线参数 + 15min 执行：

```python
param_bar_config = DAILY_BARS
execution_bar_config = make_intraday_bar_config(
    "15min",
    bars_per_day=26,
    signal_lag_bars=1,
)
```

日线参数 + 5min 执行：

```python
param_bar_config = DAILY_BARS
execution_bar_config = make_intraday_bar_config(
    "5min",
    bars_per_day=78,
    signal_lag_bars=1,
)
```

最重要的原则：

```text
日线参数：normalize_dates=True
分钟执行：normalize_dates=False
分钟执行：signal_lag_bars 通常至少为 1
分钟执行的绩效统计：summary_resample='D' 通常更合理
```

---

# 2. `entry_exit_rules.py` - 入场/离场规则模块

## 2.1 模块作用

这个文件定义的是“策略规则层”，它不直接计算真实成交和 PnL，而是回答这些问题：

```text
z-score 到多少才产生 raw signal？
raw signal 出现后，是否真的允许入场？
入场前预期收益是否覆盖成本？
入场前是否重新做协整检查？
持仓后什么时候离场？
每条腿应该买卖多少股？
```

它是 `reranking.generate_rule_based_pair_signal()` 的核心依赖。

## 2.2 `PairStrategyConfig`

```python
@dataclass(frozen=True)
class PairStrategyConfig:
    z_window: int = 126
    mean_method: str = "rolling"
    std_method: str = "ewm"
    ewm_adjust: bool = False
    entry_z: float = 2.0
    exit_z: float = 0.5
    cost_multiple: float = 2.0
    expected_profit_window: int | None = None
    coint_check_every_signal: bool = True
    coint_lookback: int = 120
    coint_pvalue_threshold: float = 0.05
    coint_min_obs: int = 90
    max_holding_days: int | None = 60
    max_holding_bars: int | None = None
    expected_borrow_days: float | None = None
    expected_borrow_bars: float | None = None
    include_expected_borrow_in_entry_cost: bool = True
    stop_loss_eur: float | None = None
    stop_loss_pct_of_capital: float | None = 0.03
    use_log: bool = True
    rounding: str = "floor"
    force_close_at_end_signal: bool = False
```

### 重要参数解释

| 参数 | 作用 | 常见设置 |
|---|---|---|
| `z_window` | 计算 spread mean/std 的窗口，单位是 bars | 日线 126；分钟线要按 bar 换算 |
| `mean_method` | 均值方法：`rolling` 或 `ewm` | rolling 更直观 |
| `std_method` | 标准差方法：`rolling` 或 `ewm` | ewm 对近期变化更敏感 |
| `entry_z` | 入场阈值 | 2.0、2.5、3.0 |
| `exit_z` | 回归离场阈值 | 0.5 或 0.0 |
| `cost_multiple` | 预期毛收益至少是 round-trip 成本的几倍 | 2.0 常见 |
| `coint_check_every_signal` | 每次入场前是否重新协整检查 | True 更保守 |
| `max_holding_days` | legacy 名字，但这里按 bars 解释 | 60 表示 60 bars |
| `max_holding_bars` | 新名字，优先级高于 `max_holding_days` | 建议以后用这个 |
| `expected_borrow_days` | 预计借券持有天数，按 calendar days | 用于入场成本估计 |
| `expected_borrow_bars` | 预计借券持有 bars | 当 days 没设时使用 |
| `stop_loss_pct_of_capital` | 按资金比例止损 | 0.03 表示亏 3% capital 止损 |
| `use_log` | 是否用 log spread | pair trading 通常 True |
| `rounding` | 股数取整方法：`floor` 或 `round` | floor 更保守 |

### 特别注意：`max_holding_days` 的含义

虽然名字叫 `max_holding_days`，但源码注释明确说 legacy 名字保留，实际是按 trading bars 计数。分钟线执行时，这一点非常重要：

```text
日线下 max_holding_days=60 -> 约 60 个交易日
5min 下 max_holding_days=60 -> 只有 60 根 5min bar，约半天
```

因此分钟线执行时建议显式使用：

```python
max_holding_bars = 60 * 78     # 约 60 个交易日的 5min bars
```

## 2.3 `round_signed_quantity()`

```python
def round_signed_quantity(raw_qty: float, rounding: str = "floor") -> int
```

作用：对有方向的股数取整。

示例：

```python
round_signed_quantity(12.8, "floor")   # 12
round_signed_quantity(-12.8, "floor")  # -12
round_signed_quantity(12.8, "round")   # 13
round_signed_quantity(-12.8, "round")  # -13
```

`floor` 的含义不是数学上的向负无穷，而是对绝对值向下取整再恢复符号，因此更保守。

## 2.4 `pair_target_quantities_on_entry()`

```python
def pair_target_quantities_on_entry(
    *,
    signal_value: float,
    price_1: float,
    price_2: float,
    beta: float,
    allocated_capital: float,
    rounding: str = "floor",
) -> dict[str, float | int]
```

作用：根据 signal、价格、beta 和资金，计算两条腿目标股数。

权重逻辑：

```text
denom = 1 + abs(beta)
w1 = 1 / denom
w2 = -beta / denom

target_notional_1 = signal * capital * w1
target_notional_2 = signal * capital * w2
```

signal 方向约定：

```text
+1 = long spread = long asset1, short asset2
-1 = short spread = short asset1, long asset2
```

示例输入：

```python
pair_target_quantities_on_entry(
    signal_value=1.0,
    price_1=100.0,
    price_2=50.0,
    beta=1.5,
    allocated_capital=10_000.0,
    rounding="floor",
)
```

计算：

```text
denom = 1 + 1.5 = 2.5
w1 = 0.4
w2 = -0.6
asset1 notional = +4,000 EUR
asset2 notional = -6,000 EUR
qty1 = 4000 / 100 = 40
qty2 = -6000 / 50 = -120
```

示例输出：

```python
{
    "qty_1": 40,
    "qty_2": -120,
    "raw_qty_1": 40.0,
    "raw_qty_2": -120.0,
    "target_notional_1": 4000.0,
    "target_notional_2": -6000.0,
}
```

## 2.5 `raw_entry_signal_from_zscore()`

```python
def raw_entry_signal_from_zscore(zscore: float, config: PairStrategyConfig) -> float
```

作用：把 z-score 转成原始入场方向。

规则：

```text
zscore <= -entry_z -> +1，long spread
zscore >= +entry_z -> -1，short spread
其他 -> 0，不入场
```

示例：

```python
cfg = PairStrategyConfig(entry_z=2.0)
raw_entry_signal_from_zscore(-2.3, cfg)  # +1.0
raw_entry_signal_from_zscore( 2.4, cfg)  # -1.0
raw_entry_signal_from_zscore( 1.5, cfg)  # 0.0
```

## 2.6 `evaluate_exit_rule()`

```python
def evaluate_exit_rule(
    *,
    position_signal: float,
    zscore: float,
    holding_days: int,
    open_trade_gross_pnl: float,
    allocated_capital: float,
    config: PairStrategyConfig,
) -> dict[str, Any]
```

作用：判断当前持仓是否应该离场。

离场优先级：

1. z-score 回归离场。
2. 最长持仓 bars 到期。
3. 固定欧元止损。
4. 按 allocated capital 比例止损。

示例：

```python
cfg = PairStrategyConfig(exit_z=0.5, max_holding_bars=60)

evaluate_exit_rule(
    position_signal=1.0,
    zscore=-0.3,
    holding_days=10,
    open_trade_gross_pnl=120.0,
    allocated_capital=10_000.0,
    config=cfg,
)
```

输出：

```python
{
    "should_exit": True,
    "exit_reason": "z_reversion_exit",
}
```

解释：long spread 入场时通常是 zscore 很负，回归到 `-exit_z` 以上就离场。这里 `-0.3 >= -0.5`，所以触发回归离场。

## 2.7 `estimate_expected_reversion_pnl()`

```python
def estimate_expected_reversion_pnl(
    *,
    signal_value: float,
    price_1: float,
    price_2: float,
    beta: float,
    spread_mean: float,
    allocated_capital: float,
    use_log: bool,
    rounding: str,
) -> dict[str, float | int]
```

作用：估计如果 spread 回到均值，asset1 这一侧能贡献多少预期毛收益。

log spread 下目标价格公式：

```text
spread = log(P1) - beta * log(P2)
如果 spread 回到 spread_mean：
target_P1 = exp(spread_mean + beta * log(P2))
```

预期收益：

```text
expected_gross_pnl = qty_1 * (target_price_1 - current_price_1)
expected_gross_pnl = max(expected_gross_pnl, 0)
```

示例输入：

```python
estimate_expected_reversion_pnl(
    signal_value=1.0,
    price_1=95.0,
    price_2=50.0,
    beta=1.0,
    spread_mean=np.log(100.0) - np.log(50.0),
    allocated_capital=10_000,
    use_log=True,
    rounding="floor",
)
```

输出大意：

```python
{
    "expected_gross_pnl": 250.0,       # 约等于 qty1 * (100 - 95)
    "target_price_1_at_mean": 100.0,
    "qty_1": 50,
    "qty_2": -100,
}
```

这个值用于入场前的 cost filter。

## 2.8 `run_pre_entry_cointegration_check()`

```python
def run_pre_entry_cointegration_check(
    *,
    pair_prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    signal_date: pd.Timestamp,
    lookback: int = 120,
    min_obs: int = 90,
    pvalue_threshold: float = 0.05,
    use_log: bool = True,
    normalize_dates: bool = True,
) -> dict[str, Any]
```

作用：在入场前，用 `signal_date` 之前的最近 lookback bars 重新做 Engle-Granger 协整检查。

输出字段：

```python
{
    "coint_pass": True / False,
    "coint_reason": "pass" / "insufficient_history" / "pvalue_too_high" / "coint_failed",
    "coint_pvalue": 0.032,
    "coint_stat": -3.5,
    "coint_nobs": 120,
}
```

注意：它只使用 `pair_prices.index < signal_date` 的历史数据，不看 signal 当天之后，避免未来函数。

## 2.9 `evaluate_entry_rule()`

```python
def evaluate_entry_rule(
    *,
    raw_signal: float,
    price_1: float,
    price_2: float,
    beta: float,
    expected_profit_spread_mean: float,
    allocated_capital: float,
    estimated_round_trip_cost: float,
    pair_prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    signal_date: pd.Timestamp,
    config: PairStrategyConfig,
    normalize_dates: bool = True,
) -> dict[str, Any]
```

作用：把 raw z-score signal 进一步过滤成真正可入场的 signal。

过滤顺序：

```text
1. raw_signal 是否非 0
2. expected_profit_spread_mean 是否已经可用
3. expected_gross_pnl >= cost_multiple * estimated_round_trip_cost
4. 如果开启 coint_check_every_signal，则重新做协整检查
```

示例输出：入场成功。

```python
{
    "allow_entry": True,
    "reject_reason": "",
    "expected_gross_pnl": 45.2,
    "estimated_round_trip_cost": 18.4,
    "expected_pnl_to_cost": 2.46,
    "qty_1": 40,
    "qty_2": -120,
    "coint_pass": True,
    "coint_pvalue": 0.031,
    "coint_stat": -3.6,
    "coint_nobs": 120,
}
```

示例输出：被成本过滤拒绝。

```python
{
    "allow_entry": False,
    "reject_reason": "expected_pnl_below_cost_multiple",
    "expected_gross_pnl": 12.0,
    "estimated_round_trip_cost": 10.0,
    "expected_pnl_to_cost": 1.2,
}
```

这就是你之前关心的“入场前 expected profit filter”。它在这里定义，并在 `reranking.generate_rule_based_pair_signal()` 中逐 bar 调用。

---

# 3. `pair_engine.py` - 单 pair 执行回测引擎

## 3.1 模块作用

`pair_engine.py` 是“执行层”。它不负责决定什么时候应该入场；它假设输入的 `signal` 已经由策略规则层生成。它的职责是：

```text
1. 校验 pair_data。
2. 对齐价格、signal、zscore。
3. 根据 signal 变化生成整数持仓。
4. 在每根 bar 上 mark-to-market。
5. 交易时收 commission / spread / slippage / external fees。
6. 持有 short leg 时收 borrow cost。
7. 输出 pair_daily、pair_trades、portfolio_summary、signal_frame。
```

## 3.2 输入数据结构 `pair_data`

`pair_data` 至少需要这些字段：

```python
pair_data = {
    "pair_prices": pair_prices,          # DataFrame, columns 包含 asset1/asset2
    "asset1": "CSPX",
    "asset2": "IWDA",
    "beta": 1.2,
    "signal": signal_series,            # 只能包含 -1, 0, +1
    "allocated_capital": 10_000.0,
}
```

可选字段：

```python
{
    "zscore": zscore_series,
    "pair_id": "CSPX/IWDA",
    "pair_rank": 3,
    "metadata": {...},
}
```

## 3.3 `_normalize_signal()`

作用：把 signal 变成干净的 `pd.Series`。

关键行为：

- 根据 `normalize_dates` 决定是否把 index 压成日期。
- 如果同一天/同一 timestamp 有重复 signal，取最后一个。
- 缺失值填 0。
- 只允许 `-1, 0, +1`。

如果 signal 里有 0.3、2 这类值，会直接报错。

## 3.4 `_validate_pair_data()`

作用：检查 `pair_data` 是否包含必要字段，并标准化价格和 signal。

主要检查：

```text
asset1 和 asset2 不能相同
beta 必须是有限数
allocated_capital 必须 > 0
pair_prices 必须能被 normalize_pair_prices 清洗成两列正价格
signal 必须是合法方向序列
```

输出是清洗后的 dict，供 `run_pair_signal_backtest()` 使用。

## 3.5 `_make_summary()`

作用：从逐 bar / 逐日 PnL 和 trades 生成单 pair 汇总指标。

输出字段包括：

```text
Start_Date, End_Date, N_Days, N_Bars
Total_Gross_PnL, Total_Net_PnL
Total_Trading_Cost, Total_Commission_Cost, Total_Spread_Cost, Total_Borrow_Cost
Final_Equity
Total_Return_on_Allocated_Capital
Annualized_Return_on_Allocated_Capital
Sharpe_on_Allocated_Capital
Max_Drawdown, Max_Drawdown_Pct
N_Trades, Total_Turnover, Entry_Count, Exit_Count, Flip_Count
```

分钟线执行时尤其注意：

```python
summary_resample="D"
summary_annualization=252
```

这样 Sharpe 是基于日聚合收益，而不是 5min bar 收益。

## 3.6 `run_pair_signal_backtest()`

```python
def run_pair_signal_backtest(
    pair_data,
    *,
    default_leg_cost=None,
    cost_by_asset=None,
    start=None,
    end=None,
    rounding="floor",
    borrow_day_count="calendar",
    trading_days_per_year=252,
    force_close_at_end=False,
    allow_short=True,
    normalize_dates=True,
    signal_lag_bars=0,
    summary_resample=None,
    summary_annualization=252,
    borrow_safety_multiplier=1.0,
) -> dict[str, Any]
```

### 参数解释

| 参数 | 含义 |
|---|---|
| `default_leg_cost` | 所有资产默认成本参数 |
| `cost_by_asset` | 每个资产单独成本表 |
| `start/end` | 执行回测截取范围 |
| `rounding` | 目标股数取整方式 |
| `borrow_day_count` | 借券费时间计算：`calendar` 或 `trading` |
| `trading_days_per_year` | 年化/按 bar 借券费因子 |
| `force_close_at_end` | 最后一根可执行 bar 强制 signal=0 |
| `allow_short` | 当前 pair long/short 必须允许 short；False 会报错 |
| `normalize_dates` | 日线 True，分钟线 False |
| `signal_lag_bars` | signal 滞后执行几根 bar |
| `summary_resample` | 绩效统计是否重采样 |
| `borrow_safety_multiplier` | 对借券费做保守放大 |

### signal lag 逻辑

如果 `signal_lag_bars=1`：

```text
bar t 产生的 signal
    -> bar t+1 执行/持有
```

这对分钟线非常重要，因为如果你用当前 5min close 算 z-score，又在同一根 close 成交，就会有 lookahead 风险。

### force close 逻辑

如果 `force_close_at_end=True`：

- 在 raw signal 层提前把最后可执行 bar 对应的 decision 设为 0。
- 在价格/signal join 之后，再把当前 pair 自己的最后一根有效 bar signal 设为 0。

这样可以解决某些 pair 没有全局最后一根 bar 价格、导致窗口结束没有平仓的问题。

### 示例输入

```python
out = run_pair_signal_backtest(
    pair_data={
        "pair_prices": prices[["CSPX", "IWDA"]],
        "asset1": "CSPX",
        "asset2": "IWDA",
        "beta": 1.1,
        "signal": signal,          # Series: -1/0/+1
        "zscore": zscore,
        "allocated_capital": 10_000,
    },
    default_leg_cost={
        "pricing_mode": "fixed",
        "commission_fixed": 3.0,
        "commission_rate": 0.0,
        "half_spread_bps": 2.5,
    },
    force_close_at_end=True,
    normalize_dates=False,
    signal_lag_bars=1,
    summary_resample="D",
    summary_annualization=252,
)
```

### 示例输出结构

```python
{
    "pair_daily": DataFrame,          # 每根 bar 或每个日期的持仓/PnL/成本
    "pair_trades": DataFrame,         # 每次换仓产生的交易记录
    "portfolio_summary": Series,      # 单 pair 汇总指标
    "signal_frame": DataFrame,        # 价格、signal、zscore 对齐后的 frame
    "pair_data": dict,                # 清洗后的 pair_data
}
```

### `pair_daily` 重要字段

```text
Date
Price_1, Price_2
Signal, Position_Signal
Qty_1, Qty_2
Position_Value_1, Position_Value_2
Gross_Exposure, Net_Exposure
Daily_Gross_PnL / Bar_Gross_PnL
Borrow_Cost
Commission_Cost, Spread_Cost, Slippage_Cost, External_Fees
Trading_Cost
Daily_Net_PnL / Bar_Net_PnL
Cum_Net_PnL, Equity
ZScore, ZScore_At_Decision_Bar, ZScore_At_Execution_Bar
```

### `pair_trades` 重要字段

通常包含：

```text
Date, Action, Asset, Qty_Change, Price, Trade_Value
Commission_Cost, Spread_Cost, Slippage_Cost, External_Fees, Trading_Cost
Pair_ID, Pair_Rank, Beta, Signal, ZScore
```

`Action` 可能是：

```text
entry
exit
flip
```

### 一个重要理解

`pair_engine.py` 本身不会重新判断 z-score 是否满足 entry_z。它只执行传进来的 signal。

所以如果你看到“不满足 z-score 也开仓”，需要检查的是上游：

```text
generate_rule_based_pair_signal()
apply_dynamic_rerank_caps()
signal_lag_bars 后的 signal 对齐
```

而不是优先怀疑 `pair_engine.py`。

---

# 4. `reranking.py` - 信号生成、候选回测与稳健排序模块

## 4.1 模块作用

`reranking.py` 连接了“候选 pair 选择结果”和“可交易策略回测”。它做的事情包括：

```text
1. 对每个 pair 估计 alpha/beta。
2. 计算 spread、rolling/ewm mean/std、z-score。
3. 生成 raw entry signal。
4. 调用 entry_exit_rules 做成本过滤、协整过滤、离场规则。
5. 调用 pair_engine 做训练期交易模拟。
6. 对候选 pair 按 PnL、Sharpe、zero crossing、稳定性等做 robust ranking。
7. 支持 joblib 并行和 tqdm 进度条。
```

## 4.2 `parallel_map_with_progress()`

```python
def parallel_map_with_progress(
    func,
    tasks,
    *,
    n_jobs=1,
    parallel_backend="loky",
    show_progress=False,
    desc=None,
    leave=True,
    max_nbytes="10M",
)
```

作用：带进度条的并行 map。

设计重点：

```text
输出顺序必须和输入顺序一致
并行不应改变数值结果
大 DataFrame 不应被 worker closure 捕获
```

示例：

```python
results = parallel_map_with_progress(
    func=run_one_task,
    tasks=tasks,
    n_jobs=6,
    show_progress=True,
    desc="Ranking candidates",
)
```

输出：

```python
[
    result_for_task_0,
    result_for_task_1,
    result_for_task_2,
    ...
]
```

即使并行完成顺序不同，函数会按原 task 顺序重新排序。

## 4.3 `estimate_pair_regression_params()`

```python
def estimate_pair_regression_params(
    *,
    prices,
    asset1,
    asset2,
    start=None,
    end=None,
    use_log=True,
    min_obs=60,
    fallback_alpha=None,
    fallback_beta=None,
    normalize_dates=True,
) -> dict[str, Any]
```

作用：在指定窗口内估计：

```text
Asset_1 = alpha + beta * Asset_2 + residual
```

如果 `use_log=True`，则估计：

```text
log(Asset_1) = alpha + beta * log(Asset_2) + residual
```

成功输出：

```python
{
    "alpha": 0.12,
    "beta": 1.05,
    "n_obs": 126,
    "start": Timestamp(...),
    "end": Timestamp(...),
    "use_log": True,
    "beta_source": "rolling_ols",
    "estimation_error": "",
    "r_squared": 0.91,
    "spread_mean": 0.0012,
    "spread_std": 0.015,
}
```

失败输出示例：

```python
{
    "alpha": fallback_alpha,
    "beta": fallback_beta,
    "n_obs": 42,
    "beta_source": "fallback_row_insufficient_obs",
    "estimation_error": "insufficient_obs",
}
```

## 4.4 `compute_spread()`

```python
def compute_spread(pair_prices, asset1, asset2, beta, use_log=True, alpha=0.0)
```

作用：计算残差 spread。

log 模式：

```text
spread = log(P1) - alpha - beta * log(P2)
```

非 log 模式：

```text
spread = P1 - alpha - beta * P2
```

注意：`alpha` 默认是 0，是为了保持旧版行为。daily 参数 + minute 执行的 hybrid 模式应该传入参数窗口估计出的 alpha。

## 4.5 `build_signal_features()`

```python
def build_signal_features(pair_prices, asset1, asset2, beta, config)
```

作用：根据 rolling/ewm 方法生成策略特征：

```python
{
    "Spread": spread,
    "Spread_Mean": spread_mean,
    "Spread_Std": spread_std,
    "ZScore": zscore,
    "Expected_Profit_Spread_Mean": expected_profit_mean,
}
```

其中：

```text
ZScore = (Spread - Spread_Mean) / Spread_Std
```

`Expected_Profit_Spread_Mean` 可以使用独立窗口：

```python
expected_profit_window
expected_profit_mean_method
expected_profit_ewm_adjust
```

如果这些没设，就回退到 z-score 的窗口和方法。

## 4.6 `build_signal_features_from_parameter_snapshot()`

```python
def build_signal_features_from_parameter_snapshot(
    pair_prices,
    asset1,
    asset2,
    *,
    alpha,
    beta,
    spread_mean,
    spread_std,
    expected_profit_spread_mean=None,
    use_log=True,
)
```

作用：在分钟线执行时，使用“冻结的日线参数快照”来计算当前分钟线 z-score。

这是 hybrid 模式的关键函数：

```text
alpha/beta/spread_mean/spread_std 来自日线参数窗口
当前 spread 来自分钟线价格
zscore = (当前分钟 spread - 日线 spread_mean) / 日线 spread_std
```

示例输入：

```python
features = build_signal_features_from_parameter_snapshot(
    minute_prices,
    "CSPX",
    "IWDA",
    alpha=0.01,
    beta=1.15,
    spread_mean=0.0,
    spread_std=0.02,
    use_log=True,
)
```

示例输出：

```text
DataFrame columns:
Spread, Spread_Mean, Spread_Std, ZScore, Expected_Profit_Spread_Mean
```

## 4.7 rerank-time quality filters

### `compute_pair_quality_filter_metrics()`

```python
def compute_pair_quality_filter_metrics(
    *,
    prices,
    asset1,
    asset2,
    train_start,
    train_end,
    beta_full,
    use_log=True,
    beta_short_lookback_bars=63,
    recent_shock_lookback_bars=20,
    min_obs=30,
    normalize_dates=True,
) -> dict[str, Any]
```

作用：在每次 rerank 时计算 pair 稳定性指标。

四个核心指标：

| 指标 | 含义 |
|---|---|
| `Normalized_Gap_Train_End` | 两条腿从 train start 归一到 100 后，train end 的绝对差距 |
| `Spread_Mean_Shift_Std` | 训练窗口前半段和后半段 spread 均值漂移，除以 full-window spread std |
| `Beta_Relative_Change` | 短窗口 beta 相对 full-window beta 的变化 |
| `Recent_Max_Abs_Return` | 最近窗口内任一腿的最大绝对收益 |

这些不是逐 bar signal filter，而是 rerank snapshot 的稳定性闸门。

### `evaluate_pair_quality_filters()`

```python
def evaluate_pair_quality_filters(
    metrics,
    *,
    max_normalized_gap_at_train_end=None,
    max_spread_mean_shift_std=None,
    max_beta_relative_change=None,
    max_recent_abs_return=None,
) -> tuple[bool, str]
```

作用：根据阈值判断 quality metrics 是否通过。

示例：

```python
passed, reason = evaluate_pair_quality_filters(
    metrics,
    max_normalized_gap_at_train_end=15,
    max_spread_mean_shift_std=1.5,
    max_beta_relative_change=0.4,
    max_recent_abs_return=0.08,
)
```

可能输出：

```python
(True, "pass")
```

或者：

```python
(False, "normalized_gap_too_high")
```

## 4.8 `_entry_filter_round_trip_cost()`

作用：决定 entry filter 用哪个 round-trip cost。

逻辑是：

```text
优先使用 estimate_round_trip_trade_cost() 返回的 total_round_trip_cost
如果可用 side-specific bps，也会体现在 round-trip cost 中
否则回退到 2 * one_way_trade_cost
```

这和真实 engine 里的逐笔成本不是一回事：

```text
entry filter cost = 入场前判断是否值得交易的估算成本
engine trading cost = 真正成交时逐笔扣的成本
```

这两个值应该接近，但不一定完全一样。

## 4.9 `generate_rule_based_pair_signal()`

```python
def generate_rule_based_pair_signal(
    *,
    pair_prices,
    asset1,
    asset2,
    beta,
    allocated_capital,
    cost_asset1,
    cost_asset2,
    config,
    trade_start=None,
    normalize_dates=True,
    parameter_snapshot=None,
) -> dict[str, Any]
```

作用：生成最终用于执行的 filtered signal。

它内部是一个逐 bar 状态机：

```text
如果还没持仓：
    计算 raw z-score signal
    如果 raw signal != 0：
        估计 round-trip cost
        估计 expected reversion PnL
        可选：做协整检查
        如果全部通过，则入场，signal = +1/-1

如果已经持仓：
    计算当前 open trade gross pnl
    检查 z-score 回归 / max holding bars / stop loss
    如果触发离场，则 signal = 0
    否则保持原 position_signal
```

输出结构：

```python
{
    "signal": Series,           # 最终 -1/0/+1 signal
    "zscore": Series,           # z-score
    "features": DataFrame,      # Spread/Mean/Std/ZScore 等
    "diagnostics": DataFrame,   # 每根 bar 的 entry/exit 诊断
}
```

### diagnostics 重要字段

```text
Raw_Signal
Signal
Entry_Accepted
Entry_Reject_Reason
Expected_Gross_PnL
Estimated_Round_Trip_Cost
Expected_PnL_To_Cost
Coint_Pass
Coint_PValue
Holding_Bars
Holding_Calendar_Days
Open_Trade_Gross_PnL
Exit_Reason
```

如果你发现某个时点 signal 没开仓，第一优先看 diagnostics：

```python
diag.loc[diag["Raw_Signal"] != 0, [
    "Raw_Signal",
    "Entry_Accepted",
    "Entry_Reject_Reason",
    "Expected_Gross_PnL",
    "Estimated_Round_Trip_Cost",
    "Expected_PnL_To_Cost",
    "Coint_PValue",
]]
```

### 示例输出片段

```text
Date                 ZScore  Raw_Signal  Entry_Accepted  Entry_Reject_Reason
2025-01-02 10:15     -2.3    1.0         False           expected_pnl_below_cost_multiple
2025-01-02 10:30     -2.6    1.0         True            
2025-01-03 14:00     -0.4    0.0         False           
```

这里真正入场发生在 10:30，因为 10:15 虽然 z-score 触发了 raw signal，但成本收益过滤没通过。

## 4.10 `run_one_pair_ranking_backtest()`

作用：对单个候选 pair 做训练期回测。

流程：

```text
1. 从 row 中解析 Asset_1 / Asset_2 / beta。
2. 可选：在 beta_lookback_start/end 上重新估计 beta。
3. resolve 两条腿成本。
4. 生成 rule-based signal。
5. 调用 run_pair_signal_backtest()。
6. 把 strategy diagnostics 和 pair_data 附加到结果里。
```

这个函数通常不直接在 notebook 中单独调用，而是由 `rank_candidates_for_trading()` 并行调用。

## 4.11 `add_robust_ranking()`

```python
def add_robust_ranking(
    summary,
    diagnostics,
    *,
    score_weights=None,
    min_net_pnl=None,
    min_sharpe=None,
    min_zero_crossings_per_year=1.0,
    use_filters_as_hard_gate=False,
    drift_last_n_days=60,
)
```

作用：给训练期回测 summary 加上 robust rank。

它通常会结合：

```text
Total_Net_PnL
Sharpe_on_Allocated_Capital
Max_Drawdown
Zero_Crossings_Per_Year
近期漂移/稳定性 diagnostics
```

输出是在原 summary 上增加 ranking 相关列，例如：

```text
Robust_Rank
Robust_Filter_Pass
Final_Rank_Score
Zero_Crossings
Zero_Crossings_Per_Year
```

具体列名取决于 summary/diagnostics 里是否有对应字段。

## 4.12 `rank_candidates_for_trading()`

```python
def rank_candidates_for_trading(
    *,
    candidates,
    prices,
    allocated_capital_per_pair,
    default_leg_cost,
    cost_by_asset,
    config,
    signal_start=None,
    trade_start=None,
    end=None,
    n_pairs=None,
    sort_by=None,
    ascending=False,
    engine_kwargs=None,
    continue_on_error=True,
    show_progress=True,
    score_weights=None,
    min_net_pnl=None,
    min_sharpe=None,
    min_zero_crossings_per_year=1.0,
    use_filters_as_hard_gate=False,
    reestimate_beta=False,
    beta_lookback_start=None,
    beta_lookback_end=None,
    beta_min_obs=60,
    n_jobs=1,
    parallel_backend="loky",
    normalize_dates=True,
) -> dict[str, Any]
```

作用：对候选池批量训练期回测，并排序。

示例输入：

```python
rank_out = rank_candidates_for_trading(
    candidates=candidates_df,
    prices=daily_prices,
    allocated_capital_per_pair=10_000,
    default_leg_cost=default_leg_cost,
    cost_by_asset=cost_by_asset,
    config=train_config,
    signal_start="2024-01-01",
    trade_start="2024-02-01",
    end="2024-06-30",
    n_pairs=100,
    n_jobs=6,
    show_progress=True,
)
```

输出结构：

```python
{
    "summary": robust_summary_df,
    "raw_summary": raw_summary_df,
    "daily": daily_df,
    "trades": trades_df,
    "diagnostics": diagnostics_df,
    "errors": errors_df,
    "by_pair": {result_index: engine_output},
    "config": config,
}
```

这一步输出的 `summary` 通常用于选 top N pair 进入测试期。

---

# 5. `backtest.py` - walk-forward / dynamic-rerank 编排模块

## 5.1 模块作用

`backtest.py` 是最上层的回测编排文件。它把前面几个模块串起来，实现：

```text
1. 外层滑动窗口 train/test 切分。
2. 每个 test 窗口内部可以定期 rerank。
3. 每次 rerank 用过去 lookback bars 重新训练/排序。
4. 对选中的 pairs 重新估计 beta 和 quality filters。
5. 生成每个 pair 的独立 signal。
6. 应用 portfolio cap，例如最多同时持有 3 个 pairs。
7. 对 cap 后的 signal 调用 pair_engine 执行。
8. 汇总组合 daily/trades/diagnostics/portfolio report。
```

## 5.2 价格输入：`prices` vs `param_prices` vs `execution_prices`

`backtest.py` 支持两种模式。

### 旧模式：同一份价格

```python
run_sliding_window_robust_validation(
    candidates=candidates,
    prices=prices,
    ...
)
```

这适合日线参数 + 日线执行。

### 新模式：参数价格和执行价格分开

```python
run_sliding_window_robust_validation(
    candidates=candidates,
    param_prices=daily_prices,
    execution_prices=minute_prices,
    param_bar_config=DAILY_BARS,
    execution_bar_config=make_intraday_bar_config("5min", bars_per_day=78),
    use_parameter_snapshot_for_signal=True,
    ...
)
```

这适合你的目标：日线找参数，分钟线找入场/离场。

## 5.3 `_resolve_frequency_configs()`

作用：把旧的 `normalize_dates` 参数和新的 `BarConfig` 参数统一起来。

输出：

```python
(
    param_normalize_dates,
    execution_normalize_dates,
    train_engine_kwargs,
    execution_engine_kwargs,
)
```

关键点：

```text
训练期 ranking 用 parameter bars，不应该误继承分钟线 annualization。
测试期 execution 用 execution bars，应该使用 execution_bar_config 的 signal_lag_bars / summary_resample。
```

## 5.4 `_map_execution_start()` / `_map_execution_end()`

作用：把参数日期映射到执行 bar 时间。

例如参数窗口 test_start 是：

```text
2025-01-02 00:00:00
```

如果执行数据是 5min bar，`_map_execution_start()` 会映射到当天第一根可用 5min bar，例如：

```text
2025-01-02 09:00:00
```

`_map_execution_end()` 对 midnight 日期会包含完整当天，映射到当天最后一根执行 bar。

## 5.5 `_select_test_rows_from_train_summary()`

作用：从训练期 summary 选出测试期要交易的原始 candidate rows。

重要设计：

```text
train_summary 只定义排序和筛选。
真正进入 test snapshot 的 row 必须从原始 results/candidates 表拿。
```

这样可以避免把训练期回测结果列误当成原始 candidate 参数。

## 5.6 `_enrich_selected_row_for_rerank()`

作用：每次 rerank 后，为选中的 pair 生成测试期 snapshot。

它会做两类估计：

```text
1. quality beta / quality metrics：用于稳定性过滤。
2. trade beta：用于实际交易 signal 和 engine。
```

输出 row 会增加：

```text
Rerank_ID, Rerank_Start, Rerank_End
Rerank_Train_Start, Rerank_Train_End
Beta, Hedge_Ratio, Beta_Used, Alpha_Used
Beta_Source, Beta_Est_Start, Beta_Est_End, Beta_Est_NObs, Beta_Est_R2
Quality_Filter_Pass, Quality_Filter_Reason
Normalized_Gap_Train_End, Spread_Mean_Shift_Std, Beta_Relative_Change, Recent_Max_Abs_Return
```

## 5.7 `_build_pair_item_task()`

作用：把一个 rerank snapshot row 转换成可执行的 pair item。

流程：

```text
1. 解析 asset1/asset2/beta。
2. 截取执行价格窗口。
3. resolve 两条腿成本。
4. 调用 generate_rule_based_pair_signal() 生成独立 signal。
5. 打包 pair_data、metadata、diagnostics。
```

这个函数通常在并行 worker 中运行。

## 5.8 `apply_dynamic_rerank_caps()`

```python
def apply_dynamic_rerank_caps(
    pair_items,
    *,
    rerank_periods,
    max_active_pairs=3,
    max_active_occurrences_per_asset=None,
    keep_open_positions_on_rerank=True,
    allow_stale_signal_entry_on_rerank=False,
) -> tuple[dict[Any, pd.Series], pd.DataFrame]
```

作用：在多个候选 pair 的独立 signal 之上，施加组合层 cap。

它解决的问题是：

```text
每个 pair 单独看可能都想开仓，
但组合层最多只能同时持有 N 个 pair，
或者同一个 ETF 最多同时出现在 M 个 active pair 中。
```

### 核心规则

1. 已经接受的持仓继续持有，直到自己的独立 signal 退出。
2. 每天/每根 bar 按当前 rerank rank 顺序考虑新入场。
3. 只有 `Entry_Accepted=True` 的新入场 bar 才允许打开新仓，避免 stale signal 后补开仓。
4. 如果超过 `max_active_pairs`，拒绝该 signal episode，并记录 `rejected_by_max_active_cap`。
5. 如果违反 `max_active_occurrences_per_asset`，拒绝并记录 `rejected_by_active_asset_cap`。
6. 如果 `keep_open_positions_on_rerank=False`，rerank 后不在当前 eligible 列表里的持仓会被强制退出。

### 输出

```python
gated_signal, cap_log = apply_dynamic_rerank_caps(...)
```

`gated_signal`：

```python
{
    candidate_key_1: Series(-1/0/+1),
    candidate_key_2: Series(-1/0/+1),
}
```

`cap_log` 记录组合 cap 事件，例如：

```text
accepted_entry
accepted_exit
rejected_by_max_active_cap
rejected_by_active_asset_cap
stale_signal_entry_skipped
rejected_episode_finished
rerank_forced_exit_not_in_current_rank
```

### 重要排错用途

如果你发现“明明有 signal 但没有开仓”，先查：

```python
cap_log[["Date", "Candidate_Key", "Event", "Active_Count_After"]]
```

如果看到 `rejected_by_max_active_cap`，说明不是 entry rule 拒绝，而是组合层最多持仓数限制。

如果看到 `stale_signal_entry_skipped`，说明 pair 在进入当前 rerank top N 时已经处于非零 signal episode，代码为了避免后补开仓而跳过。

## 5.9 `run_test_with_dynamic_rerank()`

作用：运行一个 test 窗口内部的 dynamic rerank。

它会：

```text
1. 根据 test_start/test_end 和 rerank_every_bars 生成 rerank periods。
2. 每个 rerank period 用过去 rerank_lookback_bars 做训练 ranking。
3. 从训练 summary 选 top_n_for_test。
4. 对测试期 row 做 beta re-estimation 和 quality filters。
5. 构建 pair_items，生成独立 signal。
6. 应用 apply_dynamic_rerank_caps。
7. 对 cap 后 signal 调用 run_pair_signal_backtest。
8. 汇总当前 test 窗口输出。
```

输出结构：

```python
{
    "summary": DataFrame,
    "daily": DataFrame,
    "trades": DataFrame,
    "diagnostics": DataFrame,
    "portfolio_daily": DataFrame,
    "portfolio_daily_resampled": DataFrame,
    "cap_log": DataFrame,
    "portfolio_cap_log": DataFrame,
    "selected_by_rerank": DataFrame,
    "rerank_windows": DataFrame,
    "rerank_schedule": DataFrame,
    "train_summary": DataFrame,
    "train_by_rerank": dict,
    "errors": DataFrame,
    "by_pair": dict,
    "pre_cap_by_pair": dict,
}
```

## 5.10 `run_walkforward_backtest()`

作用：对多个外层 train/test windows 依次运行 `run_test_with_dynamic_rerank()`。

它负责：

```text
1. 遍历 windows DataFrame。
2. 对每个 window 运行动态 rerank 测试。
3. 给结果加 Window_ID / Train_Start / Train_End / Test_Start / Test_End。
4. 拼接所有窗口的 summary/daily/trades/diagnostics。
5. 生成 portfolio_report。
6. 收集 window_errors。
```

输出核心字段：

```python
{
    "windows": windows,
    "train_summary": train_summary_all,
    "test_summary": test_summary_all,
    "summary": test_summary_all,
    "test_daily": test_daily_all,
    "test_trades": test_trades_all,
    "test_diagnostics": test_diagnostics_all,
    "portfolio_report": portfolio_report,
    "final_test_pnl_report": portfolio_report,
    "portfolio_cap_log": portfolio_cap_log,
    "selected_by_rerank": selected_by_rerank_all,
    "rerank_windows": rerank_windows_all,
    "window_errors": window_errors_df,
    "settings": {...},
}
```

## 5.11 `run_sliding_window_robust_validation()`

这是最推荐从 notebook 调用的顶层函数。

```python
def run_sliding_window_robust_validation(
    *,
    results=None,
    candidates=None,
    prices=None,
    param_prices=None,
    execution_prices=None,
    param_bar_config=None,
    execution_bar_config=None,
    use_parameter_snapshot_for_signal=False,
    train_bars,
    test_bars,
    step_bars,
    first_train_start,
    last_test_end=None,
    max_windows=None,
    train_n_pairs=None,
    top_n_for_test=50,
    max_active_test_pairs=3,
    allocated_capital_per_pair=10_000.0,
    default_leg_cost=None,
    cost_by_asset=None,
    config=None,
    train_config=None,
    test_config=None,
    train_signal_warmup_bars=126,
    test_signal_warmup_bars=126,
    rerank_pairs_during_test=True,
    rerank_every_bars=None,
    rerank_lookback_bars=None,
    force_close_at_test_end=True,
    reestimate_beta_on_rerank=True,
    n_jobs=-1,
    show_progress=False,
    show_pair_progress=False,
    ...
) -> dict[str, Any]
```

### 示例：日线参数 + 15min 执行

```python
from pair_trading.bar_config import DAILY_BARS, make_intraday_bar_config
from pair_trading.entry_exit_rules import PairStrategyConfig
from pair_trading.backtest import run_sliding_window_robust_validation

param_bar_config = DAILY_BARS
execution_bar_config = make_intraday_bar_config(
    "15min",
    bars_per_day=26,
    signal_lag_bars=1,
)

train_config = PairStrategyConfig(
    z_window=126,
    entry_z=2.5,
    exit_z=0.5,
    cost_multiple=2.0,
    coint_check_every_signal=True,
    coint_lookback=90,
    coint_min_obs=60,
    max_holding_bars=60,       # 日线训练 ranking 用 bars
    use_log=True,
)

test_config = PairStrategyConfig(
    z_window=126,
    entry_z=3.0,
    exit_z=0.5,
    cost_multiple=2.0,
    coint_check_every_signal=True,
    coint_lookback=90 * 26,    # 如果在 15min 上做 coint，需要按 bars 换算
    coint_min_obs=60 * 26,
    max_holding_bars=5 * 26,   # 约 5 个交易日
    expected_borrow_bars=5 * 26,
    use_log=True,
)

out = run_sliding_window_robust_validation(
    candidates=candidates_df,
    param_prices=daily_prices,
    execution_prices=minute15_prices,
    param_bar_config=param_bar_config,
    execution_bar_config=execution_bar_config,
    use_parameter_snapshot_for_signal=True,
    train_bars=252,
    test_bars=20,
    step_bars=20,
    first_train_start="2024-01-01",
    train_n_pairs=100,
    top_n_for_test=30,
    max_active_test_pairs=3,
    allocated_capital_per_pair=10_000,
    default_leg_cost=default_leg_cost,
    cost_by_asset=cost_by_asset,
    train_config=train_config,
    test_config=test_config,
    rerank_pairs_during_test=True,
    rerank_every_bars=5,
    rerank_lookback_bars=126,
    force_close_at_test_end=True,
    reestimate_beta_on_rerank=True,
    n_jobs=6,
    show_progress=True,
    show_pair_progress=False,
)
```

### 示例输出读取

```python
portfolio_report = out["portfolio_report"]
trades = out["test_trades"]
diag = out["test_diagnostics"]
cap_log = out["portfolio_cap_log"]
errors = out["window_errors"]
```

查看组合表现：

```python
portfolio_report[[
    "Window_ID",
    "Test_Start",
    "Test_End",
    "Portfolio_Test_Net_PnL",
    "Portfolio_Test_Trading_Cost",
    "Portfolio_Test_Borrow_Cost",
    "Mean_Active_Pairs",
    "Max_Active_Pairs",
]]
```

查看为什么没开仓：

```python
diag.loc[diag["Raw_Signal"] != 0, [
    "Date",
    "Asset_1",
    "Asset_2",
    "Raw_Signal",
    "Entry_Accepted",
    "Entry_Reject_Reason",
    "Expected_Gross_PnL",
    "Estimated_Round_Trip_Cost",
    "Expected_PnL_To_Cost",
]]
```

查看是否被 cap 拒绝：

```python
cap_log[cap_log["Event"].str.contains("rejected", na=False)]
```

---

# 6. 常见问题和排错路径

## 6.1 z-score 不满足却开仓？

优先检查四个地方：

1. `test_diagnostics` 中该 bar 的 `ZScore`、`Raw_Signal`、`Entry_Accepted`。
2. 是否使用了 `signal_lag_bars=1`，导致执行 bar 的 z-score 和 decision bar 的 z-score 不同。
3. `pair_engine` 里的 `ZScore_At_Decision_Bar` vs `ZScore_At_Execution_Bar`。
4. `apply_dynamic_rerank_caps` 是否在 stale signal episode 上后补开仓。当前代码用 `Entry_Accepted` mask 阻止这种情况。

建议检查：

```python
trades[["Date", "Action", "ZScore", "ZScore_At_Decision_Bar", "ZScore_At_Execution_Bar"]]
```

## 6.2 窗口结束没有强制平仓？

检查：

```python
force_close_at_test_end=True
engine_kwargs["force_close_at_end"] = True
execution_bar_config.signal_lag_bars
```

当前 engine 有两层保护：

```text
1. 考虑 signal_lag_bars，在 raw signal 倒数可执行位置写 0。
2. join 后在当前 pair 最后一根有效价格 bar 再写 0。
```

如果仍没平仓，通常是上层没有把 `force_close_at_end=True` 传入 execution engine kwargs。

## 6.3 为什么分钟线 Sharpe 很奇怪？

如果直接用 5min bar 的 return 年化，Sharpe 可能失真。建议：

```python
execution_bar_config = make_intraday_bar_config(
    "5min",
    bars_per_day=78,
    summary_resample="D",
    summary_annualization=252,
)
```

这样 PnL 仍按 5min 计算，但 Sharpe 基于日度聚合收益。

## 6.4 `max_holding_days` 在分钟线下太短？

因为这个 legacy 字段现在按 bars 解释。分钟线应改用：

```python
max_holding_bars = expected_days * bars_per_day
```

例如 5min 想持有最多 5 个交易日：

```python
max_holding_bars = 5 * 78
```

## 6.5 入场太少，是没 signal 还是被过滤？

分三层看：

```text
第一层：Raw_Signal 是否非 0？
第二层：Entry_Accepted 是否 True？如果 False，看 Entry_Reject_Reason。
第三层：cap_log 是否 accepted_entry？如果没有，看是否 rejected_by_max_active_cap。
```

对应代码：

```python
# 第一/二层：策略规则层
diag.groupby("Entry_Reject_Reason").size().sort_values(ascending=False)

# 第三层：组合 cap 层
cap_log.groupby("Event").size().sort_values(ascending=False)
```

## 6.6 pair_engine 和 reranking 的成本有什么区别？

```text
reranking / entry filter:
    用 estimate_round_trip_trade_cost 估计“这笔交易值不值得做”。

pair_engine:
    在真实开仓/平仓/flip 的时点，用 one_way_trade_cost 逐笔扣成本。
```

所以：

```text
Estimated_Round_Trip_Cost 是入场过滤估算。
Trading_Cost 是实际成交扣费。
Borrow_Cost 是持仓期间逐 bar 或逐日借券费用。
```

## 6.7 日线参数 + 分钟线执行的推荐原则

```text
参数估计：daily prices, DAILY_BARS, normalize_dates=True
执行价格：minute prices, intraday BarConfig, normalize_dates=False
信号延迟：signal_lag_bars=1
绩效统计：summary_resample='D'
参数快照：use_parameter_snapshot_for_signal=True
窗口数量：train_bars/test_bars/rerank_bars 基于参数频率，不是执行频率
分钟线规则窗口：如果规则直接在分钟线上滚动计算，要按 bars_per_day 换算
```

---

# 7. 函数速查表

## 7.1 `bar_config.py`

| 函数/类 | 作用 |
|---|---|
| `BarConfig` | 保存频率假设：日期归一化、bars/year、summary resample、signal lag |
| `BarConfig.engine_kwargs()` | 转换成 engine 可用参数 |
| `DAILY_BARS` | 日线默认配置 |
| `make_intraday_bar_config()` | 创建分钟线配置 |
| `bars_from_calendar_days()` | 天数粗略换算成 bar 数 |

## 7.2 `entry_exit_rules.py`

| 函数/类 | 作用 |
|---|---|
| `PairStrategyConfig` | 策略参数集合 |
| `round_signed_quantity()` | 有方向股数取整 |
| `pair_target_quantities_on_entry()` | 根据信号/beta/资金计算两腿股数 |
| `raw_entry_signal_from_zscore()` | z-score -> raw signal |
| `evaluate_exit_rule()` | 判断是否离场 |
| `estimate_expected_reversion_pnl()` | 估计回归到均值的预期毛收益 |
| `run_pre_entry_cointegration_check()` | 入场前滚动协整检查 |
| `evaluate_entry_rule()` | 成本过滤 + 协整过滤后决定是否允许入场 |

## 7.3 `pair_engine.py`

| 函数 | 作用 |
|---|---|
| `_normalize_signal()` | 清洗 signal，要求只含 -1/0/+1 |
| `_normalize_optional_series()` | 清洗可选 zscore 等序列 |
| `_validate_pair_data()` | 校验 pair_data 并标准化价格/signal |
| `_make_summary()` | 生成单 pair 汇总绩效 |
| `run_pair_signal_backtest()` | 单 pair 执行回测主函数 |

## 7.4 `reranking.py`

| 函数 | 作用 |
|---|---|
| `parallel_map_with_progress()` | 并行执行 pair-level 任务并保序 |
| `estimate_pair_regression_params()` | 估计 alpha/beta |
| `compute_spread()` | 计算 spread |
| `build_signal_features()` | 基于 rolling/ewm 生成 spread/zscore 特征 |
| `build_signal_features_from_parameter_snapshot()` | 用冻结参数快照在执行价格上生成 zscore |
| `compute_pair_quality_filter_metrics()` | 计算 rerank-time 稳定性指标 |
| `evaluate_pair_quality_filters()` | 根据阈值判断质量过滤是否通过 |
| `generate_rule_based_pair_signal()` | 生成 filtered signal 和 diagnostics |
| `run_one_pair_ranking_backtest()` | 单候选 pair 训练期交易回测 |
| `add_robust_ranking()` | 给训练 summary 增加稳健评分和排序 |
| `rank_candidates_for_trading()` | 批量训练期回测并排序候选池 |

## 7.5 `backtest.py`

| 函数 | 作用 |
|---|---|
| `_resolve_price_inputs()` | 支持旧 `prices` 和新 `param_prices/execution_prices` 输入 |
| `_resolve_frequency_configs()` | 统一 BarConfig 和 normalize_dates/engine_kwargs |
| `_map_execution_start()` / `_map_execution_end()` | 参数日期映射到执行 bar |
| `_select_test_rows_from_train_summary()` | 从训练排序映射回原始候选 rows |
| `_enrich_selected_row_for_rerank()` | 为 rerank snapshot 添加 beta/quality 信息 |
| `_build_pair_item_task()` | 生成 pair item 和独立策略 signal |
| `apply_dynamic_rerank_caps()` | 组合层持仓数和资产出现次数 cap |
| `run_test_with_dynamic_rerank()` | 单个 test 窗口内动态 rerank 回测 |
| `run_walkforward_backtest()` | 多个 outer windows 的 walk-forward 回测 |
| `run_sliding_window_robust_validation()` | notebook 推荐使用的顶层入口 |

---

# 8. 推荐阅读顺序

如果你以后要继续维护这套框架，建议按这个顺序看：

```text
1. bar_config.py
   先理解日线/分钟线频率假设。

2. entry_exit_rules.py
   理解 signal 什么时候产生、什么时候被拒绝、什么时候退出。

3. pair_engine.py
   理解 signal 怎么变成真实仓位、成交、成本和 PnL。

4. reranking.py
   理解训练期如何对候选 pair 做交易模拟和排序。

5. backtest.py
   最后看顶层 orchestration：窗口、rerank、cap、汇总。
```

实际 debug 时的建议顺序：

```text
交易没发生：diagnostics -> cap_log -> trades
交易成本不对：trades -> pair_daily -> costs.py
窗口结束没平仓：signal_frame -> pair_daily 最后一行 -> force_close_at_end 参数
分钟线结果怪：BarConfig -> normalize_dates -> signal_lag_bars -> summary_resample
```
