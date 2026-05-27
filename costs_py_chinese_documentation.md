# `costs.py` 中文说明文档

> 适用对象：ETF pair trading / 多空组合回测框架中的交易成本、round-trip 成本、借券成本、融资成本与成本表标准化。
>
> 本文档基于上传的 `costs.py` 文件整理，重点解释每个参数和函数的职责，并给出示例输入、示例输出和当前代码里需要特别注意的地方。

---

## 1. 模块整体作用

`costs.py` 是成本模型工具模块。它不负责生成交易信号，也不直接管理仓位，而是为回测引擎和 entry filter 提供以下能力：

1. 把 messy 的成本配置清洗成统一格式，例如把 `Half Spread Bps`、`halfSpreadBps`、`half_spread_bps` 统一成 `half_spread_bps`。
2. 按资产解析成本，例如 `CSPX` 和 `IWDA` 可以有不同 spread、借券费、round-trip bps。
3. 估算单边成交成本，包括佣金、半价差、滑点和外部费用。
4. 估算 pair trade 的入场 + 出场 round-trip 成本，用于判断某个信号是否值得开仓。
5. 估算持仓期间的借券成本和融资成本。
6. 从 DataFrame 或 CSV 成本表构建 `{asset: cost_dict}`。

核心计算链路可以理解为：

```text
原始成本配置 / CSV 成本表
        ↓
normalize_leg_cost()
        ↓
resolve_leg_cost() / build_cost_by_asset()
        ↓
one_way_trade_cost()
        ↓
estimate_round_trip_trade_cost() / borrow_cost_for_short_notional()
        ↓
entry filter / backtest engine 使用
```

---

## 2. 单位约定

文件头部已经说明了三个关键单位：

| 字段类型 | 单位 | 例子 |
|---|---:|---|
| `*_bps` | basis points，1 bps = 0.01% | `2.5 bps = 0.025%` |
| `commission_rate` | decimal rate | `0.0005 = 0.05% = 5 bps` |
| 返回成本 | 交易货币金额 | 默认按 EUR 处理 |

常见换算：

```text
5 bps = 5 / 10,000 = 0.0005
2.5 bps 的 10,000 EUR 成本 = 10,000 × 2.5 / 10,000 = 2.5 EUR
年化 300 bps 借券费 = 3% / year
```

---

## 3. `DEFAULT_LEG_COST`：默认单腿成本配置

`DEFAULT_LEG_COST` 是所有资产成本配置的基础默认值。每条腿如果没有专属成本，就会从这里继承。

```python
DEFAULT_LEG_COST = {
    "currency": "EUR",
    "pricing_mode": "fixed",
    "half_spread_bps": 2.5,
    "slippage_bps": 0.0,
    "external_fees_bps": 0.0,
    "commission_rate": 0.0005,
    "commission_min": None,
    "commission_max": None,
    "commission_fixed": 0.0,
    "commission_low_rate": None,
    "commission_high_rate": None,
    "commission_low_bps": None,
    "commission_high_bps": None,
    "short_borrow_fee_annual_bps": 0.0,
    "margin_financing_annual_bps": 0.0,
}
```

### 字段解释

| 字段 | 含义 |
|---|---|
| `currency` | 成本货币，默认 EUR。 |
| `pricing_mode` | 佣金模式，支持 `fixed`、`tiered`、`bps`、`zero` 等。 |
| `half_spread_bps` | 单边成交的半价差成本。用 mid price 回测时，买卖通常各损失半个 spread。 |
| `slippage_bps` | 滑点成本。用于保守模拟实际成交不如理论价格。 |
| `external_fees_bps` | 交易所费、监管费、清算费等外部成本。 |
| `commission_rate` | 按成交金额比例收取的佣金，`0.0005 = 5 bps`。 |
| `commission_min` | 最低佣金。若为 `None`，`fixed/tiered` 模式会使用代码内置的货币默认最低佣金。 |
| `commission_max` | 最高佣金 cap。 |
| `commission_fixed` | 每笔固定佣金。 |
| `commission_low_*` / `commission_high_*` | 成本敏感性分析用的佣金低/高估计。 |
| `short_borrow_fee_annual_bps` | 做空借券年化费率。 |
| `margin_financing_annual_bps` | 融资或借款年化费率。 |

### 你当前最常用的固定 3 欧佣金配置

如果目标是“每笔固定 3 欧 + 半价差 + 借券费”，建议默认成本显式写成：

```python
default_leg_cost = {
    "currency": "EUR",
    "pricing_mode": "fixed",
    "commission_fixed": 3.0,
    "commission_rate": 0.0,
    "commission_min": None,
    "commission_max": None,
    "half_spread_bps": 2.5,
    "slippage_bps": 0.0,
    "external_fees_bps": 0.0,
    "short_borrow_fee_annual_bps": 0.0,
}
```

重点：不要同时保留 `commission_rate=0.0005` 和 `commission_fixed=3.0`，除非你明确想要“固定 3 欧 + 5 bps”。

---

## 4. Small helpers：小型清洗函数

这些函数一般不是外部直接调用，而是给后面的成本函数使用。

### 4.1 `_clean_key(k)`

作用：把不同格式的列名或字段名统一成小写 snake_case 风格。

```python
_clean_key("Commission Rate")        # "commission_rate"
_clean_key("commission-rate")        # "commission_rate"
_clean_key(" Half__Spread Bps ")     # "half_spread_bps"
_clean_key("Short Borrow Fee Annual Bps")  # "short_borrow_fee_annual_bps"
```

它主要解决 CSV / DataFrame / 手写 dict 里字段名风格不统一的问题。

### 4.2 `_is_missing(x)`

作用：判断一个值是否缺失。

可以识别：

```python
None
np.nan
pd.NA
pd.NaT
```

但空字符串 `""` 不一定会被当成 missing，除非读 CSV 时已经被 pandas 转成 `NaN`。

### 4.3 `_to_float(x, default=0.0)`

作用：安全转成 float。失败、缺失、无限值都会返回默认值。

```python
_to_float("3.5")                 # 3.5
_to_float(None, default=0.0)      # 0.0
_to_float(np.nan, default=1.0)    # 1.0
_to_float("abc", default=0.0)    # 0.0
_to_float(np.inf, default=999.0)  # 999.0
```

这对从 CSV 读出来的字符串数字特别有用。

### 4.4 `_first_not_missing(d, names, default=None)`

作用：从一个 dict 中按候选字段名顺序找第一个非缺失值。

```python
d = {
    "commission_rate": None,
    "commission_bps": 5,
}

_first_not_missing(d, ["commission_rate", "commission_bps"], default=0.0)
# 5
```

注意：它会 clean 查询字段名，但假设传入的 `d` 的 key 已经被 clean 过。

### 4.5 `_rate_from_bps_or_rate(...)`

作用：统一处理 bps 和 decimal rate 两种费率输入。

优先级：

```text
先看 bps 字段；如果存在，返回 bps / 10,000
否则看 rate 字段；如果存在，直接返回 rate
否则返回 default_rate
```

示例：

```python
d = {"commission_bps": 5, "commission_rate": 0.0008}

_rate_from_bps_or_rate(
    d,
    bps_names=["commission_bps"],
    rate_names=["commission_rate"],
    default_rate=0.0,
)
# 0.0005
```

因为 bps 优先，所以输出是 `5 / 10000 = 0.0005`。

### 4.6 `_apply_min_max(value, min_value=None, max_value=None)`

作用：给成本应用最低值和最高值。

```python
_apply_min_max(2.0, min_value=3.0)             # 3.0
_apply_min_max(50.0, min_value=3.0, max_value=20.0)  # 20.0
_apply_min_max(10.0, min_value=3.0, max_value=20.0)  # 10.0
```

典型用途是佣金：

```text
佣金 = max(按比例佣金 + 固定佣金, 最低佣金)
佣金 = min(佣金, 最高佣金)
```

---

## 5. `normalize_leg_cost()`：标准化单腿成本配置

### 作用

`normalize_leg_cost()` 是整个成本系统的入口清洗函数。它把一份成本配置清洗成统一的 dict。

它能处理：

1. `dict`
2. `pd.Series`
3. `None`
4. 额外传入的 `**overrides`

它会：

1. 把输入转成普通 dict。
2. 用 `overrides` 覆盖原始输入。
3. 清洗字段名。
4. 把常见别名映射到标准字段。
5. 从 `DEFAULT_LEG_COST` 补全默认值。
6. 把数值字段转成 float。
7. 保留额外字段，方便 diagnostics。

### 示例输入

```python
normalize_leg_cost({
    "CCY": "eur",
    "Fee Mode": "Fixed",
    "Half Spread Bps": "2.5",
    "Fixed Commission": "3",
    "Commission Rate": "0",
    "Short Fee Bps": "150",
    "Long RT Bps": "8",
    "custom_note": "from csv",
})
```

### 示例输出节选

```python
{
    "currency": "EUR",
    "pricing_mode": "fixed",
    "half_spread_bps": 2.5,
    "commission_fixed": 3.0,
    "commission_rate": 0.0,
    "short_borrow_fee_annual_bps": 150.0,
    "long_round_trip_bps": 8.0,
    "custom_note": "from csv",
}
```

### 重要细节

`normalize_leg_cost()` 会从 `DEFAULT_LEG_COST` 开始生成完整配置。因此即使输入里只写了 `half_spread_bps`，输出里也会包含默认 `commission_rate=0.0005`、`commission_fixed=0.0` 等字段。

这在单独调用时很方便，但在和 `resolve_leg_cost()` / `build_cost_by_asset()` 叠加使用时要特别小心，后面会专门说明。

---

## 6. `resolve_leg_cost()`：解析某个资产最终成本

### 作用

`resolve_leg_cost(asset, cost_by_asset, default_leg_cost)` 的作用是：

> 给定一个资产名，例如 `CSPX`，返回这个资产最终应该使用的成本配置。

优先级设计如下：

```text
DEFAULT_LEG_COST
    ↓ 被 default_leg_cost 覆盖
default_leg_cost
    ↓ 被资产专属成本覆盖
cost_by_asset[asset]
```

支持的 `cost_by_asset` 格式：

1. dict：`{"CSPX": {...}, "IWDA": {...}}`
2. DataFrame indexed by asset
3. DataFrame 中含有 `Asset` / `Symbol` / `Ticker` / `ConId` / `Column` 等列

### 示例输入

```python
default_leg_cost = {
    "pricing_mode": "fixed",
    "commission_fixed": 3.0,
    "commission_rate": 0.0,
    "half_spread_bps": 2.5,
}

cost_by_asset = {
    "CSPX": {
        "Half Spread Bps": 1.2,
        "Short Borrow Fee Annual Bps": 80,
    },
    "IWDA": {
        "Half Spread Bps": 1.8,
        "Short Borrow Fee Annual Bps": 120,
    },
}

resolve_leg_cost(
    "CSPX",
    cost_by_asset=cost_by_asset,
    default_leg_cost=default_leg_cost,
)
```

### 当前代码的实际输出节选

```python
{
    "currency": "EUR",
    "pricing_mode": "fixed",
    "commission_fixed": 0.0,
    "commission_rate": 0.0005,
    "half_spread_bps": 1.2,
    "short_borrow_fee_annual_bps": 80.0,
}
```

### 非常重要：这里有一个容易踩坑的地方

从设计意图看，你可能期望输出是：

```python
{
    "commission_fixed": 3.0,
    "commission_rate": 0.0,
    "half_spread_bps": 1.2,
    "short_borrow_fee_annual_bps": 80.0,
}
```

但当前实现中有这一句：

```python
out.update(normalize_leg_cost(asset_cost))
```

而 `normalize_leg_cost(asset_cost)` 会从 `DEFAULT_LEG_COST` 开始补全字段。因此如果资产专属配置只写了：

```python
{"Half Spread Bps": 1.2, "Short Borrow Fee Annual Bps": 80}
```

它会把 `DEFAULT_LEG_COST` 里的：

```python
"commission_rate": 0.0005,
"commission_fixed": 0.0,
```

也带回来，并覆盖你传入的 `default_leg_cost` 中的：

```python
"commission_fixed": 3.0,
"commission_rate": 0.0,
```

### 实用建议

在不改代码的情况下，如果你要用固定 3 欧佣金，最好让每个资产专属成本行也显式包含：

```python
"commission_fixed": 3.0,
"commission_rate": 0.0,
```

或者在使用 `resolve_leg_cost()` 后打印检查：

```python
for asset in ["CSPX", "IWDA", "VUAA"]:
    c = resolve_leg_cost(asset, cost_by_asset=cost_by_asset, default_leg_cost=default_leg_cost)
    print(asset, c["commission_fixed"], c["commission_rate"], c["half_spread_bps"])
```

---

## 7. `ibkr_europe_stock_etf_commission()`：近似 IBKR 股票/ETF 佣金

### 作用

这个函数是一个简单的 IBKR Europe 股票/ETF 佣金 helper。

```python
ibkr_europe_stock_etf_commission(
    trade_value,
    currency="EUR",
    pricing_mode="fixed",
    commission_rate=0.0005,
    external_fees_bps=0.0,
)
```

逻辑：

```text
fixed: max(fixed_min, commission_rate × notional)
tiered: max(tiered_min, commission_rate × notional) + external_fees
bps/custom: commission_rate × notional
zero: 0
```

内置最低佣金：

| 模式 | EUR | GBP | USD |
|---|---:|---:|---:|
| fixed | 3.00 | 3.00 | 4.00 |
| tiered | 1.25 | 1.00 | 1.70 |

### 示例 1：fixed 模式

```python
ibkr_europe_stock_etf_commission(
    10_000,
    currency="EUR",
    pricing_mode="fixed",
    commission_rate=0.0005,
)
```

输出：

```python
5.0
```

因为：

```text
10,000 × 0.0005 = 5 EUR
fixed_min = 3 EUR
max(3, 5) = 5 EUR
```

### 示例 2：tiered 模式 + 外部费用

```python
ibkr_europe_stock_etf_commission(
    10_000,
    currency="EUR",
    pricing_mode="tiered",
    commission_rate=0.0005,
    external_fees_bps=0.5,
)
```

输出：

```python
5.5
```

因为：

```text
佣金 = max(1.25, 10,000 × 0.0005) = 5.0
外部费用 = 10,000 × 0.5 / 10,000 = 0.5
总佣金 = 5.5
```

---

## 8. `_commission_from_cost_dict()`：从标准成本 dict 计算佣金

### 作用

这是内部函数，`one_way_trade_cost()` 会调用它。

它支持三种佣金版本：

| `variant` | 含义 |
|---|---|
| `base` | 基准佣金 |
| `low` | 乐观佣金估计 |
| `high` | 悲观佣金估计 |

佣金计算逻辑：

```text
rate = commission_bps / 10000 或 commission_rate
raw = commission_fixed + trade_value × rate
如果 pricing_mode 是 fixed/tiered，则应用内置或用户指定的最低佣金
如果有 commission_max，则应用最高佣金 cap
```

### 示例

```python
cost = {
    "currency": "EUR",
    "pricing_mode": "fixed",
    "commission_fixed": 3.0,
    "commission_rate": 0.0,
}

_commission_from_cost_dict(10_000, cost)
```

输出：

```python
3.0
```

因为 raw = 3 + 10,000 × 0 = 3，fixed 模式 EUR 内置最低佣金也是 3。

---

## 9. `one_way_trade_cost()`：单边交易成本

### 作用

估算一笔单边成交的总成本。

输入是成交名义金额 `trade_value`，可以是正数或负数，函数内部使用绝对值。

返回字段包括：

| 字段 | 含义 |
|---|---|
| `trade_value` | 使用绝对值后的成交金额 |
| `commission` | 基准佣金 |
| `commission_low` | 乐观佣金 |
| `commission_high` | 悲观佣金 |
| `spread_cost` | 半价差成本 |
| `slippage_cost` | 滑点成本 |
| `external_fees` | 外部费用 |
| `total_cost` | 基准总成本 |
| `total_cost_low` | 乐观总成本 |
| `total_cost_high` | 悲观总成本 |

### 示例输入

```python
one_way_trade_cost(
    10_000,
    {
        "pricing_mode": "fixed",
        "commission_fixed": 3.0,
        "commission_rate": 0.0,
        "half_spread_bps": 2.5,
        "slippage_bps": 1.0,
        "external_fees_bps": 0.5,
    },
)
```

### 示例输出

```python
{
    "trade_value": 10000.0,
    "commission": 3.0,
    "commission_low": 3.0,
    "commission_high": 3.0,
    "spread_cost": 2.5,
    "slippage_cost": 1.0,
    "external_fees": 0.5,
    "total_cost": 7.0,
    "total_cost_low": 7.0,
    "total_cost_high": 7.0,
}
```

计算过程：

```text
佣金 = 3.0 EUR
半价差 = 10,000 × 2.5 / 10,000 = 2.5 EUR
滑点 = 10,000 × 1.0 / 10,000 = 1.0 EUR
外部费用 = 10,000 × 0.5 / 10,000 = 0.5 EUR
总成本 = 3.0 + 2.5 + 1.0 + 0.5 = 7.0 EUR
```

如果 `pricing_mode` 是 `zero`、`none` 或 `no_cost`，所有成本返回 0。

---

## 10. `estimate_round_trip_trade_cost()`：pair trade 入场过滤用 round-trip 成本

### 作用

这个函数估算一笔 pair trade 从开仓到平仓的总成本。它主要用于 entry filter：

```text
如果预期回归收益 < 成本 × 某个倍数，则不值得开仓
```

它会根据：

```python
signal_value
price_1
price_2
beta
allocated_capital
```

调用外部函数：

```python
pair_trading.entry_exit_rules.pair_target_quantities_on_entry()
```

计算目标持仓数量 `qty_1` 和 `qty_2`。

### 三层成本逻辑

对每条腿，它按以下优先级估算 round-trip execution cost：

#### 优先级 1：`commission_mode == "fixed_per_order"`

如果成本 dict 中有：

```python
"commission_mode": "fixed_per_order"
```

则使用更精细的公式：

```text
交易 bps = 2 × (half_spread_bps + slippage_bps + external_fees_bps)
交易成本 = notional × 交易 bps / 10,000
佣金成本 = 2 × fixed_commission_per_order_eur
如果该腿是 short，再加 borrow_fee_for_holding_bps
```

这个路径通常适合从最终 cost CSV 读入的精确成本字段。

#### 优先级 2：side-specific round-trip bps

如果该腿是 long，则找：

```python
long_round_trip_bps
```

如果该腿是 short，则找：

```python
short_round_trip_bps
```

找到后直接使用：

```text
round-trip cost = abs_notional × side_specific_bps / 10,000
```

这些字段是“往返 bps”，不是单边 bps，通常只用于入场过滤。

#### 优先级 3：fallback 到 `2 × one_way_trade_cost()`

如果没有 side-specific 成本，就用：

```text
round-trip execution cost = 2 × one_way_trade_cost
```

### expected borrow

如果 `include_expected_borrow=True`，函数还会对预计持仓期内的 short leg 加上借券成本。

持仓时间有两种输入：

| 参数 | 解释 |
|---|---|
| `expected_holding_calendar_days` | 按自然日 ACT/365.25 计算，优先级更高 |
| `expected_holding_bars` | 按交易 bar 计算，使用 `trading_days_per_year` |

如果两个都给了，优先使用 `expected_holding_calendar_days`。

### 示例输入结构

```python
estimate_round_trip_trade_cost(
    signal_value=2.5,
    price_1=100.0,
    price_2=50.0,
    beta=1.0,
    allocated_capital=10_000,
    cost_asset1={
        "pricing_mode": "fixed",
        "commission_fixed": 3.0,
        "commission_rate": 0.0,
        "half_spread_bps": 2.5,
        "short_borrow_fee_annual_bps": 300,
    },
    cost_asset2={
        "pricing_mode": "fixed",
        "commission_fixed": 3.0,
        "commission_rate": 0.0,
        "half_spread_bps": 2.5,
        "short_borrow_fee_annual_bps": 100,
    },
    expected_holding_calendar_days=5,
    include_expected_borrow=True,
)
```

### 输出字段结构

因为 `qty_1` 和 `qty_2` 依赖外部的 `pair_target_quantities_on_entry()`，这里给出输出字段结构，而不是固定数值：

```python
{
    "qty_1": ...,
    "qty_2": ...,
    "one_way_trade_value_1": ...,
    "one_way_trade_value_2": ...,
    "one_way_total_trade_value": ...,
    "entry_cost_asset1": ...,
    "entry_cost_asset2": ...,
    "entry_total_cost": ...,
    "execution_round_trip_cost_asset1": ...,
    "execution_round_trip_cost_asset2": ...,
    "execution_round_trip_cost": ...,
    "expected_borrow_cost": ...,
    "total_round_trip_cost": ...,
    "total_round_trip_cost_low": ...,
    "total_round_trip_cost_high": ...,
    "round_trip_commission": ...,
    "round_trip_spread_cost": ...,
    "round_trip_slippage_cost": ...,
    "round_trip_external_fees": ...,
    "used_side_specific_cost_asset1": ...,
    "used_side_specific_cost_asset2": ...,
    "side_specific_bps_asset1": ...,
    "side_specific_bps_asset2": ...,
}
```

### 这个函数和实际回测成本的关系

这个函数主要用于“开仓前是否值得交易”的估计。实际回测中每次真实开仓/平仓的单边执行成本通常仍然由 `one_way_trade_cost()` 计算；持仓期间的真实借券成本由 `borrow_cost_for_short_notional()` 计算。

---

## 11. `_elapsed_year_fraction()`：两个时间点之间的年化时间比例

### 作用

这个内部函数把 `prev_dt` 到 `dt` 的时间差转换成年化比例 `year fraction`。

支持两种模式：

| `day_count` | 含义 |
|---|---|
| `calendar` / `actual` / `act365` | 用实际自然日，除以 365.25 |
| `trading` / `bars` / `business` | 每个观测 bar 记作 `1 / trading_days_per_year` |

### 示例

```python
_elapsed_year_fraction(
    "2026-01-01",
    "2026-01-06",
    day_count="calendar",
)
```

输出约为：

```python
0.013689
```

因为 5 个自然日除以 365.25。

对于分钟线，如果每年约有 `252 × 78` 个 5 分钟 bar，可以传：

```python
trading_days_per_year = 252 * 78
```

---

## 12. `borrow_cost_for_short_notional()`：做空借券持仓成本

### 作用

计算一个已有 short notional 在两个时间点之间产生的借券成本。

公式：

```text
borrow_cost = abs(short_notional)
              × short_borrow_fee_annual_bps / 10,000
              × year_fraction
```

### 示例输入

```python
borrow_cost_for_short_notional(
    short_notional=10_000,
    leg_cost={"short_borrow_fee_annual_bps": 300},
    prev_dt="2026-01-01",
    dt="2026-01-06",
    day_count="calendar",
)
```

### 示例输出

```python
4.1068
```

计算过程：

```text
short_notional = 10,000 EUR
annual_bps = 300 bps = 3%
year_fraction = 5 / 365.25
borrow_cost = 10,000 × 0.03 × 5 / 365.25 ≈ 4.1068 EUR
```

这个函数通常应该在持仓期间每个 bar 或每天调用，而不是只在开仓时调用。

---

## 13. `financing_cost_for_debit_notional()`：融资/借款成本

### 作用

计算一个 debit notional 在两个时间点之间产生的融资成本。

公式：

```text
financing_cost = max(debit_notional, 0)
                 × margin_financing_annual_bps / 10,000
                 × year_fraction
```

### 示例输入

```python
financing_cost_for_debit_notional(
    debit_notional=10_000,
    leg_cost={"margin_financing_annual_bps": 500},
    prev_dt="2026-01-01",
    dt="2026-01-06",
    day_count="calendar",
)
```

### 示例输出

```python
6.8446
```

计算过程：

```text
debit_notional = 10,000 EUR
annual_bps = 500 bps = 5%
year_fraction = 5 / 365.25
financing_cost = 10,000 × 0.05 × 5 / 365.25 ≈ 6.8446 EUR
```

当前注释说明：`pair_engine.py` 目前没有直接调用这个函数，但它适合 notebook diagnostics 或未来 portfolio-level financing。

---

## 14. `make_default_leg_cost()`：方便构造默认成本 dict

### 作用

这个函数是一个 convenience builder，用来构造标准化的默认成本配置。

### 示例输入

```python
make_default_leg_cost(
    currency="EUR",
    pricing_mode="fixed",
    commission_fixed=3.0,
    commission_rate=0.0,
    half_spread_bps=2.5,
    slippage_bps=0.0,
    external_fees_bps=0.0,
    short_borrow_fee_annual_bps=0.0,
)
```

### 示例输出节选

```python
{
    "currency": "EUR",
    "pricing_mode": "fixed",
    "half_spread_bps": 2.5,
    "slippage_bps": 0.0,
    "external_fees_bps": 0.0,
    "commission_rate": 0.0,
    "commission_fixed": 3.0,
    "short_borrow_fee_annual_bps": 0.0,
    "margin_financing_annual_bps": 0.0,
}
```

建议在 config 中用这个函数构造全局默认成本，而不是在多个地方手写 dict。

---

## 15. `build_cost_by_asset()`：从 DataFrame 构造资产成本字典

### 作用

把成本表转换成：

```python
{
    "CSPX": {标准化成本 dict},
    "IWDA": {标准化成本 dict},
}
```

如果没有指定 `asset_col`，它会尝试这些列名：

```python
Asset, asset, Symbol, symbol, Ticker, ticker, Column, column, ConId, conid
```

如果都没有，就用 DataFrame index 作为资产名。

### 示例输入

```python
costs_df = pd.DataFrame([
    {"Asset": "CSPX", "Half Spread Bps": 1.2, "Short Fee Bps": 80},
    {"Asset": "IWDA", "Half Spread Bps": 1.8, "Short Fee Bps": 120},
])

default_leg_cost = {
    "pricing_mode": "fixed",
    "commission_fixed": 3.0,
    "commission_rate": 0.0,
    "half_spread_bps": 2.5,
}

build_cost_by_asset(costs_df, default_leg_cost=default_leg_cost)
```

### 当前代码的实际输出节选

```python
{
    "CSPX": {
        "currency": "EUR",
        "pricing_mode": "fixed",
        "half_spread_bps": 1.2,
        "commission_rate": 0.0005,
        "commission_fixed": 0.0,
        "short_borrow_fee_annual_bps": 80.0,
    },
    "IWDA": {
        "currency": "EUR",
        "pricing_mode": "fixed",
        "half_spread_bps": 1.8,
        "commission_rate": 0.0005,
        "commission_fixed": 0.0,
        "short_borrow_fee_annual_bps": 120.0,
    },
}
```

### 同样的注意事项

这里也有和 `resolve_leg_cost()` 类似的问题：

```python
row_cost = normalize_leg_cost(row)
base.update(row_cost)
```

如果成本表每一行只包含 spread / borrow fee，而没有显式包含 `commission_fixed=3.0` 和 `commission_rate=0.0`，则 `row_cost` 会带回 `DEFAULT_LEG_COST` 里的 `commission_rate=0.0005`、`commission_fixed=0.0`，覆盖 `default_leg_cost`。

### 实用建议

成本表最好包含这些列：

```text
Asset
half_spread_bps
slippage_bps
external_fees_bps
commission_fixed
commission_rate
short_borrow_fee_annual_bps
long_round_trip_bps
short_round_trip_bps
```

如果你坚持用固定 3 欧佣金，资产成本表中每一行最好显式写：

```text
commission_fixed = 3.0
commission_rate = 0.0
```

---

## 16. `load_cost_by_asset_csv()`：从 CSV 加载成本表

### 作用

这是 `build_cost_by_asset()` 的文件读取版本。

```python
load_cost_by_asset_csv(
    path,
    asset_col=None,
    default_leg_cost=None,
)
```

内部逻辑很简单：

```python
df = pd.read_csv(path)
return build_cost_by_asset(df, asset_col=asset_col, default_leg_cost=default_leg_cost)
```

### 示例 CSV

```csv
Asset,half_spread_bps,slippage_bps,external_fees_bps,commission_fixed,commission_rate,short_borrow_fee_annual_bps
CSPX,1.2,0.0,0.0,3.0,0.0,80
IWDA,1.8,0.0,0.0,3.0,0.0,120
```

### 示例调用

```python
cost_by_asset = load_cost_by_asset_csv(
    "final_asset_costs.csv",
    asset_col="Asset",
    default_leg_cost=make_default_leg_cost(
        pricing_mode="fixed",
        commission_fixed=3.0,
        commission_rate=0.0,
        half_spread_bps=2.5,
    ),
)
```

---

## 17. 函数关系总结

| 层级 | 函数 | 主要用途 |
|---|---|---|
| 默认配置 | `DEFAULT_LEG_COST` | 所有资产成本的默认值 |
| 字段清洗 | `_clean_key`, `_is_missing`, `_to_float`, `_first_not_missing` | 处理 messy 输入 |
| 费率/上下限 | `_rate_from_bps_or_rate`, `_apply_min_max` | bps/rate 转换、佣金 min/max |
| 单腿配置 | `normalize_leg_cost` | 标准化一条腿的成本 dict |
| 资产解析 | `resolve_leg_cost` | 返回某个资产最终成本 |
| 单边成交 | `ibkr_europe_stock_etf_commission`, `_commission_from_cost_dict`, `one_way_trade_cost` | 计算单次买/卖成本 |
| pair entry filter | `estimate_round_trip_trade_cost` | 估算 pair trade 往返成本，用于开仓前过滤 |
| 持仓成本 | `_elapsed_year_fraction`, `borrow_cost_for_short_notional`, `financing_cost_for_debit_notional` | 计算借券/融资 carry |
| 成本表 | `make_default_leg_cost`, `build_cost_by_asset`, `load_cost_by_asset_csv` | 构造默认成本和资产成本表 |

---

## 18. 对当前 pair trading 框架的建议用法

### 建议 1：先明确成本模型

如果你的目标是：

```text
每笔固定 3 欧佣金 + 半价差 + 可选滑点 + 做空借券费
```

全局默认成本建议写成：

```python
DEFAULT_COST_FOR_BACKTEST = make_default_leg_cost(
    currency="EUR",
    pricing_mode="fixed",
    commission_fixed=3.0,
    commission_rate=0.0,
    half_spread_bps=2.5,
    slippage_bps=0.0,
    external_fees_bps=0.0,
    short_borrow_fee_annual_bps=0.0,
)
```

### 建议 2：资产成本表中显式写佣金字段

由于当前 `build_cost_by_asset()` / `resolve_leg_cost()` 会让 row-level `normalize_leg_cost()` 带回默认值，成本表最好显式包含：

```text
commission_fixed
commission_rate
```

不要只写 spread 和 borrow fee。

### 建议 3：区分 entry filter 成本和实际回测成本

`long_round_trip_bps` / `short_round_trip_bps` 是 round-trip bps，主要用于 entry filter 估算“这笔交易是否值得开”。

真实回测中的每次开仓、平仓成本仍然应该用单边模型：

```python
one_way_trade_cost()
```

持仓期间借券成本则用：

```python
borrow_cost_for_short_notional()
```

### 建议 4：打印成本 sanity check

每次跑回测前建议打印几只资产的最终成本：

```python
for asset in ["CSPX", "IWDA", "VUAA"]:
    c = resolve_leg_cost(
        asset,
        cost_by_asset=cost_by_asset,
        default_leg_cost=DEFAULT_COST_FOR_BACKTEST,
    )
    print(
        asset,
        "commission_fixed=", c.get("commission_fixed"),
        "commission_rate=", c.get("commission_rate"),
        "half_spread_bps=", c.get("half_spread_bps"),
        "borrow_bps=", c.get("short_borrow_fee_annual_bps"),
    )
```

如果你看到：

```text
commission_fixed=0.0, commission_rate=0.0005
```

而你期望的是：

```text
commission_fixed=3.0, commission_rate=0.0
```

说明成本配置在合并时被默认值覆盖了，需要调整成本表或修改合并逻辑。

---

## 19. 最小可用示例：固定 3 欧 + 资产级 spread / borrow

```python
import pandas as pd
from costs import (
    make_default_leg_cost,
    build_cost_by_asset,
    resolve_leg_cost,
    one_way_trade_cost,
    borrow_cost_for_short_notional,
)

# 1. 默认成本：固定 3 欧佣金
base_cost = make_default_leg_cost(
    currency="EUR",
    pricing_mode="fixed",
    commission_fixed=3.0,
    commission_rate=0.0,
    half_spread_bps=2.5,
    slippage_bps=0.0,
    external_fees_bps=0.0,
)

# 2. 资产成本表：建议显式写佣金字段，避免默认 5 bps 被带回来
costs_df = pd.DataFrame([
    {
        "Asset": "CSPX",
        "half_spread_bps": 1.2,
        "short_borrow_fee_annual_bps": 80,
        "commission_fixed": 3.0,
        "commission_rate": 0.0,
    },
    {
        "Asset": "IWDA",
        "half_spread_bps": 1.8,
        "short_borrow_fee_annual_bps": 120,
        "commission_fixed": 3.0,
        "commission_rate": 0.0,
    },
])

# 3. 构建 cost_by_asset
cost_by_asset = build_cost_by_asset(costs_df, default_leg_cost=base_cost)

# 4. 解析某个资产成本
cspx_cost = resolve_leg_cost("CSPX", cost_by_asset=cost_by_asset, default_leg_cost=base_cost)

# 5. 估算单边成交成本
entry_cost = one_way_trade_cost(10_000, cspx_cost)
print(entry_cost)

# 6. 估算持仓借券成本
borrow = borrow_cost_for_short_notional(
    short_notional=10_000,
    leg_cost=cspx_cost,
    prev_dt="2026-01-01",
    dt="2026-01-06",
    day_count="calendar",
)
print(borrow)
```

预期行为：

```text
CSPX 使用固定 3 欧佣金、1.2 bps 半价差、80 bps 年化借券费。
单边成本 = 佣金 + 半价差 + 滑点 + 外部费用。
借券成本 = short notional × 年化借券费 × 持仓时间比例。
```

---

## 20. 最值得重点检查的字段

在你当前策略里，每次配置成本后最值得检查这些字段：

```python
[
    "pricing_mode",
    "commission_fixed",
    "commission_rate",
    "commission_min",
    "commission_max",
    "half_spread_bps",
    "slippage_bps",
    "external_fees_bps",
    "short_borrow_fee_annual_bps",
    "long_round_trip_bps",
    "short_round_trip_bps",
]
```

尤其是：

```python
"commission_fixed": 3.0
"commission_rate": 0.0
```

如果这两个没有按预期保留下来，回测成本可能会从“每笔固定 3 欧”变成“5 bps 或 5 bps + 固定费用”，结果会明显不同。
