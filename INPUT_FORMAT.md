# 输入文件格式说明

准备数据集时，可从**文件**直接读取市场数据与 NDIRS 数据，无需联网抓取。两种输入文件的格式如下。

---

## 一、市场数据文件（可选：`--market-file`）

用于替代「从 yfinance 抓取」：直接提供已整理好的市场数据 CSV 或 Parquet。

### 格式要求

| 项目 | 要求 |
|------|------|
| **文件格式** | CSV（推荐 UTF-8）或 Parquet |
| **日期列** | 必须有一列 **Date**（或首列作为日期），格式 `YYYY-MM-DD`，将作为索引 |
| **数据列** | 仅保留数值列；列名需与下表约定一致，缺失列会当作缺失特征处理 |

### 列名约定（与程序内部一致）

程序会使用「含 `close` 的列」作为前一日收盘特征、部分列用于利差与早盘开盘。列名**必须**按以下前缀与后缀命名（小写亦可）：

- **大宗商品**（可选）：`commodity_<名称>_open`、`commodity_<名称>_close`  
  例：`commodity_gold_close`, `commodity_gold_open`, `commodity_crude_oil_close`
- **股指**（必含早盘时）：`index_<名称>_open`、`index_<名称>_close`  
  早于 HK 开盘的指数需有 **open**（用于当日早盘特征）：  
  `index_japan_nikkei_open`, `index_australia_asx_open`, `index_korea_kospi_open`  
  以及对应 `*_close`。其他指数至少提供 `*_close`。  
  例：`index_sp500_close`, `index_japan_nikkei_open`, `index_japan_nikkei_close`
- **利率**（利差特征需要）：`rate_us_2y_close`, `rate_us_5y_close`, `rate_us_10y_close`, `rate_us_30y_close`

**最少可用列**（仅做演示）：  
若干 `*_close`（如 `rate_us_2y_close`, `rate_us_5y_close`, `rate_us_10y_close`, `index_sp500_close`）  
+ 早盘开盘：`index_japan_nikkei_open`, `index_australia_asx_open`, `index_korea_kospi_open`（及对应 `*_close`）。

### CSV 示例（表头）

```csv
Date,commodity_gold_close,commodity_gold_open,index_sp500_close,index_sp500_open,index_japan_nikkei_close,index_japan_nikkei_open,rate_us_2y_close,rate_us_5y_close,rate_us_10y_close
2024-10-01,2650.5,2648.2,5750.2,5745.1,32000.1,31980.0,4.52,4.25,4.18
...
```

- 日期列：**Date**
- 其余列为数值；列名符合上述约定即可，列数可多可少（多出的列会参与特征，缺失的列在特征中缺失并由程序填充）。

---

## 二、目标数据文件（`--ndirs-csv`）

用于提供预测目标：可单列（如 5Y CNY NDIRS 开盘价）或多列（多目标预测）。

### 格式要求

| 项目 | 要求 |
|------|------|
| **文件格式** | CSV（推荐 UTF-8） |
| **日期列** | **Date**（或首列），格式 `YYYY-MM-DD` |
| **目标列** | **Open** 或 **Open_ndirs**（单目标）；或任意列名（多目标时在 config 的 targets 中指定 column） |

### 单目标 CSV 示例（表头）

```csv
Date,Open_ndirs
2024-10-01,2.4521
2024-10-02,2.4489
...
```

或使用列名 `Open`：

```csv
Date,Open
2024-10-01,2.4521
...
```

### 多目标 CSV 示例（表头）

支持多列目标，每列对应 config.yaml 中 `targets` 的 `column` 配置：

```csv
Date,Open_ndirs,Open_ndirs_3y,spread_2x5y
2024-10-01,2.4521,2.31,-0.12
2024-10-02,2.4489,2.29,-0.11
...
```

- `Open_ndirs`：5Y CNY NDIRS 开盘价  
- `Open_ndirs_3y`：3Y CNY NDIRS 开盘价  
- `spread_2x5y`：2x5Y spread（示例列名，按实际数据命名）

多目标时需在 **config.yaml** 中配置 `targets`，例如：

```yaml
targets:
  - name: ndirs_5y
    column: Open_ndirs
    lookback: 60
    features: []              # []=全部特征；或 ["prev_rate_","spread_"] 等前缀
    models: []                # []=使用全局 models
  - name: ndirs_3y
    column: Open_ndirs_3y
    lookback: 45
    features: [prev_rate_, spread_]
    models: [ridge, xgboost]
  - name: spread_2x5y
    column: spread_2x5y
    lookback: 30
    features: []
    models: []
```

- **name**：目标名称，用于输出文件名（如 `backtest_report_ndirs_5y.txt`、`predictions_ndirs_5y.csv`）  
- **column**：CSV 中对应列名  
- **lookback**：该目标的训练窗口天数  
- **features**：特征前缀列表，`[]` 表示使用全部；如 `["prev_rate_","spread_"]` 仅保留利率与利差相关特征  
- **models**：该目标使用的模型列表，`[]` 表示使用全局 `models`

---

## 三、使用方式小结

| 数据来源 | 参数 | 说明 |
|----------|------|------|
| 市场数据从文件 | `--market-file <CSV或Parquet路径>` | 使用该文件作为市场数据，不再联网抓取 |
| 市场数据从网络 | 不传 `--market-file` | 按 `--days` 从 yfinance 抓取（可用 `--cache-dir` 缓存） |
| NDIRS 从文件 | `--ndirs-csv <CSV路径>` | 必须提供；无文件则程序用代理数据演示 |

**全文件运行示例**（默认 config 已配置）：

```bash
python ndirs_predictor.py
```

或显式指定：`--market-file market_data_sample.csv --ndirs-csv ndirs_multi_target_sample.csv --days 500`。实际用到的日期由「市场数据」与「目标数据」两文件日期的交集决定。
