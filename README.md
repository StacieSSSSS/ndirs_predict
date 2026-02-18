# NDIRS 多目标预测系统

单文件实现的预测系统，支持**多目标预测**（如 5Y、3Y NDIRS，2x5Y spread），每个目标可独立配置训练窗口、特征与模型；包含数据抓取、多模型预测、历史回测和最新预测；支持配置、缓存、特征工程与扩展评估。

## 功能

1. **数据抓取**：从 yfinance 获取（支持重试、超时与本地缓存）
   - 大宗商品（黄金、白银、原油、铜等）前一收盘 + 当日开盘
   - 欧美中韩台日澳股指前一收盘 + 当日开盘
   - 利率水平（美国 2Y/5Y/10Y/30Y 国债）前一收盘 + 当日

2. **多目标 NDIRS 预测**：开盘时间为 HK 9:00；支持 5Y、3Y、2x5Y spread 等，各目标可配置独立 lookback/特征/模型。输入包含
   - 前一交易日收盘价（所有资产）
   - 早于 HK 开盘市场的当日开盘价（日、澳、韩）
   - 可选：收益率、利差(10Y-2Y/10Y-5Y)、缺失标志

3. **可选模型**：Ridge、ElasticNet、Linear、Lasso、BayesianRidge、SVR、Random Forest、Gradient Boosting、XGBoost

4. **历史回测**：可配置回望天数，输出 MAE、RMSE、MAPE、**方向准确率**、**残差分位数**(用于预测区间)

5. **最新预测**：对当日 5Y CNY NDIRS 开盘价进行预测，并输出 **5%–95% 预测区间**

## 安装

```bash
pip install -r requirements.txt
```

## 在 Jupyter（其他电脑）上运行

1. **拷贝整个项目文件夹**到目标电脑（或 git clone），确保包含：
   - `ndirs_predictor.py`、`config.yaml`、`requirements.txt`
   - `market_data_sample.csv`、`ndirs_multi_target_sample.csv`（或你自己的数据）
   - `run_ndirs.ipynb`（可选，见下）

2. **安装依赖**（在该电脑上执行一次）：
   ```bash
   pip install -r requirements.txt
   ```

3. **方式一：用 Jupyter Notebook**
   - 用 VS Code 或 Jupyter 打开**项目文件夹**（以项目根目录为当前目录）。
   - 打开 `run_ndirs.ipynb`，依次运行：
     - 第 1 个 cell：设置项目路径（若 Jupyter 是从项目根目录启动的，可直接运行）。
     - 第 2 个 cell：如需可取消注释 `!pip install -r requirements.txt` 安装依赖。
     - 第 3 个 cell：执行 `main()`，相当于命令行运行并带 `--plot-backtest`。
   - 若没有 `run_ndirs.ipynb`，可在新 notebook 里写：
     ```python
     import os, sys
     os.chdir(r'C:\path\to\ndirs_predictor')  # 改成你的项目路径
     sys.path.insert(0, os.getcwd())
     sys.argv = ['ndirs_predictor.py', '--plot-backtest']
     from ndirs_predictor import main
     main()
     ```

4. **方式二：命令行**
   - 在终端里进入项目目录后执行：`python ndirs_predictor.py` 或 `python ndirs_predictor.py --plot-backtest`。

输出文件（报告、预测 CSV、图表、最佳预测汇总）会生成在项目目录下；配置由 `config.yaml` 控制。

## 分享与获取项目

### 什么是 git clone？

**git clone** 是用 Git 从远程仓库把整个项目下载到本机的命令，例如在终端执行：

```bash
git clone https://github.com/用户名/仓库名.git
```

会得到包含所有项目文件的文件夹。若项目放在 **Gitee（码云）**、**GitLab** 等，把上面的 URL 换成对应仓库地址即可。

### 不用 GitHub 时如何分享 / 获取？

不一定要用 GitHub，以下方式都可以上传、分享或让别人查看 / 下载项目：

| 方式 | 说明 |
|------|------|
| **网盘** | 百度网盘、阿里云盘、OneDrive、Google Drive 等。将整个 `ndirs_predictor` 文件夹打成 **zip** 上传，别人下载解压即可使用。 |
| **Gitee（码云）** | 国内代码托管，支持网页浏览与 `git clone`，访问通常比 GitHub 稳定。 |
| **GitLab / Bitbucket** | 与 GitHub 类似的托管平台，也支持 git clone。 |
| **蓝奏云、123 盘等** | 适合小项目或压缩包分享，上传 zip 后发链接。 |
| **邮件 / 微信 / QQ** | 将项目打成 zip 直接发送，对方解压后按 README 在 Jupyter 或命令行运行即可，**无需** git clone。 |

**推荐**：若对方不熟悉 Git，直接 **zip + 网盘或文件发送** 最省事；若希望有网页可浏览代码，可用 **Gitee** 建仓并上传。

### 用代码实现 git clone

在 Python 或 Jupyter 中可以不敲命令行，用代码完成克隆。

**方式一：subprocess 调用系统 Git**（本机需已安装 Git，且 `git` 在 PATH 中）

```python
import subprocess
import os

repo_url = "https://github.com/用户名/仓库名.git"   # 或 Gitee: https://gitee.com/用户名/仓库名.git
target_dir = "./ndirs_predictor"                   # 克隆到此文件夹

subprocess.run(["git", "clone", repo_url, target_dir], check=True)
print("Clone 完成:", os.path.abspath(target_dir))
```

**方式二：GitPython 库**（纯 Python，需先安装 `pip install gitpython`）

```python
from git import Repo

repo_url = "https://github.com/用户名/仓库名.git"   # 或 Gitee 等地址
target_dir = "./ndirs_predictor"

Repo.clone_from(repo_url, target_dir)
print("Clone 完成:", target_dir)
```

在 Jupyter 里可直接运行上述任一段；克隆完成后进入 `target_dir`，执行 `pip install -r requirements.txt` 再按上文「在 Jupyter 上运行」或「使用」运行项目即可。

### 上传到 GitHub（本机已执行 git init 并提交）

项目内已完成首次提交（`git init` + `git add .` + `git commit`）。要推送到 GitHub：

1. 在 [github.com/new](https://github.com/new) 新建仓库，名称填 `ndirs_predictor`（或自定），**不要**勾选 “Add a README”。
2. 用记事本打开项目里的 **`push_to_github.bat`**，把 `YOUR_GITHUB_USERNAME` 改成你的 GitHub 用户名，保存。
3. 双击运行 **`push_to_github.bat`**，按提示登录 GitHub 后即可完成上传。

若仓库名不是 `ndirs_predictor`，在同一文件里把 `set REPO=ndirs_predictor` 改成你的仓库名即可。

## 使用

```bash
# 默认运行（回望 60 天，4 个模型）
python ndirs_predictor.py

# 使用自定义目标数据文件
python ndirs_predictor.py --ndirs-csv your_targets.csv

# 自定义回望天数和模型
python ndirs_predictor.py --lookback 90 --models ridge,xgboost,random_forest

# 仅执行最新预测
python ndirs_predictor.py --lookback 30 --predict-only

# 启用缓存与详细日志
python ndirs_predictor.py --cache-dir ./cache --verbose

# 特征选择（保留与目标相关性最高的 50 个特征）
python ndirs_predictor.py --top-features 50

# 树模型不标准化（可略提速）
python ndirs_predictor.py --no-scale-trees

# 输出回测对比折线图（标注最佳模型）
python ndirs_predictor.py --plot-backtest

# 全本地文件运行（默认 config 已配置 market_file + ndirs_multi_target_sample）
python ndirs_predictor.py
```

## 输入文件格式（准备数据集从文件读取时）

准备数据集时可选**直接从文件**读取市场数据（`--market-file`）与 NDIRS 数据（`--ndirs-csv`），无需联网。

| 文件 | 参数 | 格式要点 |
|------|------|----------|
| **市场数据** | `--market-file` | CSV/Parquet；首列或 **Date** 列为日期；数值列名需与程序约定一致：`commodity_*_open/close`、`index_*_open/close`、`rate_us_2y/5y/10y_close` 等（早盘需含 `index_japan_nikkei_open`、`index_australia_asx_open`、`index_korea_kospi_open`） |
| **NDIRS 数据** | `--ndirs-csv` | CSV；**Date** 列 + **Open** 或 **Open_ndirs** 列（当日 5Y CNY NDIRS 开盘价） |

项目内样例：`market_data_sample.csv`（市场）、`ndirs_multi_target_sample.csv`（多目标：Open_ndirs, Open_ndirs_3y, spread_2x5y）。列名约定见 **[INPUT_FORMAT.md](INPUT_FORMAT.md)**。

## 目标数据与多目标配置

- **无 CSV 时**：程序会使用代理数据（USDCNY + 美国 5Y 利率）进行演示（仅单目标）。
- **有真实数据时**：使用 CSV，格式需包含：
  - **Date**：交易日期，格式 `YYYY-MM-DD`
  - **Open** 或 **Open_ndirs**：单目标时；多目标时可含多列（如 `Open_ndirs`, `Open_ndirs_3y`, `spread_2x5y`）

项目内提供 `ndirs_multi_target_sample.csv`（含 Open_ndirs, Open_ndirs_3y, spread_2x5y），默认 config 已指向该文件；可替换为你自己的数据文件。

**多目标**：在 `config.yaml` 中配置 `targets`，每个目标可指定 `column`、`lookback`、`features`、`models`。输出按目标区分（如 `backtest_report_ndirs_5y.txt`、`predictions_ndirs_3y.csv`）。详见 [INPUT_FORMAT.md](INPUT_FORMAT.md)。

**数据时间说明**：NDIRS 开盘价为 HK 9:00；若数据源有延迟或修正，请确保 CSV 中日期与发布规则一致，避免前视偏差。

## 统一配置（config.yaml）

**所有可选参数**均可在 `config.yaml` 中统一配置，命令行传入的参数会覆盖 config 中的对应项。

| 配置项 | 说明 |
|--------|------|
| targets | 多目标配置：name/column/lookback/features/models；未配置则单目标(Open/Open_ndirs) |
| use_local_market_data | 是否使用本地市场数据（true 则用 market_file） |
| market_file | 本地市场数据路径 |
| ndirs_csv | 目标数据 CSV 路径（可含多列） |
| cache_dir | 市场数据缓存目录 |
| days | 抓取历史数据天数 |
| lookback | 回望/训练窗口天数 |
| quick | 快速模式 |
| models | 模型列表 |
| model_params | 各模型超参数（ridge.alpha, random_forest.n_estimators 等） |
| scale_tree_models | 树模型是否标准化 |
| top_features | 特征选择数量 |
| use_returns / use_rate_spreads / missing_use_ffill | 特征工程开关 |
| backtest_report / predictions_csv / best_predictions_summary | 输出路径 |
| output_backtest_chart | 是否输出回测对比折线图（标注最佳模型） |
| predict_only | 仅执行最新预测 |

示例：默认 config 已配置 `market_file` 与 `ndirs_multi_target_sample.csv`，直接运行 `python ndirs_predictor.py` 即可。

- **--config &lt;路径&gt;**：指定配置文件，默认使用项目内 `config.yaml`。
- **环境变量**：`NDIRS_CACHE_DIR` 可指定缓存目录。

## 参数说明

| 参数 | 默认 | 说明 |
|------|------|------|
| --lookback | 60 | 训练/回望天数 |
| --models | ridge,random_forest,xgboost,gradient_boosting | 模型列表 |
| --ndirs-csv | config 中 ndirs_csv | 目标数据 CSV 路径 |
| --days | 120 | 抓取历史数据天数 |
| --predict-only | - | 仅执行最新预测 |
| --quick | - | 快速模式（减少数据源，用于测试） |
| --cache-dir | 空 | 市场数据缓存目录（Parquet） |
| --verbose, -v | - | 详细日志 |
| --no-scale-trees | - | 树模型不标准化 |
| --top-features | 0 | 特征选择数量（0=不选择） |
| --market-file | 空 | 市场数据文件路径(CSV/Parquet)；指定则从文件加载，不联网抓取 |
| --backtest-report | backtest_report.txt | 回测与模型比较报告输出路径 |
| --predictions-csv | predictions.csv | 预测结果 CSV 路径（列：Date, Actual, 各模型）；同日期会更新，新日期追加一行 |
| --best-predictions-summary | best_predictions_summary.csv | 各目标最佳预测汇总，每运行一次追加一行 |
| --plot-backtest | - | 输出回测对比折线图（Actual vs 各模型，标注最佳模型） |

## 回测与预测结果输出

- **回测报告**（默认 `backtest_report.txt`）：包含**本次运行所用参数**（数据源、模型、超参、特征工程等）以及历史预测效果对比（MAE、RMSE、MAPE、方向准确率、残差分位数等）；可用 `--backtest-report` 指定路径。
- **回测对比图**（`--plot-backtest` 或 `output_backtest_chart: true`）：折线图对比 Actual 与各模型预测，标注最佳模型（RMSE 最低）；输出 `backtest_chart.png` 或 `backtest_chart_{目标名}.png`。
- **最佳预测汇总**（默认 `best_predictions_summary.csv`）：集合所有目标的最佳预测结果，每运行一次追加一行（同日期则更新）；列：Date、`{目标}_best_model`、`{目标}_pred`、`{目标}_actual`。
- **预测结果 CSV**（默认 `predictions.csv`）：每行一个日期，列包括 **Date**、**Actual**（真实值）、以及各模型预测列。每次回测会写入/更新所有回测日期行；每次仅做「最新预测」时会在该文件中**新增一行**（或更新当日行）。可用 `--predictions-csv` 指定路径。

## 回测指标说明

- **MAE / RMSE / MAPE**：点预测误差。
- **DirectionAccuracy%**：预测涨跌方向与实际涨跌方向一致的比例（与前一日比较）。
- **ResidualQ05 / ResidualQ95**：历史残差的分位数，用于构造最新预测的区间：`[预测值+Q05, 预测值+Q95]`。
