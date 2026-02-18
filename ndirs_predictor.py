#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
5Y CNY NDIRS 开盘价预测系统
数据抓取、多模型预测、历史回测、最新预测；支持配置、缓存、特征工程与扩展评估。
"""

import sys
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import warnings
warnings.filterwarnings('ignore')

import os
import argparse
import time
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple, Any
import numpy as np
import pandas as pd

# ==================== 配置加载 ====================

def _load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """从 config.yaml 加载配置；无 yaml 时返回默认 dict。config_path 为空则用项目内 config.yaml。"""
    _project_dir = os.path.dirname(os.path.abspath(__file__))
    _default_model_params = {
        'ridge': {'alpha': 1.0},
        'elasticnet': {'alpha': 0.1, 'l1_ratio': 0.5},
        'lasso': {'alpha': 0.001},
        'bayesian_ridge': {},
        'svr': {'kernel': 'rbf', 'C': 1.0, 'epsilon': 0.1},
        'random_forest': {'n_estimators': 100, 'max_depth': 10},
        'gradient_boosting': {'n_estimators': 100, 'max_depth': 5},
        'xgboost': {'n_estimators': 100, 'max_depth': 5},
    }
    defaults = {
        'use_local_market_data': False,
        'market_file': '',
        'ndirs_csv': os.path.join(_project_dir, '5y_cny_ndirs.csv'),
        'cache_dir': os.environ.get('NDIRS_CACHE_DIR', ''),
        'targets': [],  # 空则单目标模式
        'days': 120,
        'lookback': 60,
        'quick': False,
        'models': ['ridge', 'random_forest', 'xgboost', 'gradient_boosting'],
        'model_params': _default_model_params,
        'scale_tree_models': False,
        'top_features': 0,
        'use_returns': True,
        'use_rate_spreads': True,
        'missing_use_ffill': True,
        'backtest_report': 'backtest_report.txt',
        'predictions_csv': 'predictions.csv',
        'best_predictions_summary': 'best_predictions_summary.csv',
        'output_backtest_chart': False,
        'predict_only': False,
        'commodity_tickers': {
            'gold': 'GC=F', 'silver': 'SI=F', 'crude_oil': 'CL=F',
            'brent': 'BZ=F', 'copper': 'HG=F', 'natural_gas': 'NG=F',
        },
        'index_tickers': {
            'sp500': '^GSPC', 'dow': '^DJI', 'nasdaq': '^IXIC',
            'stoxx50': '^STOXX50E', 'dax': '^GDAXI', 'ftse100': '^FTSE', 'cac40': '^FCHI',
            'china_shanghai': '000001.SS', 'china_shenzhen': '399001.SZ', 'china_hangseng': '^HSI',
            'korea_kospi': '^KS11', 'taiwan': '^TWII', 'japan_nikkei': '^N225', 'australia_asx': '^AXJO',
        },
        'rate_tickers': {'us_2y': '^IRX', 'us_5y': '^FVX', 'us_10y': '^TNX', 'us_30y': '^TYX'},
        'early_open_markets': ['japan_nikkei', 'australia_asx', 'korea_kospi'],
        'fetch_retries': 3,
        'fetch_retry_delay_seconds': 2,
        'fetch_timeout_seconds': 30,
    }
    path = config_path or os.path.join(_project_dir, 'config.yaml')
    if not os.path.exists(path):
        return defaults
    try:
        import yaml
        with open(path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
        for k, v in defaults.items():
            if k not in cfg or cfg[k] is None:
                cfg[k] = v
            elif k == 'model_params' and isinstance(cfg[k], dict):
                for mk, mv in _default_model_params.items():
                    if mk not in cfg[k]:
                        cfg[k][mk] = mv
        if isinstance(cfg.get('ndirs_csv'), str) and not os.path.isabs(cfg['ndirs_csv']):
            cfg['ndirs_csv'] = os.path.join(_project_dir, cfg['ndirs_csv'])
        return cfg
    except Exception:
        return defaults

CONFIG = _load_config()


def _get_col_from_download(df: pd.DataFrame, ticker: str, col: str) -> Optional[pd.Series]:
    """统一从 yf.download 结果取单列（支持 MultiIndex 或单 ticker 扁平列）。"""
    if isinstance(df.columns, pd.MultiIndex):
        try:
            return df[(ticker, col)].copy()
        except (KeyError, TypeError):
            try:
                return df.xs(ticker, axis=1, level=0)[col].copy()
            except (KeyError, TypeError):
                return None
    # 单 ticker 时列名为 Open, Close 等
    if col in df.columns:
        return df[col].copy()
    if 'Close' in df.columns:
        return df['Close'].copy()
    return df.iloc[:, 0].copy() if len(df.columns) > 0 else None


def fetch_yfinance_data(tickers: Dict[str, str], start: str, end: str,
                        columns: List[str] = None, retries: int = None,
                        retry_delay: float = None, timeout: int = None,
                        verbose: bool = False) -> pd.DataFrame:
    """从 yfinance 抓取数据；支持重试、超时与单 ticker 列结构。"""
    if columns is None:
        columns = ['Open', 'Close']
    retries = retries if retries is not None else CONFIG.get('fetch_retries', 3)
    retry_delay = retry_delay if retry_delay is not None else CONFIG.get('fetch_retry_delay_seconds', 2)
    timeout = timeout if timeout is not None else CONFIG.get('fetch_timeout_seconds', 30)
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("请安装: pip install yfinance")

    ticker_list = list(tickers.values())
    names = list(tickers.keys())
    last_err = None
    for attempt in range(retries):
        try:
            df = yf.download(ticker_list, start=start, end=end, group_by='ticker',
                             auto_adjust=True, progress=False, threads=True, timeout=timeout)
            break
        except Exception as e:
            last_err = e
            if verbose:
                logging.warning("yfinance attempt %s failed: %s", attempt + 1, e)
            if attempt < retries - 1:
                time.sleep(retry_delay)
    else:
        if last_err:
            raise RuntimeError(f"yfinance 在 {retries} 次重试后仍失败: {last_err}") from last_err
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    result = pd.DataFrame(index=df.index)
    if isinstance(df.columns, pd.MultiIndex):
        for name, t in zip(names, ticker_list):
            for col in columns:
                ser = _get_col_from_download(df, t, col)
                if ser is not None:
                    result[f'{name}_{col.lower()}'] = ser
    else:
        # 单 ticker：列名可能为 Open, Close, High, Low 等
        for col in columns:
            if col in df.columns:
                result[f'{names[0]}_{col.lower()}'] = df[col]
        if not result.columns.any() and 'Close' in df.columns:
            result[f'{names[0]}_close'] = df['Close']
    return result


def load_market_data_from_file(file_path: str, start: Optional[str] = None,
                               end: Optional[str] = None) -> pd.DataFrame:
    """
    从文件直接加载市场数据（CSV 或 Parquet），用于「准备数据集」时跳过在线抓取。
    列名需与程序约定一致，见 README「输入文件格式」。
    """
    if not os.path.exists(file_path):
        return pd.DataFrame()
    path_lower = file_path.lower()
    try:
        if path_lower.endswith('.parquet'):
            df = pd.read_parquet(file_path)
        else:
            df = pd.read_csv(file_path)
    except Exception as e:
        logging.warning("读取市场数据文件失败 %s: %s", file_path, e)
        return pd.DataFrame()

    if df.empty:
        return df
    date_col = 'Date' if 'Date' in df.columns else df.columns[0]
    if date_col not in df.columns:
        df = df.reset_index()
        date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df = df.select_dtypes(include=[np.number])
    if start:
        df = df[df.index >= pd.Timestamp(start)]
    if end:
        df = df[df.index <= pd.Timestamp(end)]
    return df


def _market_cache_path(cache_dir: str, start: str, end: str, quick: bool) -> Optional[str]:
    if not cache_dir or not os.path.isdir(cache_dir):
        return None
    tag = "quick" if quick else "full"
    return os.path.join(cache_dir, f"market_{tag}_{start}_{end}.parquet")


def fetch_all_market_data(start: str, end: str, quick: bool = False,
                          cache_dir: Optional[str] = None, verbose: bool = False) -> pd.DataFrame:
    """抓取所有市场数据：大宗商品、指数、利率；可选本地缓存。"""
    cache_dir = cache_dir or CONFIG.get('cache_dir') or ''
    cache_path = _market_cache_path(cache_dir, start, end, quick)
    if cache_path and os.path.exists(cache_path):
        try:
            out = pd.read_parquet(cache_path)
            out.index = pd.to_datetime(out.index)
            if verbose:
                logging.info("从缓存加载市场数据: %s", cache_path)
            return out
        except Exception as e:
            if verbose:
                logging.warning("缓存读取失败 %s: %s", cache_path, e)

    dfs = []
    ct = CONFIG.get('commodity_tickers', {})
    it = CONFIG.get('index_tickers', {})
    commodities_tickers = dict(list(ct.items())[:3]) if quick else ct
    indices_tickers = dict(list(it.items())[:8]) if quick else it

    try:
        commodities = fetch_yfinance_data(commodities_tickers, start, end, verbose=verbose)
        if not commodities.empty:
            commodities.columns = [f'commodity_{c}' for c in commodities.columns]
            dfs.append(commodities)
    except Exception as e:
        if verbose:
            logging.warning("大宗商品数据获取失败: %s", e)

    try:
        indices = fetch_yfinance_data(indices_tickers, start, end, verbose=verbose)
        if not indices.empty:
            indices.columns = [f'index_{c}' for c in indices.columns]
            dfs.append(indices)
    except Exception as e:
        if verbose:
            logging.warning("指数数据获取失败: %s", e)

    try:
        rates = fetch_yfinance_data(CONFIG.get('rate_tickers', {}), start, end, verbose=verbose)
        if not rates.empty:
            rates.columns = [f'rate_{c}' for c in rates.columns]
            dfs.append(rates)
    except Exception as e:
        if verbose:
            logging.warning("利率数据获取失败: %s", e)

    if not dfs:
        raise RuntimeError("无法获取任何市场数据")

    result = pd.concat(dfs, axis=1)
    if cache_path:
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            result.to_parquet(cache_path)
            if verbose:
                logging.info("已缓存市场数据: %s", cache_path)
        except Exception as e:
            if verbose:
                logging.warning("缓存写入失败 %s: %s", cache_path, e)
    return result


def load_ndirs_data(csv_path: str, start: Optional[str] = None, 
                    end: Optional[str] = None,
                    target_columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    从CSV加载目标数据，支持多列（多目标）。
    target_columns: 要加载的列名列表；为 None 时加载 Open/Open_ndirs 作为 ndirs_open（向后兼容）。
    """
    if not os.path.exists(csv_path):
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    date_col = 'Date' if 'Date' in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()

    if target_columns:
        valid = [c for c in target_columns if c in df.columns]
        if not valid:
            return pd.DataFrame()
        ndirs = df[valid].copy().select_dtypes(include=[np.number])
    else:
        open_col = 'Open' if 'Open' in df.columns else 'Open_ndirs'
        if open_col not in df.columns:
            open_col = [c for c in df.columns if df[c].dtype in (np.float64, np.int64)][0] if len(df.columns) else None
        if open_col is None:
            return pd.DataFrame()
        ndirs = df[[open_col]].copy()
        ndirs.columns = ['ndirs_open']

    if start:
        ndirs = ndirs[ndirs.index >= pd.Timestamp(start)]
    if end:
        ndirs = ndirs[ndirs.index <= pd.Timestamp(end)]
    return ndirs


def create_ndirs_proxy(market_data: pd.DataFrame,
                       retries: int = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    当无 NDIRS CSV 时，使用代理：USDCNY + 美国 5Y 利率的线性组合。
    返回 (ndirs_open 序列, 可选：含 proxy_usdcny, proxy_us5y 的扩展市场数据，用于特征).
    """
    try:
        import yfinance as yf
    except ImportError:
        return pd.DataFrame(), None

    retries = retries or CONFIG.get('fetch_retries', 3)
    start_d = market_data.index.min()
    end_d = market_data.index.max() + pd.Timedelta(days=5)
    proxy = None
    for _ in range(retries):
        try:
            proxy = yf.download(['CNY=X', '^FVX'], start=start_d, end=end_d,
                               auto_adjust=True, progress=False, group_by='ticker', timeout=30)
            break
        except Exception:
            time.sleep(CONFIG.get('fetch_retry_delay_seconds', 2))
    if proxy is None or proxy.empty:
        return pd.DataFrame(), None

    usdcny = _get_col_from_download(proxy, 'CNY=X', 'Close')
    us5y = _get_col_from_download(proxy, '^FVX', 'Close')
    if usdcny is None:
        usdcny = pd.Series(index=proxy.index, dtype=float)
    if us5y is None:
        us5y = pd.Series(index=proxy.index, dtype=float)
    usdcny = usdcny.ffill().bfill()
    us5y = us5y.ffill().bfill()
    np.random.seed(42)
    ndirs_series = 2.0 + 0.01 * usdcny + 0.1 * us5y + np.random.randn(len(proxy)) * 0.005
    proxy_ndirs = pd.DataFrame({'ndirs_open': ndirs_series}, index=proxy.index)
    # 供特征使用的显式代理列（与 market_data 对齐到同一 index 后由 build_features 使用）
    extra = pd.DataFrame({'proxy_usdcny': usdcny, 'proxy_us5y': us5y}, index=proxy.index)
    return proxy_ndirs, extra


def build_features(market_data: pd.DataFrame, ndirs_data: pd.DataFrame,
                   target_date: pd.Timestamp,
                   target_column: str = 'ndirs_open',
                   use_returns: bool = True, use_rate_spreads: bool = True,
                   missing_use_ffill: bool = True) -> Tuple[Optional[pd.Series], Optional[pd.Series]]:
    """
    构建特征：前一交易日收盘价 + 早开盘当日开盘价；
    可选：收益率、利差(10Y-2Y/10Y-5Y)、缺失标志(ffill 后补缺失计数)。
    target_column: ndirs_data 中作为预测目标的列名。
    """
    if target_date not in ndirs_data.index:
        return None, None
    if target_column not in ndirs_data.columns:
        return None, None
    target = ndirs_data.loc[target_date, target_column]

    prev_dates = market_data.index[market_data.index < target_date]
    if len(prev_dates) == 0:
        return None, None
    prev_date = prev_dates[-1]
    prev_prev_date = prev_dates[-2] if len(prev_dates) >= 2 else None

    features = {}
    prev_row = market_data.loc[prev_date:prev_date].iloc[0]

    # 1. 前一交易日所有收盘价
    for col in market_data.columns:
        if 'close' in col.lower():
            features[f'prev_{col}'] = prev_row[col]

    # 2. 收益率 (prev vs prev_prev)
    if use_returns and prev_prev_date is not None:
        prev_prev_row = market_data.loc[prev_prev_date:prev_prev_date].iloc[0]
        for col in market_data.columns:
            if 'close' in col.lower():
                p, pp = prev_row[col], prev_prev_row[col]
                if pd.notna(p) and pd.notna(pp) and (abs(pp) + 1e-10) != 0:
                    features[f'ret_{col}'] = (p - pp) / (pp + 1e-10)
                else:
                    features[f'ret_{col}'] = 0.0

    # 3. 利差：10Y-2Y, 10Y-5Y（基于前一日利率收盘）
    if use_rate_spreads:
        for name, (col_a, col_b) in [
            ('spread_10y_2y', ('prev_rate_us_10y_close', 'prev_rate_us_2y_close')),
            ('spread_10y_5y', ('prev_rate_us_10y_close', 'prev_rate_us_5y_close')),
        ]:
            va = features.get(col_a, np.nan)
            vb = features.get(col_b, np.nan)
            if pd.notna(va) and pd.notna(vb):
                features[name] = float(va) - float(vb)
            else:
                features[name] = 0.0

    # 4. 代理显式列（使用代理数据时）
    for proxy_col in ('proxy_usdcny', 'proxy_us5y'):
        if proxy_col in market_data.columns:
            features[f'prev_{proxy_col}'] = prev_row[proxy_col]

    # 5. 早开盘市场当日开盘价
    same_day_row = market_data.loc[market_data.index.date == target_date.date()]
    if len(same_day_row) > 0:
        row = same_day_row.iloc[0]
        for mkt in CONFIG.get('early_open_markets', ['japan_nikkei', 'australia_asx', 'korea_kospi']):
            open_col = f'index_{mkt}_open'
            if open_col in market_data.columns:
                features[f'early_{mkt}_open'] = row[open_col]

    if not features:
        return None, None

    feat_series = pd.Series(features)
    feat_series = feat_series.replace([np.inf, -np.inf], np.nan)
    n_missing = feat_series.isna().sum()
    if missing_use_ffill:
        feat_series = feat_series.ffill()
    feat_series = feat_series.fillna(0)
    if missing_use_ffill and n_missing > 0:
        feat_series['n_missing'] = n_missing
    return feat_series, target


def _filter_features(X: pd.DataFrame, feature_patterns: Optional[List[str]]) -> pd.DataFrame:
    """按特征名或前缀筛选列。feature_patterns 为空则返回全部。"""
    if not feature_patterns:
        return X
    keep = []
    for c in X.columns:
        for p in feature_patterns:
            if p in c or c.startswith(p.rstrip('_')) or c == p:
                keep.append(c)
                break
    if not keep:
        return X
    return X[[c for c in X.columns if c in set(keep)]]


def prepare_dataset(market_data: pd.DataFrame, ndirs_data: pd.DataFrame,
                    target_column: str = 'ndirs_open',
                    feature_patterns: Optional[List[str]] = None,
                    use_returns: bool = None, use_rate_spreads: bool = None,
                    missing_use_ffill: bool = None) -> Tuple[pd.DataFrame, pd.Series]:
    """准备完整训练数据集；target_column 指定目标列，feature_patterns 可筛选特征。"""
    use_returns = use_returns if use_returns is not None else CONFIG.get('use_returns', True)
    use_rate_spreads = use_rate_spreads if use_rate_spreads is not None else CONFIG.get('use_rate_spreads', True)
    missing_use_ffill = missing_use_ffill if missing_use_ffill is not None else CONFIG.get('missing_use_ffill', True)
    X_list, y_list, dates_used = [], [], []
    common_dates = ndirs_data.index.intersection(market_data.index)

    for d in common_dates:
        feat, tgt = build_features(market_data, ndirs_data, d,
                                  target_column=target_column,
                                  use_returns=use_returns, use_rate_spreads=use_rate_spreads,
                                  missing_use_ffill=missing_use_ffill)
        if feat is not None and not pd.isna(tgt):
            X_list.append(feat)
            y_list.append(tgt)
            dates_used.append(d)

    if not X_list:
        return pd.DataFrame(), pd.Series()

    X = pd.DataFrame(X_list, index=pd.DatetimeIndex(dates_used))
    X = X.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    X = _filter_features(X, feature_patterns)
    y = pd.Series(y_list, index=X.index)
    return X, y


# ==================== 模型定义 ====================

def get_models(model_choice: Optional[List[str]] = None,
               scale_tree_models: Optional[bool] = None,
               model_params: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """获取可选的预测模型；超参从 config.model_params 读取。"""
    from sklearn.linear_model import Ridge, ElasticNet, LinearRegression, Lasso, BayesianRidge
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    scale_trees = scale_tree_models if scale_tree_models is not None else CONFIG.get('scale_tree_models', False)
    tree_scaler = StandardScaler() if scale_trees else None
    params = model_params or CONFIG.get('model_params', {})

    def _make_pipe(scaler, model):
        if scaler is not None:
            return Pipeline([('scaler', scaler), ('model', model)])
        return Pipeline([('scaler', _IdentityScaler()), ('model', model)])

    class _IdentityScaler:
        def fit(self, X, y=None):
            return self
        def transform(self, X):
            return X
        def fit_transform(self, X, y=None):
            return X

    rp = params.get('ridge', {})
    ep = params.get('elasticnet', {})
    lp = params.get('lasso', {})
    brp = params.get('bayesian_ridge', {})
    rfp = params.get('random_forest', {})
    gbp = params.get('gradient_boosting', {})
    xgp = params.get('xgboost', {})
    svrp = params.get('svr', {})

    models = {
        'ridge': Pipeline([('scaler', StandardScaler()), ('model', Ridge(
            alpha=rp.get('alpha', 1.0), random_state=42))]),
        'elasticnet': Pipeline([('scaler', StandardScaler()), ('model', ElasticNet(
            alpha=ep.get('alpha', 0.1), l1_ratio=ep.get('l1_ratio', 0.5), random_state=42))]),
        'linear': Pipeline([('scaler', StandardScaler()), ('model', LinearRegression())]),
        'lasso': Pipeline([('scaler', StandardScaler()), ('model', Lasso(
            alpha=lp.get('alpha', 0.001), random_state=42))]),
        'bayesian_ridge': Pipeline([('scaler', StandardScaler()), ('model', BayesianRidge())]),
        'random_forest': _make_pipe(tree_scaler, RandomForestRegressor(
            n_estimators=rfp.get('n_estimators', 100),
            max_depth=rfp.get('max_depth', 10), random_state=42)),
        'gradient_boosting': _make_pipe(tree_scaler, GradientBoostingRegressor(
            n_estimators=gbp.get('n_estimators', 100),
            max_depth=gbp.get('max_depth', 5), random_state=42)),
    }
    try:
        import xgboost as xgb
        models['xgboost'] = _make_pipe(tree_scaler, xgb.XGBRegressor(
            n_estimators=xgp.get('n_estimators', 100),
            max_depth=xgp.get('max_depth', 5), random_state=42))
    except ImportError:
        pass
    try:
        from sklearn.svm import SVR
        models['svr'] = Pipeline([('scaler', StandardScaler()), ('model', SVR(
            kernel=svrp.get('kernel', 'rbf'),
            C=svrp.get('C', 1.0),
            epsilon=svrp.get('epsilon', 0.1)))])
    except ImportError:
        pass

    if model_choice:
        return {k: v for k, v in models.items() if k in model_choice}
    return models


def select_top_features(X: pd.DataFrame, y: pd.Series, top_k: int = 50,
                        method: str = 'correlation') -> List[str]:
    """简单特征选择：按与目标相关系数或随机森林 importance 取 top_k。"""
    if top_k <= 0 or top_k >= X.shape[1]:
        return list(X.columns)
    if method == 'correlation':
        corr = X.corrwith(y).abs().sort_values(ascending=False)
        return list(corr.head(top_k).index)
    if method == 'importance':
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42)
        m.fit(X.fillna(0), y)
        imp = pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False)
        return list(imp.head(top_k).index)
    return list(X.columns)


def backtest_models(X: pd.DataFrame, y: pd.Series, lookback: int,
                    model_names: Optional[List[str]] = None,
                    scale_tree_models: Optional[bool] = None
                    ) -> Tuple[Dict[str, Dict[str, float]], Dict]:
    """
    滚动窗口回测：用过去 lookback 天训练，预测下一天。
    返回各模型的 MAE, RMSE, MAPE, DirectionAccuracy, ResidualQ05, ResidualQ95 及详细 results。
    """
    models = get_models(model_names, scale_tree_models=scale_tree_models)
    results = {name: {'predictions': [], 'actuals': [], 'dates': []} for name in models}

    for i in range(lookback, len(X)):
        X_train = X.iloc[i - lookback:i]
        y_train = y.iloc[i - lookback:i]
        X_test = X.iloc[i:i + 1]
        y_test = y.iloc[i]
        test_date = X.index[i]

        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)[0]
            results[name]['predictions'].append(pred)
            results[name]['actuals'].append(y_test)
            results[name]['dates'].append(test_date)

    metrics = {}
    for name in models:
        preds = np.array(results[name]['predictions'])
        actuals = np.array(results[name]['actuals'])
        mae = np.mean(np.abs(preds - actuals))
        rmse = np.sqrt(np.mean((preds - actuals) ** 2))
        mape = np.mean(np.abs((preds - actuals) / (actuals + 1e-8))) * 100
        # 方向准确率：预测涨跌与实际涨跌一致的比例（与前一日比较）
        y_prev = np.roll(actuals, 1)
        y_prev[0] = actuals[0]  # 首日无前一日，用当日
        pred_dir = np.sign(preds - y_prev)
        actual_dir = np.sign(actuals - y_prev)
        dir_acc = np.mean(pred_dir == actual_dir) * 100
        # 预测区间用残差分位数
        residuals = actuals - preds
        q05 = np.percentile(residuals, 5)
        q95 = np.percentile(residuals, 95)
        metrics[name] = {
            'MAE': mae, 'RMSE': rmse, 'MAPE': mape,
            'DirectionAccuracy%': dir_acc,
            'ResidualQ05': q05, 'ResidualQ95': q95,
        }
    return metrics, results


def write_backtest_report(metrics: Dict[str, Dict[str, float]], lookback: int,
                          report_path: str, run_time: Optional[str] = None,
                          run_params: Optional[Dict[str, Any]] = None) -> None:
    """Write backtest report to file with run parameters."""
    lines = [
        "=" * 60,
        "NDIRS Backtest & Model Comparison Report",
        "=" * 60,
        "",
        f"Generated: {run_time or datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "-" * 60,
        "Run Parameters",
        "-" * 60,
        "",
    ]
    if run_params:
        for k, v in run_params.items():
            if isinstance(v, (dict, list)) and len(str(v)) > 80:
                lines.append(f"  {k}:")
                for ik, iv in (v.items() if isinstance(v, dict) else enumerate(v)):
                    lines.append(f"    {ik}: {iv}")
            else:
                lines.append(f"  {k}: {v}")
        lines.append("")
    lines.extend([
        "-" * 60,
        "Model Metrics Comparison",
        "-" * 60,
        "",
    ])
    comp = pd.DataFrame(metrics).T.round(6)
    lines.append(comp.to_string())
    lines.append("")
    text = "\n".join(lines)
    try:
        os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(text)
    except Exception as e:
        logging.warning("Failed to write backtest report %s: %s", report_path, e)


def plot_backtest_chart(backtest_results: Dict, metrics: Dict[str, Dict[str, float]],
                       model_list: List[str], target_name: str, output_path: str) -> None:
    """Plot backtest comparison: Actual vs model predictions, highlight best model (lowest RMSE)."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        # Use ASCII-safe font to avoid encoding issues
        try:
            plt.rcParams['font.family'] = 'DejaVu Sans'
        except Exception:
            pass
    except ImportError:
        logging.warning("matplotlib not installed, skipping backtest chart")
        return
    dates = backtest_results[model_list[0]]["dates"]
    actuals = np.array(backtest_results[model_list[0]]["actuals"])
    best_model = min(model_list, key=lambda m: metrics.get(m, {}).get('RMSE', float('inf')))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates, actuals, 'k-', linewidth=2, label='Actual', zorder=10)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(model_list) + 1, 10)))
    for i, m in enumerate(model_list):
        preds = np.array(backtest_results[m]["predictions"])
        lw = 2.5 if m == best_model else 1.2
        ls = '-' if m == best_model else '--'
        label = f"{m} (Best)" if m == best_model else m
        ax.plot(dates, preds, linewidth=lw, linestyle=ls, color=colors[i % 10],
                alpha=0.9, label=label)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.xticks(rotation=45)
    ax.set_xlabel('Date')
    ax.set_ylabel('Value')
    ax.set_title(f'Backtest: {target_name} (Best: {best_model})')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    try:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        fig.savefig(output_path, dpi=120)
        plt.close(fig)
    except Exception as e:
        logging.warning("Failed to save backtest chart %s: %s", output_path, e)


def save_best_predictions_summary(csv_path: str, date_val, target_summaries: Dict[str, Dict[str, Any]]) -> None:
    """
    将各目标最佳预测结果追加到汇总文件。
    列: Date, <target>_best_model, <target>_pred, <target>_actual, ...
    同日期则更新该行。
    """
    if not target_summaries:
        return
    row = {"Date": date_val}
    for tname, info in target_summaries.items():
        row[f"{tname}_best_model"] = info.get("best_model", "")
        row[f"{tname}_pred"] = info.get("best_pred", np.nan)
        row[f"{tname}_actual"] = info.get("actual", np.nan)
    new_df = pd.DataFrame([row])
    new_df["Date"] = pd.to_datetime(new_df["Date"])
    if os.path.exists(csv_path):
        try:
            existing = pd.read_csv(csv_path)
            existing["Date"] = pd.to_datetime(existing["Date"])
            merged = existing.merge(new_df, on="Date", how="outer", suffixes=("", "_new"))
            for c in new_df.columns:
                if c == "Date":
                    continue
                if f"{c}_new" in merged.columns:
                    merged[c] = merged[f"{c}_new"].fillna(merged[c])
                    merged.drop(columns=[f"{c}_new"], inplace=True)
            out = merged
        except Exception as e:
            logging.warning("Merge best_predictions_summary failed, overwriting: %s", e)
            out = new_df
    else:
        out = new_df
    out = out.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    try:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    except Exception as e:
        logging.warning("Failed to write best_predictions_summary %s: %s", csv_path, e)


def save_predictions_csv(csv_path: str, new_rows: pd.DataFrame,
                         model_columns: List[str]) -> None:
    """
    将预测结果写入/追加到 CSV。列: Date, Actual, <model1>, <model2>, ...
    若文件已存在则按 Date 合并（同日期用新值更新）；否则创建。按日期排序后保存。
    """
    if new_rows.empty:
        return
    cols = ["Date", "Actual"] + [c for c in model_columns if c in new_rows.columns]
    out = new_rows[[c for c in cols if c in new_rows.columns]].copy()
    out["Date"] = pd.to_datetime(out["Date"])
    if os.path.exists(csv_path):
        try:
            existing = pd.read_csv(csv_path)
            existing["Date"] = pd.to_datetime(existing["Date"])
            merged = existing.merge(out, on="Date", how="outer", suffixes=("", "_new"))
            for c in model_columns:
                if f"{c}_new" in merged.columns:
                    merged[c] = merged[f"{c}_new"].fillna(merged.get(c))
                    merged.drop(columns=[f"{c}_new"], inplace=True)
            if "Actual_new" in merged.columns:
                merged["Actual"] = merged["Actual_new"].fillna(merged["Actual"])
                merged.drop(columns=["Actual_new"], inplace=True)
            out = merged
        except Exception as e:
            logging.warning("Merge predictions CSV failed, overwriting: %s", e)
    out = out.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    try:
        out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    except Exception as e:
        logging.warning("Failed to write predictions CSV %s: %s", csv_path, e)


def backtest_results_to_dataframe(backtest_results: Dict, model_list: List[str]
                                   ) -> pd.DataFrame:
    """将 backtest_results 转为 DataFrame：每行一个日期，列 Date, Actual, model1, model2, ..."""
    dates = backtest_results[model_list[0]]["dates"]
    rows = []
    for i, d in enumerate(dates):
        row = {"Date": d, "Actual": backtest_results[model_list[0]]["actuals"][i]}
        for m in model_list:
            row[m] = backtest_results[m]["predictions"][i]
        rows.append(row)
    return pd.DataFrame(rows)


def predict_latest(market_data: pd.DataFrame, ndirs_data: pd.DataFrame,
                   lookback: int, model_name: str = 'ridge',
                   target_column: str = 'ndirs_open',
                   feature_columns: Optional[List[str]] = None,
                   feature_patterns: Optional[List[str]] = None,
                   scale_tree_models: Optional[bool] = None
                   ) -> Tuple[float, pd.DataFrame]:
    """
    对最新一日目标进行预测。
    返回: (预测值, 特征 DataFrame)。feature_columns 指定使用列；feature_patterns 为 prepare_dataset 的特征前缀筛选。
    """
    models = get_models([model_name], scale_tree_models=scale_tree_models)
    if model_name not in models:
        model_name = list(models.keys())[0]
    model = models[model_name]

    X, y = prepare_dataset(market_data, ndirs_data, target_column=target_column,
                          feature_patterns=feature_patterns)
    if feature_columns is not None:
        use_cols = [c for c in feature_columns if c in X.columns]
        if use_cols:
            X = X[use_cols]
    if len(X) < lookback:
        raise ValueError(f"Insufficient data: need {lookback} days, have {len(X)}")

    latest_date = ndirs_data.index[-1]
    feat, _ = build_features(market_data, ndirs_data, latest_date, target_column=target_column)
    if feat is None:
        raise ValueError("Cannot build features for latest date")

    X_train = X.iloc[-lookback:]
    y_train = y.iloc[-lookback:]
    cols = list(X_train.columns)
    feat_df = pd.DataFrame([feat])
    for c in cols:
        if c not in feat_df.columns:
            feat_df[c] = 0
    feat_df = feat_df[cols]

    model.fit(X_train, y_train)
    pred = model.predict(feat_df)[0]
    return pred, feat_df


def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    # 预解析 --config，支持指定配置文件
    pre_parser = argparse.ArgumentParser()
    pre_parser.add_argument('--config', default='')
    pre_args, _ = pre_parser.parse_known_args()
    if pre_args.config and os.path.exists(pre_args.config):
        global CONFIG
        CONFIG = _load_config(pre_args.config)

    cfg = CONFIG
    parser = argparse.ArgumentParser(description='NDIRS Multi-Target Prediction System')
    parser.add_argument('--config', type=str, default='', help='Config file path')
    parser.add_argument('--lookback', type=int, default=None, help='Lookback days')
    parser.add_argument('--models', type=str, default='', help='Comma-separated model names')
    parser.add_argument('--ndirs-csv', type=str, default='', help='Target data CSV path')
    parser.add_argument('--days', type=int, default=None, help='Historical data days')
    parser.add_argument('--predict-only', action='store_true', help='Run latest prediction only')
    parser.add_argument('--quick', action='store_true', help='Quick mode')
    parser.add_argument('--cache-dir', type=str, default='', help='Market data cache dir')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose logging')
    parser.add_argument('--no-scale-trees', action='store_true', help='No scaling for tree models')
    parser.add_argument('--top-features', type=int, default=None, help='Feature selection count (0=off)')
    parser.add_argument('--market-file', type=str, default='', help='Local market data file path')
    parser.add_argument('--backtest-report', type=str, default='', help='Backtest report path')
    parser.add_argument('--predictions-csv', type=str, default='', help='Predictions CSV path')
    parser.add_argument('--best-predictions-summary', type=str, default='', help='Best predictions summary CSV path')
    parser.add_argument('--plot-backtest', action='store_true', help='Output backtest comparison chart')
    args = parser.parse_args()

    # 合并：命令行覆盖 config
    lookback = args.lookback if args.lookback is not None else cfg.get('lookback', 60)
    days = args.days if args.days is not None else cfg.get('days', 120)
    models_str = args.models if args.models else ','.join(cfg.get('models', ['ridge', 'random_forest', 'xgboost', 'gradient_boosting']))
    ndirs_csv = args.ndirs_csv if args.ndirs_csv else cfg.get('ndirs_csv', '5y_cny_ndirs.csv')
    if ndirs_csv and not os.path.isabs(ndirs_csv):
        ndirs_csv = os.path.join(project_dir, ndirs_csv)
    use_local = cfg.get('use_local_market_data', False) or (args.market_file != '')
    market_file = args.market_file if args.market_file else cfg.get('market_file', '')
    if market_file and not os.path.isabs(market_file):
        market_file = os.path.join(project_dir, market_file) if market_file else ''
    cache_dir = args.cache_dir if args.cache_dir else (cfg.get('cache_dir') or os.environ.get('NDIRS_CACHE_DIR', ''))
    top_features = args.top_features if args.top_features is not None else cfg.get('top_features', 0)
    scale_trees = False if args.no_scale_trees else cfg.get('scale_tree_models', True)
    backtest_report_path = args.backtest_report or cfg.get('backtest_report', 'backtest_report.txt')
    if backtest_report_path and not os.path.isabs(backtest_report_path):
        backtest_report_path = os.path.join(project_dir, backtest_report_path)
    predictions_csv_path = args.predictions_csv or cfg.get('predictions_csv', 'predictions.csv')
    if predictions_csv_path and not os.path.isabs(predictions_csv_path):
        predictions_csv_path = os.path.join(project_dir, predictions_csv_path)
    best_summary_cfg = args.best_predictions_summary or cfg.get('best_predictions_summary', '')
    plot_backtest = args.plot_backtest or cfg.get('output_backtest_chart', False)
    quick = args.quick or cfg.get('quick', False)
    predict_only = args.predict_only or cfg.get('predict_only', False)
    model_list = [m.strip() for m in models_str.split(',') if m.strip()]
    CONFIG.update({
        'lookback': lookback, 'days': days, 'models': model_list, 'ndirs_csv': ndirs_csv,
        'use_local_market_data': use_local, 'market_file': market_file, 'cache_dir': cache_dir,
        'top_features': top_features, 'scale_tree_models': scale_trees,
        'quick': quick, 'predict_only': predict_only, 'output_backtest_chart': plot_backtest,
    })

    if args.verbose:
        logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    run_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    start_str = start_date.strftime('%Y-%m-%d')
    end_str = end_date.strftime('%Y-%m-%d')

    print("=" * 60)
    print("NDIRS Multi-Target Prediction System")
    print("=" * 60)
    print(f"\nData range: {start_str} ~ {end_str}")
    print(f"Lookback: {lookback}")

    # 1. Market data: from file or fetch
    print("\n[1] Preparing market data...")
    if use_local and market_file and os.path.exists(market_file):
        market_data = load_market_data_from_file(market_file, start_str, end_str)
        if market_data.empty:
            print(f"    Error: Failed to load from file: {market_file}")
            return
        market_data = market_data[~market_data.index.duplicated(keep='first')]
        print(f"    Loaded {len(market_data)} trading days, {len(market_data.columns)} cols: {market_file}")
    else:
        if market_file:
            print(f"    File not found {market_file}, fetching online...")
        market_data = fetch_all_market_data(start_str, end_str, quick=quick,
                                           cache_dir=cache_dir or None, verbose=args.verbose)
        market_data = market_data[~market_data.index.duplicated(keep='first')]
        print(f"    Fetched {len(market_data)} trading days, {len(market_data.columns)} cols")

    # 预解析 targets 以获取需加载的目标列
    raw_targets = cfg.get('targets') or []
    target_columns_to_load = None
    if raw_targets:
        target_columns_to_load = [t.get('column') or t.get('col', 'ndirs_open') for t in raw_targets]

    # 2. 加载/生成 NDIRS 数据；代理时合并 proxy 列供特征使用
    print("\n[2] Loading target data...")
    ndirs_data = load_ndirs_data(ndirs_csv, start_str, end_str, target_columns=target_columns_to_load)
    if ndirs_data.empty:
        print("    NDIRS CSV not found, using proxy (USDCNY + US yields)...")
        ndirs_data, proxy_extra = create_ndirs_proxy(market_data)
        if proxy_extra is not None:
            proxy_extra = proxy_extra.reindex(market_data.index).ffill().bfill()
            market_data = market_data.join(proxy_extra, how='left')
        if ndirs_data.empty:
            print("    Error: Proxy data failed")
            return
        ndirs_data = ndirs_data.reindex(market_data.index).ffill().bfill()
    else:
        print(f"    Loaded {len(ndirs_data)} rows from CSV")
    ndirs_data = ndirs_data.dropna()

    common_idx = market_data.index.intersection(ndirs_data.index)
    market_data = market_data.loc[common_idx]
    ndirs_data = ndirs_data.loc[common_idx]

    # 解析目标列表：多目标或单目标（向后兼容）
    if not raw_targets:
        raw_targets = [{
            'name': 'ndirs',
            'column': 'ndirs_open' if 'ndirs_open' in ndirs_data.columns else ndirs_data.columns[0],
            'lookback': lookback,
            'features': [],
            'models': model_list,
        }]
    targets = []
    for t in raw_targets:
        col = t.get('column') or t.get('col', 'ndirs_open')
        if col not in ndirs_data.columns:
            if args.verbose:
                logging.warning("目标 %s 列 %s 不在数据中，跳过", t.get('name', col), col)
            continue
        targets.append({
            'name': t.get('name', col),
            'column': col,
            'lookback': t.get('lookback', lookback),
            'features': t.get('features') or [],
            'models': t.get('models') or model_list,
        })

    if not targets:
        print("Error: No valid prediction targets")
        return

    use_multi_target_paths = len(targets) > 1 or bool(cfg.get('targets'))

    def _run_target(tcfg: Dict) -> Optional[Dict[str, Dict[str, Any]]]:
        """返回 {tname: {best_model, best_pred, actual}} 用于汇总，失败时返回 None。"""
        tname = tcfg['name']
        tcol = tcfg['column']
        tblook = tcfg['lookback']
        tfeat = tcfg['features']
        tmodels = tcfg['models'] if isinstance(tcfg['models'], list) else model_list
        if use_multi_target_paths:
            t_report = backtest_report_path.replace('.txt', f'_{tname}.txt') if '.txt' in backtest_report_path else f'{backtest_report_path}_{tname}.txt'
            t_pred = predictions_csv_path.replace('.csv', f'_{tname}.csv') if '.csv' in predictions_csv_path else f'{predictions_csv_path}_{tname}.csv'
            report_dir = os.path.dirname(backtest_report_path) or '.'
            t_chart = os.path.join(report_dir, f'backtest_chart_{tname}.png')
        else:
            t_report, t_pred = backtest_report_path, predictions_csv_path
            report_dir = os.path.dirname(backtest_report_path) or '.'
            t_chart = os.path.join(report_dir, 'backtest_chart.png')

        if len(market_data) < tblook or len(ndirs_data) < tblook:
            print(f"  Target {tname}: Insufficient data ({tblook} days), skipping")
            return None
        X, y = prepare_dataset(market_data, ndirs_data, target_column=tcol, feature_patterns=tfeat if tfeat else None)
        if top_features > 0:
            selected = select_top_features(X, y, top_k=top_features, method='correlation')
            X = X[[c for c in selected if c in X.columns]]
        feat_cols = list(X.columns) if top_features > 0 else None
        print(f"\n[Target: {tname}] col={tcol} lookback={tblook} features={len(X.columns)} models={tmodels}")

        if predict_only:
            latest_date = ndirs_data.index[-1]
            actual_val = float(ndirs_data[tcol].iloc[-1]) if len(ndirs_data) > 0 else np.nan
            row = {"Date": latest_date, "Actual": actual_val}
            best_m, best_p = None, np.nan
            for m in tmodels:
                try:
                    pred, _ = predict_latest(market_data, ndirs_data, tblook, m,
                                            target_column=tcol, feature_columns=feat_cols,
                                            feature_patterns=tfeat if tfeat else None,
                                            scale_tree_models=scale_trees)
                    row[m] = pred
                    if best_m is None and not (isinstance(pred, float) and np.isnan(pred)):
                        best_m, best_p = m, pred
                except Exception:
                    row[m] = np.nan
            save_predictions_csv(t_pred, pd.DataFrame([row]), tmodels)
            print(f"  Latest prediction {tname}: {row}")
            return {tname: {"best_model": best_m or "", "best_pred": best_p, "actual": actual_val}}

        metrics, backtest_results = backtest_models(X, y, tblook, tmodels, scale_tree_models=scale_trees)
        run_params = {
            'target': tname, 'column': tcol, 'lookback': tblook, 'features_filter': tfeat,
            'models': tmodels, 'use_local_market_data': use_local, 'ndirs_csv': ndirs_csv,
            'scale_tree_models': scale_trees, 'top_features': top_features,
        }
        write_backtest_report(metrics, tblook, t_report, run_time_str, run_params)
        if plot_backtest:
            plot_backtest_chart(backtest_results, metrics, tmodels, tname, t_chart)
            print(f"  Chart: {t_chart}")
        pred_df = backtest_results_to_dataframe(backtest_results, tmodels)
        save_predictions_csv(t_pred, pred_df, tmodels)

        latest_date = ndirs_data.index[-1]
        actual_val = float(ndirs_data[tcol].iloc[-1]) if len(ndirs_data) > 0 else np.nan
        latest_row = {"Date": latest_date, "Actual": actual_val}
        for m in tmodels:
            try:
                pred, _ = predict_latest(market_data, ndirs_data, tblook, m,
                                        target_column=tcol, feature_columns=feat_cols,
                                        feature_patterns=tfeat if tfeat else None,
                                        scale_tree_models=scale_trees)
                q05 = metrics.get(m, {}).get('ResidualQ05', 0)
                q95 = metrics.get(m, {}).get('ResidualQ95', 0)
                print(f"    {m}: {pred:.4f}  interval: [{pred + q05:.4f}, {pred + q95:.4f}]")
                latest_row[m] = pred
            except Exception as e:
                print(f"    {m}: Failed - {e}")
                latest_row[m] = np.nan
        save_predictions_csv(t_pred, pd.DataFrame([latest_row]), tmodels)
        print(f"  Report: {t_report}  Predictions: {t_pred}  Actual: {actual_val:.4f}")
        best_model = min(tmodels, key=lambda m: metrics.get(m, {}).get('RMSE', float('inf')))
        best_pred = latest_row.get(best_model, np.nan)
        return {tname: {"best_model": best_model, "best_pred": best_pred, "actual": actual_val}}

    best_summary_path = best_summary_cfg if best_summary_cfg else cfg.get('best_predictions_summary', '')
    if not best_summary_path:
        base = os.path.dirname(backtest_report_path) or '.'
        best_summary_path = os.path.join(base, 'best_predictions_summary.csv')
    if best_summary_path and not os.path.isabs(best_summary_path):
        best_summary_path = os.path.join(project_dir, best_summary_path)
    target_summaries = {}
    for t in targets:
        res = _run_target(t)
        if res:
            target_summaries.update(res)
    if target_summaries and best_summary_path:
        latest_date = ndirs_data.index[-1]
        save_best_predictions_summary(best_summary_path, latest_date, target_summaries)
        print(f"\n  Best predictions summary appended: {best_summary_path}")


if __name__ == '__main__':
    main()
