# region imports
from AlgorithmImports import *
# endregion
# factor_library.py
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from datetime import time
import warnings
warnings.filterwarnings('ignore')

class BaseFactor(ABC):
    """因子基类"""

    @abstractmethod
    def calculate(self, data: pd.DataFrame, **kwargs) -> pd.Series:
        """计算因子"""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """因子名称"""
        pass

    @property
    @abstractmethod
    def frequency(self) -> str:
        """因子频率: 'minute' or 'daily'"""
        pass

    @property
    def data_type(self) -> str:
        """因子所需的数据类型, 默认为价格/成交量类数据。"""
        return "price"

# ================== 公共工具函数 ==================

def _neutralize_against_momentum(
    df: pd.DataFrame,
    factor_columns: List[str],
    momentum_lookback: int = 20,
    min_obs: int = 10,
    suffix: str = "_momentum_neutral"
) -> pd.DataFrame:
    """为给定列添加动量中性化残差列。

    Parameters
    ----------
    df : pd.DataFrame
        包含Symbol、date和Close列的截面日频数据。
    factor_columns : List[str]
        需要做动量中性化的因子列。
    momentum_lookback : int, optional
        计算动量的回溯窗口，默认20日。
    min_obs : int, optional
        进行截面回归时要求的最少样本数，默认10。
    suffix : str, optional
        动量中性化列的后缀名，默认"_momentum_neutral"。

    Returns
    -------
    pd.DataFrame
        添加了动量中性化列的数据副本。
    """

    if not factor_columns:
        return df

    required_cols = {'Symbol', 'date', 'Close'}
    if not required_cols.issubset(df.columns):
        return df

    result_df = df.copy()
    momentum_col = result_df.groupby('Symbol')['Close'].transform(
        lambda x: x.pct_change(momentum_lookback)
    )
    result_df['_momentum_base'] = momentum_col

    for col in factor_columns:
        if col in result_df.columns:
            result_df[f"{col}{suffix}"] = result_df[col]

    for date, date_data in result_df.groupby('date'):
        momentum_slice = date_data['_momentum_base']
        if momentum_slice.notna().sum() < min_obs:
            continue

        for col in factor_columns:
            if col not in date_data.columns:
                continue

            neutral_col = f"{col}{suffix}"
            values = date_data[col]
            valid_mask = momentum_slice.notna() & values.notna()

            if valid_mask.sum() < min_obs:
                continue

            X = momentum_slice[valid_mask]
            Y = values[valid_mask]

            X_mean = X.mean()
            Y_mean = Y.mean()
            X_centered = X - X_mean
            denom = (X_centered ** 2).sum()

            if denom <= 1e-12:
                continue

            beta = ((X_centered) * (Y - Y_mean)).sum() / denom
            alpha = Y_mean - beta * X_mean
            residuals = Y - (alpha + beta * X)

            result_df.loc[date_data.index[valid_mask], neutral_col] = residuals

    return result_df.drop(columns=['_momentum_base'])


def _get_datetime_series(df: pd.DataFrame) -> pd.Series:
    """尝试从常见列名中解析分钟级时间列。"""

    for column in ['Time', 'time', 'Datetime', 'datetime', 'DateTime']:
        if column in df.columns:
            try:
                return pd.to_datetime(df[column])
            except Exception:
                continue
    return None


def _regular_trading_minutes_mask(df: pd.DataFrame, datetime_series: Optional[pd.Series]) -> pd.Series:
    """构造常规交易时间段(09:35-11:30, 13:00-14:55)的布尔掩码。"""

    if datetime_series is None:
        return pd.Series(True, index=df.index)

    times = datetime_series.dt.time
    morning_mask = (times >= time(9, 35)) & (times <= time(11, 30))
    afternoon_mask = (times >= time(13, 0)) & (times <= time(14, 55))
    return pd.Series(morning_mask | afternoon_mask, index=df.index)


def _minute_group_keys(df: pd.DataFrame) -> List[str]:
    """根据是否存在Symbol列确定分钟数据的分组键。"""

    keys: List[str] = ['date']
    if 'Symbol' in df.columns:
        keys.insert(0, 'Symbol')
    return keys

# ================== 筹码分布因子 ==================

class ChipDistributionFactors(BaseFactor):
    """筹码分布因子族"""
    
    @property
    def name(self):
        return "chip_distribution"
    
    @property
    def frequency(self):
        return "daily"
    
    def calculate(self, daily_data: pd.DataFrame, lookback: int = 120, **kwargs) -> pd.DataFrame:
        """计算所有筹码分布因子"""
        df = daily_data.copy()
        df = df.sort_values(['Symbol', 'date'])
        
        result_cols = []
        
        for symbol in df['Symbol'].unique():
            symbol_mask = df['Symbol'] == symbol
            symbol_data = df[symbol_mask].copy()
            
            if len(symbol_data) < 2:
                continue
            
            closes = symbol_data['Close'].values
            n = len(closes)
            
            # 初始化所有筹码分布因子
            chip_dist1 = np.zeros(n)
            chip_dist2 = np.zeros(n)
            chip_dist3 = np.zeros(n)
            chip_dist4 = np.zeros(n)
            chip_dist5 = np.zeros(n)
            chip_dist6 = np.zeros(n)
            
            for i in range(n):
                start_idx = max(0, i - lookback + 1)
                window_data = closes[start_idx:i+1]
                
                if len(window_data) >= 20:
                    # 计算各个分位数
                    p95 = np.percentile(window_data, 95)
                    p85 = np.percentile(window_data, 85)
                    p75 = np.percentile(window_data, 75)
                    p25 = np.percentile(window_data, 25)
                    p15 = np.percentile(window_data, 15)
                    p05 = np.percentile(window_data, 5)
                    chip_highest = np.max(window_data)
                    
                    # 90%筹码集中度
                    if abs(p95 + p05) > 1e-8:
                        chip_dist1[i] = 2 * (p95 - p05) / abs(p95 + p05)
                    if chip_highest > 1e-8:
                        chip_dist2[i] = (p95 - p05) / chip_highest
                    
                    # 70%筹码集中度
                    if abs(p85 + p15) > 1e-8:
                        chip_dist3[i] = 2 * (p85 - p15) / abs(p85 + p15)
                    if chip_highest > 1e-8:
                        chip_dist4[i] = (p85 - p15) / chip_highest
                    
                    # 50%筹码集中度
                    if abs(p75 + p25) > 1e-8:
                        chip_dist5[i] = 2 * (p75 - p25) / abs(p75 + p25)
                    if chip_highest > 1e-8:
                        chip_dist6[i] = (p75 - p25) / chip_highest
            
            # 赋值回DataFrame
            df.loc[symbol_mask, 'chip_dist1'] = chip_dist1
            df.loc[symbol_mask, 'chip_dist2'] = chip_dist2
            df.loc[symbol_mask, 'chip_dist3'] = chip_dist3
            df.loc[symbol_mask, 'chip_dist4'] = chip_dist4
            df.loc[symbol_mask, 'chip_dist5'] = chip_dist5
            df.loc[symbol_mask, 'chip_dist6'] = chip_dist6
        
        # 填充NaN值
        chip_cols = ['chip_dist1', 'chip_dist2', 'chip_dist3',
                    'chip_dist4', 'chip_dist5', 'chip_dist6']
        for col in chip_cols:
            if col in df.columns:
                df[col] = df[col].replace([np.inf, -np.inf], 0).fillna(0)

        return _neutralize_against_momentum(df, chip_cols)

class ASRFactors(BaseFactor):
    """ASR (Active Share Ratio) 因子族"""
    
    @property
    def name(self):
        return "asr_factors"
    
    @property
    def frequency(self):
        return "daily"
    
    def calculate(self, daily_data: pd.DataFrame, lookback: int = 120, threshold: float = 0.1, **kwargs) -> pd.DataFrame:
        """计算ASR因子族"""
        df = daily_data.copy()
        df = df.sort_values(['Symbol', 'date'])
        
        for symbol in df['Symbol'].unique():
            symbol_mask = df['Symbol'] == symbol
            symbol_data = df[symbol_mask].copy()
            symbol_indices = symbol_data.index
            
            if len(symbol_data) < 20:
                df.loc[symbol_mask, ['asr_t', 'asr_upper_t', 'asr_lower_t', 
                                     'asr_above_t', 'asr_below_t']] = 0
                continue
            
            closes = symbol_data['Close'].values
            volumes = symbol_data['Volume'].values
            n = len(closes)
            
            asr_t = np.zeros(n)
            asr_upper_t = np.zeros(n)
            asr_lower_t = np.zeros(n)
            asr_above_t = np.zeros(n)
            asr_below_t = np.zeros(n)
            
            for i in range(n):
                start_idx = max(0, i - lookback + 1)
                window_closes = closes[start_idx:i+1]
                window_volumes = volumes[start_idx:i+1]
                
                if len(window_closes) >= 20:
                    total_volume = window_volumes.sum()
                    
                    if total_volume > 0:
                        # 计算成交量加权平均价格
                        weights = window_volumes / total_volume
                        return_price = np.average(window_closes, weights=weights)
                        
                        high_price = return_price * (1 + threshold)
                        low_price = return_price * (1 - threshold)
                        
                        # 计算各个区间的成交量占比
                        mask_t = (window_closes >= low_price) & (window_closes <= high_price)
                        asr_t[i] = window_volumes[mask_t].sum() / total_volume if mask_t.any() else 0
                        
                        mask_upper = (window_closes >= return_price) & (window_closes <= high_price)
                        asr_upper_t[i] = window_volumes[mask_upper].sum() / total_volume if mask_upper.any() else 0
                        
                        mask_lower = (window_closes >= low_price) & (window_closes <= return_price)
                        asr_lower_t[i] = window_volumes[mask_lower].sum() / total_volume if mask_lower.any() else 0
                        
                        mask_above = window_closes > high_price
                        asr_above_t[i] = window_volumes[mask_above].sum() / total_volume if mask_above.any() else 0
                        
                        mask_below = window_closes < low_price
                        asr_below_t[i] = window_volumes[mask_below].sum() / total_volume if mask_below.any() else 0
            
            # 赋值
            df.loc[symbol_mask, 'asr_t'] = asr_t
            df.loc[symbol_mask, 'asr_upper_t'] = asr_upper_t
            df.loc[symbol_mask, 'asr_lower_t'] = asr_lower_t
            df.loc[symbol_mask, 'asr_above_t'] = asr_above_t
            df.loc[symbol_mask, 'asr_below_t'] = asr_below_t
        
        asr_cols = ['asr_t', 'asr_upper_t', 'asr_lower_t', 'asr_above_t', 'asr_below_t']
        return _neutralize_against_momentum(df, asr_cols)

# ================== 分钟级因子 ==================

class DPPCorrFactor(BaseFactor):
    """价格变化与价格水平相关性因子"""
    
    @property
    def name(self):
        return "dP_P_Corr"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, window: int = 20, **kwargs) -> pd.Series:
        """计算dP_P_Corr因子"""
        df = minute_data.copy()
        df['price_change'] = df['Close'].diff()
        df['price_level'] = df['Close']
        df['dP_P_Corr'] = df['price_change'].rolling(window=window, min_periods=10).corr(df['price_level'])
        return df['dP_P_Corr'].fillna(0)

class CSAdjustedMomentum(BaseFactor):
    """截面调整动量因子"""
    
    @property
    def name(self):
        return "cs_adjusted_momentum"
    
    @property
    def frequency(self):
        return "daily"
    
    def calculate(self, daily_data: pd.DataFrame, lookback: int = 20, **kwargs) -> pd.DataFrame:
        """计算截面调整动量"""
        df = daily_data.copy()
        df = df.sort_values(['Symbol', 'date'])
        
        # 初始化列
        df['returns'] = df.groupby('Symbol')['Close'].pct_change()
        df['raw_momentum'] = df.groupby('Symbol')['Close'].transform(
            lambda x: x.pct_change(lookback)
        )
        df['rolling_vol'] = df.groupby('Symbol')['returns'].transform(
            lambda x: x.rolling(lookback, min_periods=10).std()
        )
        
        # 按日期进行截面调整
        df['cs_adjusted_momentum'] = 0
        
        for date in df['date'].unique():
            date_mask = df['date'] == date
            date_data = df[date_mask].copy()
            
            # 计算winner和loser的波动率
            valid_mask = date_data['raw_momentum'].notna() & date_data['rolling_vol'].notna()
            
            if valid_mask.sum() >= 10:
                momentum_values = date_data.loc[valid_mask, 'raw_momentum']
                winner_threshold = momentum_values.quantile(0.7)
                loser_threshold = momentum_values.quantile(0.3)
                
                is_winner = date_data['raw_momentum'] >= winner_threshold
                is_loser = date_data['raw_momentum'] <= loser_threshold
                
                winner_vol = date_data.loc[is_winner, 'rolling_vol'].mean()
                loser_vol = date_data.loc[is_loser, 'rolling_vol'].mean()
                
                # 计算调整后的动量
                if pd.notna(winner_vol) and pd.notna(loser_vol) and winner_vol > 0 and loser_vol > 0:
                    wl_volatility = np.sqrt((winner_vol**2 + loser_vol**2) / 2)
                    if wl_volatility > 0:
                        df.loc[date_mask, 'cs_adjusted_momentum'] = date_data['raw_momentum'] / wl_volatility
                    else:
                        df.loc[date_mask, 'cs_adjusted_momentum'] = date_data['raw_momentum']
                else:
                    df.loc[date_mask, 'cs_adjusted_momentum'] = date_data['raw_momentum']
            else:
                df.loc[date_mask, 'cs_adjusted_momentum'] = date_data['raw_momentum']
        
        df['cs_adjusted_momentum'] = df['cs_adjusted_momentum'].fillna(0)
        
        # 清理临时列
        df = df.drop(['returns', 'raw_momentum', 'rolling_vol'], axis=1)
        
        return df

class TrendFollowingIntensity(BaseFactor):
    """趋势跟随强度因子"""
    
    @property
    def name(self):
        return "trend_following_intensity"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, shares_outstanding: float = 1e9, **kwargs) -> pd.Series:
        """计算趋势跟随强度"""
        df = minute_data.copy()
        df = df.sort_values('Time')
        
        if len(df) < 100:
            return pd.Series([0] * len(df), index=df.index)
        
        # 计算过去的成交量分位数
        volume_90 = df['Volume'].rolling(window=100, min_periods=50).quantile(0.9)
        
        # 趋势交易时刻
        trend_mask = df['Volume'] > volume_90
        
        if trend_mask.sum() < 2:
            return pd.Series([0] * len(df), index=df.index)
        
        # 计算支撑和阻力
        trend_close_mean = df.loc[trend_mask, 'Close'].mean()
        
        support_mask = trend_mask & (df['Close'] < trend_close_mean)
        resistance_mask = trend_mask & (df['Close'] > trend_close_mean)
        
        support_volume = df.loc[support_mask, 'Volume'].sum()
        resistance_volume = df.loc[resistance_mask, 'Volume'].sum()
        
        # 计算因子值
        volume_diff = support_volume - resistance_volume
        factor_value = volume_diff / shares_outstanding
        
        # 返回每分钟相同的值
        return pd.Series([factor_value] * len(df), index=df.index)

class DiffStdFactor(BaseFactor):
    """成交量差分标准差因子"""
    
    @property
    def name(self):
        return "diff_std_factor"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, **kwargs) -> pd.Series:
        """计算成交量差分标准差"""
        df = minute_data.copy()
        df = df.sort_values('Time')
        
        # 计算volume的差分
        diff_i = df['Volume'].diff()
        
        # 计算日均成交量
        df['date'] = pd.to_datetime(df['Time']).dt.date
        daily_volume_mean = df.groupby('date')['Volume'].transform('mean')
        
        # 避免除零
        diff_abs = diff_i.abs().replace(0, 1)
        daily_volume_mean = daily_volume_mean.replace(0, 1)
        
        # 计算log比值
        diff_mean_ratio = np.log(diff_abs / daily_volume_mean)
        
        # 计算滚动标准差
        diff_std = diff_mean_ratio.rolling(window=20, min_periods=5).std()
        
        return diff_std.fillna(0)

class VolumeSRFactor(BaseFactor):
    """支撑阻力成交量因子"""

    @property
    def name(self):
        return "volume_sr_factor"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, shares_outstanding: float = 1e9, **kwargs) -> pd.Series:
        """计算支撑阻力成交量因子"""
        df = minute_data.copy()
        df = df.sort_values('Time')
        
        # 计算成交量的滚动标准差
        volume_std = df['Volume'].rolling(window=10, min_periods=5).std()
        
        # 找出分化时刻
        std_mean = volume_std.mean()
        divergent_mask = volume_std > std_mean
        
        if divergent_mask.sum() < 2:
            return pd.Series([0] * len(df), index=df.index)
        
        # 计算分化时刻的价格均值
        divergent_close_mean = df.loc[divergent_mask, 'Close'].mean()
        
        # 计算支撑和阻力成交量
        support_mask = divergent_mask & (df['Close'] < divergent_close_mean)
        resistance_mask = divergent_mask & (df['Close'] > divergent_close_mean)
        
        support_volume = df.loc[support_mask, 'Volume'].sum()
        resistance_volume = df.loc[resistance_mask, 'Volume'].sum()
        
        # 计算因子值
        volume_diff = support_volume - resistance_volume
        factor_value = volume_diff / shares_outstanding

        return pd.Series([factor_value] * len(df), index=df.index)


class ReverseFactor(BaseFactor):
    """日内收益率逆转因子 (Reverse)。"""

    @property
    def name(self):
        return "reverse_factor"

    @property
    def frequency(self):
        return "minute"

    def calculate(self, minute_data: pd.DataFrame, **kwargs) -> pd.Series:
        df = minute_data.copy()
        datetime_series = _get_datetime_series(df)

        if 'date' not in df.columns:
            if datetime_series is not None:
                df['date'] = datetime_series.dt.date
            else:
                df['date'] = pd.NaT

        group_keys = _minute_group_keys(df)
        df['minute_return'] = df.groupby(group_keys)['Close'].pct_change()
        trading_mask = _regular_trading_minutes_mask(df, datetime_series)

        result = pd.Series(np.nan, index=df.index, dtype=float)

        for _, group in df.groupby(group_keys):
            group_mask = trading_mask.loc[group.index]
            selected = group.loc[group_mask]
            returns = selected['minute_return'].dropna()

            if len(returns) == 0:
                value = np.nan
            else:
                value = -returns.mean()

            result.loc[group.index] = value

        return result


class ReverseImpactPositiveFactor(BaseFactor):
    """高成交量下的正向动量逆转因子 (Reverse_Imp_pos)。"""

    @property
    def name(self):
        return "reverse_impact_positive"

    @property
    def frequency(self):
        return "minute"

    def calculate(self, minute_data: pd.DataFrame, **kwargs) -> pd.Series:
        df = minute_data.copy()
        datetime_series = _get_datetime_series(df)

        if 'date' not in df.columns:
            if datetime_series is not None:
                df['date'] = datetime_series.dt.date
            else:
                df['date'] = pd.NaT

        group_keys = _minute_group_keys(df)
        df['minute_return'] = df.groupby(group_keys)['Close'].pct_change()
        if 'Volume' in df.columns:
            df['Volume'] = df['Volume'].fillna(0)
        else:
            df['Volume'] = 0
        trading_mask = _regular_trading_minutes_mask(df, datetime_series)

        result = pd.Series(np.nan, index=df.index, dtype=float)

        for _, group in df.groupby(group_keys):
            group_mask = trading_mask.loc[group.index]
            selected = group.loc[group_mask]

            if selected.empty:
                result.loc[group.index] = np.nan
                continue

            volumes = selected['Volume']
            vol_mean = volumes.mean()
            vol_std = volumes.std(ddof=0)
            if np.isnan(vol_std):
                vol_std = 0.0
            vol_up = vol_mean + vol_std

            cond = (selected['minute_return'] > 0) & (selected['Volume'] > vol_up)
            cond &= selected['minute_return'].notna()

            if cond.sum() == 0:
                value = np.nan
            else:
                value = selected.loc[cond, 'minute_return'].mean()

            result.loc[group.index] = value

        return result


class ReverseImpactNegativeFactor(BaseFactor):
    """低成交量下的负向动量逆转因子 (Reverse_Imp_neg)。"""

    @property
    def name(self):
        return "reverse_impact_negative"

    @property
    def frequency(self):
        return "minute"

    def calculate(self, minute_data: pd.DataFrame, **kwargs) -> pd.Series:
        df = minute_data.copy()
        datetime_series = _get_datetime_series(df)

        if 'date' not in df.columns:
            if datetime_series is not None:
                df['date'] = datetime_series.dt.date
            else:
                df['date'] = pd.NaT

        group_keys = _minute_group_keys(df)
        df['minute_return'] = df.groupby(group_keys)['Close'].pct_change()
        if 'Volume' in df.columns:
            df['Volume'] = df['Volume'].fillna(0)
        else:
            df['Volume'] = 0
        trading_mask = _regular_trading_minutes_mask(df, datetime_series)

        result = pd.Series(np.nan, index=df.index, dtype=float)

        for _, group in df.groupby(group_keys):
            group_mask = trading_mask.loc[group.index]
            selected = group.loc[group_mask]

            if selected.empty:
                result.loc[group.index] = np.nan
                continue

            volumes = selected['Volume']
            vol_mean = volumes.mean()
            vol_std = volumes.std(ddof=0)
            if np.isnan(vol_std):
                vol_std = 0.0
            vol_low = max(vol_mean - vol_std, 0)

            cond = (selected['minute_return'] < 0) & (selected['Volume'] < vol_low)
            cond &= selected['minute_return'].notna()

            if cond.sum() == 0:
                value = np.nan
            else:
                value = selected.loc[cond, 'minute_return'].mean()

            result.loc[group.index] = value

        return result


class ResiliencyFactor(BaseFactor):
    """价格强性因子"""

    @property
    def name(self):
        return "resiliency_factor"

    @property
    def frequency(self):
        return "minute"

    def calculate(self, minute_data: pd.DataFrame, shares_outstanding: float = 1e9, **kwargs) -> pd.Series:
        """计算价格强性因子"""
        df = minute_data.copy()

        # 计算turnover
        turnover = df['Volume'] / shares_outstanding
        turnover = turnover.replace(0, 1e-10)

        # 计算价格强性
        resiliency = (df['High'] - df['Low']) / turnover

        # 处理异常值
        mean_val = resiliency.mean()
        std_val = resiliency.std()
        if not np.isnan(std_val) and std_val > 0:
            resiliency = resiliency.clip(
                lower=mean_val - 3*std_val,
                upper=mean_val + 3*std_val
            )

        return resiliency.fillna(0)


class SmallOrderMisalignmentFactor(BaseFactor):
    """小单错位因子"""

    @property
    def name(self) -> str:
        return "small_order_misalignment"

    @property
    def frequency(self) -> str:
        return "minute"

    @property
    def data_type(self) -> str:
        return "orderflow"

    def calculate(
        self,
        minute_data: pd.DataFrame,
        order_flow: Optional[pd.DataFrame] = None,
        min_small_trades: int = 3,
        smoothing_window: int = 5,
        **kwargs,
    ) -> pd.Series:
        """基于订单流构造小单错位因子。"""

        if minute_data.empty:
            return pd.Series(dtype=float)

        df = minute_data.copy()

        if 'Time' not in df.columns or 'Close' not in df.columns:
            return pd.Series(0.0, index=df.index)

        df['Time'] = pd.to_datetime(df['Time'])

        if order_flow is None or order_flow.empty:
            return pd.Series(0.0, index=df.index)

        flow = order_flow.copy()
        if 'Time' in flow.columns:
            flow['Time'] = pd.to_datetime(flow['Time'])

        required_cols = {
            'small_buy_volume', 'small_sell_volume', 'total_volume',
            'small_trade_count', 'total_trade_count'
        }
        missing_cols = required_cols.difference(flow.columns)

        if missing_cols:
            return pd.Series(0.0, index=df.index)

        merged = pd.merge(df[['Time', 'Close']], flow, on='Time', how='left')

        for col in required_cols:
            merged[col] = merged[col].fillna(0.0)

        small_volume = merged['small_buy_volume'] + merged['small_sell_volume']
        total_volume = merged['total_volume'].replace(0, np.nan)
        price_change = merged['Close'].pct_change().fillna(0.0)

        imbalance = (merged['small_buy_volume'] - merged['small_sell_volume'])
        imbalance = imbalance.replace(0, 0.0)
        imbalance = imbalance / small_volume.replace(0, np.nan)
        imbalance = imbalance.fillna(0.0)

        participation = (small_volume / total_volume).fillna(0.0)

        direction = np.sign(price_change)
        misalignment_raw = -imbalance * direction

        valid_mask = (
            (merged['small_trade_count'] >= min_small_trades) &
            (merged['total_trade_count'] > 0) &
            (total_volume.notna())
        )

        misalignment = misalignment_raw.where(valid_mask, 0.0) * participation

        if smoothing_window and smoothing_window > 1:
            misalignment = misalignment.rolling(
                window=smoothing_window,
                min_periods=1
            ).mean()

        result = pd.Series(misalignment.values, index=df.index)
        return result.fillna(0.0)

class MFIRangeReversalFactor(BaseFactor):
    """MFI日内振幅反转因子"""
    
    @property
    def name(self):
        return "mfi_range_reversal"
    
    @property
    def frequency(self):
        return "daily"  # 改为daily
    
    def calculate(self, daily_data: pd.DataFrame, period: int = 238, **kwargs) -> pd.DataFrame:
        """
        从日频数据中读取分钟数据计算MFI Range
        
        注意: daily_data这里实际是包含Time列的分钟聚合后的日频数据
        如果需要访问原始分钟数据,需要从kwargs传入
        """
        df = daily_data.copy()
        
        # 按Symbol分组处理
        results = []
        
        for symbol in df['Symbol'].unique():
            symbol_data = df[df['Symbol'] == symbol].copy()
            
            # 按日期分组计算
            symbol_mfi = []
            for date in symbol_data['date'].unique():
                date_data = symbol_data[symbol_data['date'] == date].copy()
                
                if len(date_data) < 50:  # 至少需要一定数量的分钟数据
                    symbol_mfi.append({
                        'date': date,
                        'Symbol': symbol,
                        'mfi_range_reversal': 0
                    })
                    continue
                
                # 计算MFI Range
                mfi_range = self._calculate_daily_mfi_range(date_data, period)
                
                symbol_mfi.append({
                    'date': date,
                    'Symbol': symbol,
                    'mfi_range_reversal': mfi_range
                })
            
            results.extend(symbol_mfi)
        
        # 合并结果到原始DataFrame
        mfi_df = pd.DataFrame(results)
        df = df.merge(mfi_df[['date', 'Symbol', 'mfi_range_reversal']], 
                      on=['date', 'Symbol'], how='left')
        
        return df
    
    def _calculate_daily_mfi_range(self, date_data: pd.DataFrame, period: int) -> float:
        """计算单日的MFI Range"""
        df = date_data.copy()
        
        df['tp'] = (df['High'] + df['Low'] + df['Close']) / 3
        df['mf'] = df['tp'] * df['Volume']
        df['tp_prev'] = df['tp'].shift(1)
        df['is_positive'] = df['tp'] > df['tp_prev']
        
        df['pf_contrib'] = df['mf'].where(df['is_positive'], 0)
        df['nf_contrib'] = df['mf'].where(~df['is_positive'], 0)
        
        df['pf'] = df['pf_contrib'].rolling(window=period, min_periods=int(period/2)).sum()
        df['nf'] = df['nf_contrib'].rolling(window=period, min_periods=int(period/2)).sum()
        
        df['nf'] = df['nf'].replace(0, 0.0001)
        df['mr'] = df['pf'] / df['nf']
        df['mfi'] = 100 - (100 / (1 + df['mr']))
        
        # 计算MFI的振幅
        mfi_max = df['mfi'].max()
        mfi_min = df['mfi'].min()
        mfi_range = mfi_max - mfi_min
        
        return mfi_range if not pd.isna(mfi_range) else 0

class RSJFactor(BaseFactor):
    """RSJ因子 - 日内上下行波动率差异（分钟级）"""
    
    @property
    def name(self):
        return "rsj_factor"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, **kwargs) -> pd.Series:
        """
        计算分钟级RSJ因子
        
        逻辑:
        1. 按日期分组处理每天的数据
        2. 对每一分钟,计算从开盘到当前时刻的累积RSJ值
        3. RSJ = (上行波动率 - 下行波动率) / 总波动率
        
        Parameters:
        -----------
        minute_data : pd.DataFrame
            包含 Time, Symbol, Close 列的分钟数据
            
        Returns:
        --------
        pd.Series: 每分钟的RSJ因子值
        """
        df = minute_data.copy()
        
        # 确保有date列
        if 'date' not in df.columns and 'Time' in df.columns:
            df['date'] = pd.to_datetime(df['Time']).dt.date
        
        # 按Time排序
        df = df.sort_values('Time')
        
        result = []
        
        # 按日期分组处理
        for date, day_data in df.groupby('date'):
            day_data = day_data.reset_index(drop=True)
            
            # 计算分钟收益率
            minute_returns = day_data['Close'].pct_change()
            
            rsj_values = []
            
            # 对每一分钟计算到目前为止的RSJ
            for i in range(len(day_data)):
                if i == 0:
                    rsj_values.append(0)
                    continue
                
                # 获取从开盘到当前时刻的收益率
                returns_so_far = minute_returns.iloc[1:i+1]
                
                # 分离上行和下行收益
                up_returns = returns_so_far[returns_so_far > 0]
                down_returns = returns_so_far[returns_so_far < 0]
                
                # 计算已实现波动率
                rv_total = (returns_so_far ** 2).sum()
                rv_up = (up_returns ** 2).sum() if len(up_returns) > 0 else 0
                rv_down = (down_returns ** 2).sum() if len(down_returns) > 0 else 0
                
                # 计算RSJ
                if rv_total > 1e-8:
                    rsj = (rv_up - rv_down) / rv_total
                else:
                    rsj = 0
                
                rsj_values.append(rsj)
            
            # 添加到结果
            day_data['rsj_factor'] = rsj_values
            result.append(day_data)
        
        # 合并所有日期的结果
        if result:
            result_df = pd.concat(result)
            return result_df['rsj_factor'].fillna(0)
        else:
            return pd.Series([0] * len(df), index=df.index)

# 修改ContrarianMomentumCorrFactor的frequency
class ContrarianMomentumCorrFactor(BaseFactor):
    """反向动量相关性因子"""
    
    @property
    def name(self):
        return "contrarian_momentum_corr_factor"
    
    @property
    def frequency(self):
        return "daily"
    
    def calculate(self, daily_data: pd.DataFrame, window: int = 20, **kwargs) -> pd.Series:
        """计算反向动量相关性因子 - 返回Series而不是DataFrame"""
        df = daily_data.copy()
        df = df.sort_values(['Symbol', 'date'])
        
        # 初始化结果Series
        result = pd.Series(index=df.index, dtype=float, name='contrarian_momentum_corr_factor')
        
        for symbol in df['Symbol'].unique():
            symbol_mask = df['Symbol'] == symbol
            symbol_data = df[symbol_mask].copy()
            
            if len(symbol_data) < window:
                result.loc[symbol_mask] = 0
                continue
            
            # 计算短期和长期动量
            symbol_data['short_momentum'] = symbol_data['Close'].pct_change(5)
            symbol_data['long_momentum'] = symbol_data['Close'].pct_change(20)
            
            # 计算滚动相关性
            contrarian_corr = symbol_data['short_momentum'].rolling(
                window=window, min_periods=10
            ).corr(symbol_data['long_momentum'])
            
            # 反转因子 = -1 * 相关性
            result.loc[symbol_mask] = (-1 * contrarian_corr).fillna(0)
        
        return result

class ILLIQFactor(BaseFactor):
    """日内非流动性因子 (Intraday Illiquidity)"""
    
    @property
    def name(self):
        return "illiq_factor"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, d: int = 10, **kwargs) -> pd.Series:
        """
        计算日内非流动性因子
        
        参数:
        - minute_data: 分钟级OHLCV数据
        - d: 滚动平均窗口(交易日数)，默认10天
        
        返回:
        - Series: 每分钟的ILLIQ因子值
        """
        df = minute_data.copy()
        
        # 检查时间列名称
        time_col = 'Time' if 'Time' in df.columns else 'datetime'
        
        # 确保有日期列
        if 'date' not in df.columns:
            df['date'] = pd.to_datetime(df[time_col]).dt.date
        
        # 按Symbol和Time排序
        if 'Symbol' in df.columns:
            df = df.sort_values(['Symbol', time_col])
        else:
            df = df.sort_values(time_col)
        
        # Step 1: 计算每根K线的Shortcut
        df['shortcut'] = 2 * (df['High'] - df['Low']) - abs(df['Close'] - df['Open'])
        
        # Step 2: 计算每根K线的Value权重
        df['value'] = df['Close'] * df['Volume']
        
        # 避免除零
        df['value'] = df['value'].replace(0, 1e-10)
        
        # Step 3: 计算加权Shortcut
        df['weighted_shortcut'] = df['shortcut'] / df['value']
        
        # Step 4: 按日期聚合 - 计算每日的平均加权Shortcut
        daily_illiq = df.groupby('date')['weighted_shortcut'].mean().reset_index()
        daily_illiq.columns = ['date', 'daily_illiq']
        
        # Step 5: 计算d天滚动平均
        daily_illiq = daily_illiq.sort_values('date')
        daily_illiq['illiq_factor'] = daily_illiq['daily_illiq'].rolling(
            window=d, min_periods=max(1, d//2)
        ).mean()
        
        # Step 6: 将日频因子映射回分钟数据
        df = df.merge(daily_illiq[['date', 'illiq_factor']], on='date', how='left')
        
        # 填充缺失值
        result = df['illiq_factor'].fillna(method='ffill').fillna(0)
        
        return pd.Series(result.values, index=minute_data.index)

class VWAPVolumeDivergence(BaseFactor):
    """成交量价背离度因子 (VWAP-Volume Divergence)"""
    
    @property
    def name(self):
        return "vwap_volume_divergence"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, window: int = 240, **kwargs) -> pd.Series:
        """
        计算VWAP与成交量的背离度
        
        原理：
        1. 计算从t-d到t的VWAP时间序列（成交量加权平均价格）
        2. 计算从t-d到t的成交量时间序列
        3. 计算两者的滚动相关系数
        4. 相关系数接近-1表示强背离（价格上涨但成交量下降）
        
        Parameters:
        -----------
        minute_data: 分钟级OHLCV数据
        window: 回溯窗口，默认240分钟（约1个交易日）
        
        Returns:
        --------
        pd.Series: VWAP与成交量的相关系数
        """
        df = minute_data.copy()
        df = df.sort_values('Time')
        
        # 计算VWAP（成交量加权平均价格）
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        
        # 计算滚动窗口内的VWAP
        vwap_numerator = (typical_price * df['Volume']).rolling(
            window=window, 
            min_periods=int(window/2)
        ).sum()
        
        vwap_denominator = df['Volume'].rolling(
            window=window, 
            min_periods=int(window/2)
        ).sum()
        
        # 避免除以零
        vwap_denominator = vwap_denominator.replace(0, np.nan)
        vwap = vwap_numerator / vwap_denominator
        
        # 计算VWAP和成交量的滚动相关系数
        correlation = vwap.rolling(
            window=window, 
            min_periods=int(window/2)
        ).corr(df['Volume'])
        
        # 处理NaN和无穷大
        correlation = correlation.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        return correlation


class VWAPVolumeChangeCorr(BaseFactor):
    """VWAP变化与成交量变化的相关性因子"""
    
    @property
    def name(self):
        return "vwap_volume_change_corr"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, window: int = 120, **kwargs) -> pd.Series:
        """
        计算VWAP变化率与成交量变化率的相关性
        
        原理：
        1. 计算VWAP的变化率
        2. 计算成交量的变化率
        3. 计算两者变化率的滚动相关系数
        4. 捕捉价格动量与成交量动量的背离
        
        Parameters:
        -----------
        minute_data: 分钟级OHLCV数据
        window: 回溯窗口，默认120分钟（约半个交易日）
        
        Returns:
        --------
        pd.Series: VWAP变化率与成交量变化率的相关系数
        """
        df = minute_data.copy()
        df = df.sort_values('Time')
        
        # 计算VWAP
        typical_price = (df['High'] + df['Low'] + df['Close']) / 3
        cumulative_tp_volume = (typical_price * df['Volume']).cumsum()
        cumulative_volume = df['Volume'].cumsum()
        
        # 避免除以零
        cumulative_volume_safe = cumulative_volume.replace(0, np.nan)
        vwap = cumulative_tp_volume / cumulative_volume_safe
        
        # 计算VWAP变化率
        vwap_change = vwap.pct_change()
        
        # 计算成交量变化率
        volume_change = df['Volume'].pct_change()
        
        # 处理无穷大和NaN
        vwap_change = vwap_change.replace([np.inf, -np.inf], np.nan).fillna(0)
        volume_change = volume_change.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # 计算滚动相关系数
        correlation = vwap_change.rolling(
            window=window, 
            min_periods=int(window/3)
        ).corr(volume_change)
        
        # 处理NaN和无穷大
        correlation = correlation.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        return correlation

class AccumulatedSwingIndex(BaseFactor):
    """累积振荡指数 (Accumulated Swing Index, ASI)"""
    
    @property
    def name(self):
        return "accumulated_swing_index"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, window: int = 240, **kwargs) -> pd.Series:
        """
        计算累积振荡指数（ASI）
        
        原理：
        1. 计算每分钟的振荡指数SI（Swing Index）
        2. 在滚动窗口内累积SI值
        3. ASI平滑单日振荡，能反映市场整体动能和潜在反转点
        
        SI计算步骤：
        - A = |HIGH - CLOSE[t-1]|
        - B = |LOW - CLOSE[t-1]|
        - C = |HIGH - LOW[t-1]|
        - D = |CLOSE[t-1] - OPEN[t-1]|
        - E = CLOSE - CLOSE[t-1]
        - F = CLOSE - OPEN
        - G = CLOSE[t-1] - OPEN[t-1]
        - X = E + 0.5F + G (综合价格变化)
        - K = MAX(A, B) (最大波动幅度)
        - R = 加权价格波动范围
        - SI = 16 * X / (R * K)
        
        Parameters:
        -----------
        minute_data: 分钟级OHLCV数据
        window: 累积窗口，默认240分钟（约1个交易日）
        
        Returns:
        --------
        pd.Series: 累积振荡指数
        """
        df = minute_data.copy()
        df = df.sort_values('Time')
        
        # 获取前一期的价格数据
        close_prev = df['Close'].shift(1)
        open_prev = df['Open'].shift(1)
        high_prev = df['High'].shift(1)
        low_prev = df['Low'].shift(1)
        
        # 计算中间变量
        A = np.abs(df['High'] - close_prev)
        B = np.abs(df['Low'] - close_prev)
        C = np.abs(df['High'] - low_prev)
        D = np.abs(close_prev - open_prev)
        E = df['Close'] - close_prev
        F = df['Close'] - df['Open']
        G = close_prev - open_prev
        
        # 计算综合价格变化 X
        X = E + 0.5 * F + G
        
        # 计算最大波动幅度 K
        K = np.maximum(A, B)
        
        # 计算加权价格波动范围 R
        R = np.where(
            (A > B) & (A > C),
            A + 0.5 * B + 0.25 * D,
            np.where(
                (B > A) & (B > C),
                B + 0.5 * A + 0.25 * D,
                C + 0.25 * D
            )
        )
        
        # 避免除以零
        denominator = R * K
        denominator = np.where(denominator == 0, np.nan, denominator)
        
        # 计算振荡指数 SI
        SI = 16 * X / denominator
        
        # 处理无穷大和NaN
        SI = pd.Series(SI, index=df.index)
        SI = SI.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # 计算累积振荡指数 ASI（滚动窗口累加）
        ASI = SI.rolling(window=window, min_periods=int(window/2)).sum()
        
        return ASI.fillna(0)


class SwingIndex(BaseFactor):
    """振荡指数 (Swing Index, SI) - 单期版本"""
    
    @property
    def name(self):
        return "swing_index"
    
    @property
    def frequency(self):
        return "minute"
    
    def calculate(self, minute_data: pd.DataFrame, smooth_window: int = 60, **kwargs) -> pd.Series:
        """
        计算振荡指数（SI）的平滑版本
        
        原理：
        1. 计算每分钟的SI值
        2. 对SI进行滚动平均平滑
        3. 捕捉短期价格振荡方向和强度
        
        Parameters:
        -----------
        minute_data: 分钟级OHLCV数据
        smooth_window: 平滑窗口，默认60分钟
        
        Returns:
        --------
        pd.Series: 平滑后的振荡指数
        """
        df = minute_data.copy()
        df = df.sort_values('Time')
        
        # 获取前一期的价格数据
        close_prev = df['Close'].shift(1)
        open_prev = df['Open'].shift(1)
        high_prev = df['High'].shift(1)
        low_prev = df['Low'].shift(1)
        
        # 计算中间变量
        A = np.abs(df['High'] - close_prev)
        B = np.abs(df['Low'] - close_prev)
        C = np.abs(df['High'] - low_prev)
        D = np.abs(close_prev - open_prev)
        E = df['Close'] - close_prev
        F = df['Close'] - df['Open']
        G = close_prev - open_prev
        
        # 计算综合价格变化 X
        X = E + 0.5 * F + G
        
        # 计算最大波动幅度 K
        K = np.maximum(A, B)
        
        # 计算加权价格波动范围 R
        R = np.where(
            (A > B) & (A > C),
            A + 0.5 * B + 0.25 * D,
            np.where(
                (B > A) & (B > C),
                B + 0.5 * A + 0.25 * D,
                C + 0.25 * D
            )
        )
        
        # 避免除以零
        denominator = R * K
        denominator = np.where(denominator == 0, np.nan, denominator)
        
        # 计算振荡指数 SI
        SI = 16 * X / denominator
        
        # 处理无穷大和NaN
        SI = pd.Series(SI, index=df.index)
        SI = SI.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # 对SI进行滚动平均平滑
        SI_smooth = SI.rolling(window=smooth_window, min_periods=int(smooth_window/3)).mean()
        
        return SI_smooth.fillna(0)

class AttentionSpilloverFactor(BaseFactor):
    """注意力溢出因子"""
    
    @property
    def name(self):
        return "attention_spillover"
    
    @property
    def frequency(self):
        return "daily"
    
    def calculate(self, daily_data: pd.DataFrame, lookback_days: int = 21, **kwargs) -> pd.DataFrame:
        """计算注意力溢出因子"""
        df = daily_data.copy()
        df = df.sort_values(['Symbol', 'date'])
        
        # 初始化结果列
        df['attention_spillover'] = 0.0
        
        # 获取所有日期和股票
        all_dates = sorted(df['date'].unique())
        all_symbols = df['Symbol'].unique()
        
        # 计算日收益率
        df['return'] = df.groupby('Symbol')['Close'].pct_change()
        
        # 为每个日期计算注意力溢出
        for i, current_date in enumerate(all_dates):
            if i < lookback_days:
                continue  # 需要足够的历史数据
            
            # 获取过去lookback_days的数据
            past_dates = all_dates[i-lookback_days:i]
            past_data = df[df['date'].isin(past_dates)].copy()
            
            if len(past_data) == 0:
                continue
            
            # 计算注意力代理指标（异常收益率的方差）
            attention_proxy = self._calculate_attention_proxy(past_data, past_dates)
            
            if attention_proxy.empty:
                continue
            
            # 获取市值数据进行分组（简化版，使用交易量作为代理）
            current_date_data = df[df['date'] == current_date].copy()
            if len(current_date_data) < 3:
                continue
            
            # 按成交量分组（大30%、中40%、小30%）
            volume_groups = self._create_volume_groups(current_date_data)
            
            # 计算注意力溢出
            spillover_values = self._calculate_spillover(
                attention_proxy, volume_groups, current_date_data
            )
            
            # 更新结果
            for symbol, spillover in spillover_values.items():
                mask = (df['date'] == current_date) & (df['Symbol'] == symbol)
                df.loc[mask, 'attention_spillover'] = spillover
        
        return df
    
    def _calculate_attention_proxy(self, past_data: pd.DataFrame, past_dates: List) -> pd.Series:
        """计算注意力代理指标"""
        attention_values = {}
        
        for date in past_dates:
            date_data = past_data[past_data['date'] == date]
            if len(date_data) < 2:
                continue
            
            # 计算截面均值收益率
            cross_section_mean = date_data['return'].mean()
            
            # 计算异常收益率
            date_data['abnormal_return'] = date_data['return'] - cross_section_mean
            
            # 计算每只股票的注意力代理（异常收益率的平方）
            for _, row in date_data.iterrows():
                symbol = row['Symbol']
                if symbol not in attention_values:
                    attention_values[symbol] = []
                attention_values[symbol].append(row['abnormal_return'] ** 2)
        
        # 计算每只股票的平均注意力
        avg_attention = {}
        for symbol, values in attention_values.items():
            if values:
                avg_attention[symbol] = np.mean(values)
        
        return pd.Series(avg_attention)
    
    def _create_volume_groups(self, current_date_data: pd.DataFrame) -> Dict[str, List[str]]:
        """根据成交量创建分组"""
        sorted_data = current_date_data.sort_values('Volume')
        n = len(sorted_data)
        
        small_cap_symbols = sorted_data.iloc[:int(n*0.3)]['Symbol'].tolist()
        mid_cap_symbols = sorted_data.iloc[int(n*0.3):int(n*0.7)]['Symbol'].tolist()
        large_cap_symbols = sorted_data.iloc[int(n*0.7):]['Symbol'].tolist()
        
        return {
            'small': small_cap_symbols,
            'mid': mid_cap_symbols,
            'large': large_cap_symbols
        }
    
    def _calculate_spillover(self, attention_proxy: pd.Series, 
                           volume_groups: Dict[str, List[str]], 
                           current_date_data: pd.DataFrame) -> Dict[str, float]:
        """计算注意力溢出值"""
        spillover_values = {}
        
        for _, row in current_date_data.iterrows():
            symbol = row['Symbol']
            
            if symbol not in attention_proxy.index:
                spillover_values[symbol] = 0.0
                continue
            
            # 确定股票所在组
            if symbol in volume_groups['small']:
                group_symbols = volume_groups['small']
            elif symbol in volume_groups['mid']:
                group_symbols = volume_groups['mid']
            else:
                group_symbols = volume_groups['large']
            
            # 计算同组其他股票的平均注意力
            other_symbols = [s for s in group_symbols if s != symbol and s in attention_proxy.index]
            
            if len(other_symbols) > 0:
                group_mean_attention = attention_proxy[other_symbols].mean()
                individual_attention = attention_proxy[symbol]
                
                # 注意力溢出 = 同组平均注意力 - 个股注意力
                spillover_values[symbol] = group_mean_attention - individual_attention
            else:
                spillover_values[symbol] = 0.0
        
        return spillover_values

# ================== 因子管理器 ==================

class FactorLibrary:
    """因子库管理器"""

    def __init__(self):
        self.factors = {}
        self.factors_by_frequency: Dict[str, Dict[str, Dict[str, BaseFactor]]] = {
            "minute": {},
            "daily": {}
        }
        self._register_all_factors()
    
    def _register_all_factors(self):
        """注册所有因子"""
        # 日频因子
        self.register_factor(ChipDistributionFactors())
        self.register_factor(ASRFactors())
        self.register_factor(CSAdjustedMomentum())
        self.register_factor(ContrarianMomentumCorrFactor())
        self.register_factor(AttentionSpilloverFactor())
        
        # 分钟级因子
        self.register_factor(DPPCorrFactor())
        self.register_factor(TrendFollowingIntensity())
        self.register_factor(DiffStdFactor())
        self.register_factor(VolumeSRFactor())
        self.register_factor(ResiliencyFactor())
        self.register_factor(SmallOrderMisalignmentFactor())
        self.register_factor(VWAPVolumeDivergence())
        self.register_factor(VWAPVolumeChangeCorr())
        self.register_factor(AccumulatedSwingIndex())          # ASI累积版本
        self.register_factor(SwingIndex())
        self.register_factor(ILLIQFactor())
        # self.register_factor(MFIRangeReversalFactor())
        # self.register_factor(RSJFactor())
    
    def register_factor(self, factor: BaseFactor):
        """注册新因子"""
        self.factors[factor.name] = factor

        freq = factor.frequency
        factor_type = getattr(factor, "data_type", "price")
        freq_dict = self.factors_by_frequency.setdefault(freq, {})
        type_dict = freq_dict.setdefault(factor_type, {})
        type_dict[factor.name] = factor

    def get_factor(self, name: str) -> BaseFactor:
        """获取因子"""
        return self.factors.get(name)

    def get_all_factor_names(self) -> List[str]:
        """获取所有因子名称"""
        return list(self.factors.keys())

    def get_minute_factors(self, factor_type: Optional[str] = None) -> List[str]:
        """获取分钟级因子，可按数据类型过滤"""
        freq_dict = self.factors_by_frequency.get("minute", {})

        if factor_type:
            return list(freq_dict.get(factor_type, {}).keys())

        names: List[str] = []
        for type_dict in freq_dict.values():
            names.extend(type_dict.keys())
        return names

    def get_daily_factors(self, factor_type: Optional[str] = None) -> List[str]:
        """获取日频因子，可按数据类型过滤"""
        freq_dict = self.factors_by_frequency.get("daily", {})

        if factor_type:
            return list(freq_dict.get(factor_type, {}).keys())

        names: List[str] = []
        for type_dict in freq_dict.values():
            names.extend(type_dict.keys())
        return names

    def get_minute_factor_types(self) -> List[str]:
        """获取分钟级因子支持的数据类型列表"""
        return list(self.factors_by_frequency.get("minute", {}).keys())

    def get_daily_factor_types(self) -> List[str]:
        """获取日频因子支持的数据类型列表"""
        return list(self.factors_by_frequency.get("daily", {}).keys())

    def calculate_minute_factors(
        self,
        minute_data: pd.DataFrame,
        order_flow: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> pd.DataFrame:
        """计算所有分钟级因子"""
        result = minute_data.copy()

        for factor_name in self.get_minute_factors():
            factor = self.get_factor(factor_name)
            try:
                factor_kwargs = dict(kwargs)
                if getattr(factor, "data_type", "price") == "orderflow":
                    factor_kwargs["order_flow"] = order_flow

                result[factor_name] = factor.calculate(minute_data, **factor_kwargs)
            except Exception as e:
                print(f"Error calculating {factor_name}: {str(e)}")
                result[factor_name] = 0

        return result
    
    def calculate_daily_factors(self, daily_data: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """计算所有日频因子"""
        result = daily_data.copy()
        
        for factor_name in self.get_daily_factors():
            factor = self.get_factor(factor_name)
            try:
                # 确保 result 始终是 DataFrame
                if not isinstance(result, pd.DataFrame):
                    print(f"Warning: result is not DataFrame before calculating {factor_name}")
                    continue
                    
                if factor_name in ['chip_distribution', 'asr_factors', 'cs_adjusted_momentum', 
                                'contrarian_momentum_corr_factor', 'attention_spillover']:
                    # 这些因子返回DataFrame，直接更新result
                    temp_result = factor.calculate(result, **kwargs)
                    if isinstance(temp_result, pd.DataFrame):
                        result = temp_result
                    else:
                        print(f"Warning: {factor_name} returned non-DataFrame result")
                else:
                    # 其他因子返回Series，可以直接赋值
                    factor_result = factor.calculate(result, **kwargs)
                    if isinstance(factor_result, pd.Series):
                        result[factor_name] = factor_result
                    else:
                        print(f"Warning: {factor_name} returned non-Series result")
            except Exception as e:
                print(f"Error calculating {factor_name}: {str(e)}")
                # 如果计算失败，创建一个零值列
                result[factor_name] = 0
        
        return result