# region imports
from AlgorithmImports import *
# endregion

# factor_calculations.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from factor_library import FactorLibrary
import warnings
warnings.filterwarnings('ignore')

class FactorCalculator:
    """因子计算器 - 集成因子库版本"""
    
    def __init__(self, shares_outstanding_dict=None):
        self.shares_outstanding_dict = shares_outstanding_dict or {}
        self.factor_library = FactorLibrary()
        
    def calculate_all_minute_factors(
        self,
        minute_data: pd.DataFrame,
        symbol: str = None,
        order_flow: pd.DataFrame = None
    ) -> pd.DataFrame:
        """计算所有分钟级因子"""
        # 获取流通股本
        shares_outstanding = self.shares_outstanding_dict.get(symbol, 1e9)

        # 使用因子库计算所有分钟级因子
        result = self.factor_library.calculate_minute_factors(
            minute_data,
            shares_outstanding=shares_outstanding,
            d=10,  # ILLIQ的滚动窗口参数
            order_flow=order_flow
        )
        
        # 添加其他特殊因子（孤雁、随波逐流等）
        result['LoneGoose'] = self.calculate_lone_goose_factor(minute_data)
        result['drift_factor'] = 0  # 这个需要日级计算
        
        return result
    # factor_calculations.py 在 FactorCalculator 类中添加

    def calculate_daily_only_factors(self, daily_data):
        """
        只计算基于日线OHLCV的因子（不依赖分钟数据）
        用于实盘初始化时的历史数据处理
        
        Input: DataFrame with columns: date, Symbol, Open, High, Low, Close, Volume
        Output: DataFrame with daily factors added
        """
        df = daily_data.copy()
        
        # 按股票分组计算
        result_dfs = []
        
        for symbol in df['Symbol'].unique():
            symbol_df = df[df['Symbol'] == symbol].copy()
            symbol_df = symbol_df.sort_values('date').reset_index(drop=True)
            
            # 计算基础日频因子（通过 FactorLibrary）
            try:
                # 使用因子库计算日频因子
                symbol_df = self.factor_library.calculate_daily_factors(symbol_df)
            except Exception as e:
                print(f"计算{symbol}因子失败: {str(e)}")
                # 如果失败，填充默认值
                for col in ['chip_dist1', 'chip_dist2', 'chip_dist3', 'chip_dist4', 'chip_dist5', 'chip_dist6',
                        'asr_t', 'asr_upper_t', 'asr_lower_t', 'asr_above_t', 'asr_below_t',
                        'cs_adjusted_momentum']:
                    if col not in symbol_df.columns:
                        symbol_df[col] = 0
            
            result_dfs.append(symbol_df)
        
        # 合并所有股票数据
        combined_df = pd.concat(result_dfs, ignore_index=True)
        
        # 确保所有必需的列都存在
        required_columns = [
            'chip_dist1', 'chip_dist2', 'chip_dist3', 'chip_dist4', 'chip_dist5', 'chip_dist6',
            'asr_t', 'asr_upper_t', 'asr_lower_t', 'asr_above_t', 'asr_below_t',
            'cs_adjusted_momentum'
        ]
        
        for col in required_columns:
            if col not in combined_df.columns:
                combined_df[col] = 0
        
        return combined_df
        
    def calculate_all_daily_factors(self, daily_data: pd.DataFrame) -> pd.DataFrame:
        """计算所有日频因子"""
        # 使用因子库计算所有日频因子（现在包括contrarian_momentum_corr_factor）
        result = self.factor_library.calculate_daily_factors(daily_data)
        return result
    
    def calculate_lone_goose_factor(self, df_single_day):
        """计算单日的孤雁出群因子"""
        df = df_single_day.copy()
        
        # 计算分钟收益率
        df = df.sort_values(['Symbol', 'Time'])
        df['minute_return'] = df.groupby('Symbol')['Close'].pct_change()
        df['turnover'] = df['Close'] * df['Volume']
        
        factor_series = pd.Series(index=df.index, dtype=float, data=0.0)
        
        unique_symbols = df['Symbol'].nunique()
        if unique_symbols < 2:
            return factor_series
        
        # 构建收益率矩阵
        returns_pivot = df.pivot(
            index='Time', 
            columns='Symbol', 
            values='minute_return'
        ).dropna(axis=0, how='all')
        
        if len(returns_pivot) == 0:
            return factor_series
        
        # 计算市场分化度
        minute_dispersion = returns_pivot.std(axis=1, skipna=True)
        dispersion_mean = minute_dispersion.mean()
        non_divergent_times = minute_dispersion[minute_dispersion < dispersion_mean].index
        
        if len(non_divergent_times) == 0:
            return factor_series
        
        # 计算不分化时刻的成交额相关性
        turnover_data = df[df['Time'].isin(non_divergent_times)]
        turnover_pivot = turnover_data.pivot(
            index='Time',
            columns='Symbol', 
            values='turnover'
        ).dropna(axis=1, how='all')
        
        if turnover_pivot.shape[1] < 2:
            return factor_series
        
        corr_matrix = turnover_pivot.corr()
        
        # 为每个股票赋值
        for symbol in turnover_pivot.columns:
            if symbol in corr_matrix.columns:
                correlations_with_others = corr_matrix.loc[symbol].drop(symbol)
                mean_abs_correlation = correlations_with_others.abs().mean()
                symbol_indices = df[df['Symbol'] == symbol].index
                factor_series.loc[symbol_indices] = mean_abs_correlation
        
        return factor_series
    
    def calculate_drift_factor_single_day(self, df_single_day, current_date):
        """计算单日的随波逐流因子"""
        df = df_single_day.copy()
        
        factor_dict = {}
        
        for symbol in df['Symbol'].unique():
            symbol_data = df[df['Symbol'] == symbol].copy()
            
            if len(symbol_data) < 30:
                factor_dict[symbol] = 0.0
                continue
            
            turnover = symbol_data['Close'] * symbol_data['Volume']
            
            high_turnover_threshold = turnover.quantile(0.8)
            low_turnover_threshold = turnover.quantile(0.2)
            
            high_mask = turnover >= high_turnover_threshold
            low_mask = turnover <= low_turnover_threshold
            
            if high_mask.sum() >= 5 and low_mask.sum() >= 5:
                high_corr = symbol_data[high_mask]['Close'].corr(symbol_data[high_mask]['Volume'])
                low_corr = symbol_data[low_mask]['Close'].corr(symbol_data[low_mask]['Volume'])
                
                drift_factor = (high_corr - low_corr) if not pd.isna(high_corr - low_corr) else 0.0
            else:
                drift_factor = 0.0
            
            factor_dict[symbol] = drift_factor
        
        return factor_dict