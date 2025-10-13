# region imports
from AlgorithmImports import *
# endregion

# technical_indicators.py
from AlgorithmImports import *
import pandas as pd
import numpy as np
from typing import Union
from scipy import stats

class TechnicalIndicators:
    """技术指标计算模块"""
    
    @staticmethod
    def siegelslopes_ma(price_ser: Union[pd.Series, np.ndarray], method: str = "hierarchical") -> float:
        """Siegel重复中位数回归"""
        n = len(price_ser)
        if n < 3:
            return price_ser[-1] if len(price_ser) > 0 else 0
        
        try:
            res = stats.siegelslopes(price_ser, np.arange(n), method=method)
            return res.intercept + res.slope * (n-1)
        except:
            return price_ser[-1]  # 失败时返回最新价格
    @staticmethod
    def calc_rsi(prices, period=14):
        """计算RSI指标"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    @staticmethod
    def calc_obv(close, volume):
        """
        计算OBV (On Balance Volume)
        
        参数:
            close: 收盘价序列
            volume: 成交量序列
        
        返回:
            OBV序列
        """
        obv = pd.Series(index=close.index, dtype=float)
        obv.iloc[0] = volume.iloc[0]
        
        for i in range(1, len(close)):
            if close.iloc[i] > close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] + volume.iloc[i]
            elif close.iloc[i] < close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] - volume.iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i-1]
        
        return obv
    
    @staticmethod
    def calc_price_obv_divergence(close, volume, lookback=5):
        """
        计算价格-OBV背离信号
        
        参数:
            close: 收盘价序列
            volume: 成交量序列
            lookback: 回溯期
        
        返回:
            divergence_score: 背离得分 (正数=价量同步，负数=背离)
        """
        if len(close) < lookback + 1:
            return 0
        
        obv = TechnicalIndicators.calc_obv(close, volume)
        
        # 计算价格和OBV的变化率
        price_change = (close.iloc[-1] - close.iloc[-lookback]) / close.iloc[-lookback]
        obv_change = (obv.iloc[-1] - obv.iloc[-lookback]) / abs(obv.iloc[-lookback] + 1e-10)
        
        # 价量同步得分：同向则为正，反向则为负
        if price_change > 0 and obv_change > 0:
            # 价涨量涨 - 可靠上涨
            divergence_score = min(price_change, obv_change) * 100
        elif price_change > 0 and obv_change < 0:
            # 价涨量跌 - 背离，反转风险
            divergence_score = price_change * 100 * -1
        elif price_change < 0 and obv_change < 0:
            # 价跌量跌 - 可靠下跌
            divergence_score = max(price_change, obv_change) * 100
        else:
            # 价跌量涨 - 可能触底
            divergence_score = abs(price_change) * 50
        
        return divergence_score
    
    @staticmethod
    def calc_energy_momentum(close, volume, short_period=5, long_period=10):
        """
        计算能量动量指标
        
        参数:
            close: 收盘价序列
            volume: 成交量序列
            short_period: 短期周期
            long_period: 长期周期
        
        返回:
            energy_score: 能量得分
        """
        if len(close) < long_period:
            return 0
        
        obv = TechnicalIndicators.calc_obv(close, volume)
        
        # 短期和长期OBV均线
        obv_short = obv.rolling(window=short_period).mean()
        obv_long = obv.rolling(window=long_period).mean()
        
        if pd.isna(obv_short.iloc[-1]) or pd.isna(obv_long.iloc[-1]):
            return 0
        
        # 能量得分：短期OBV相对长期OBV的强度
        energy_score = (obv_short.iloc[-1] - obv_long.iloc[-1]) / (abs(obv_long.iloc[-1]) + 1e-10)
        
        return energy_score * 100
          
    @staticmethod
    def calc_icu_ma(price: pd.Series, N: int) -> pd.Series:
        """计算ICU均线"""
        if len(price) <= N:
            return pd.Series(index=price.index, data=price.iloc[-1])
        
        return price.rolling(N, min_periods=3).apply(
            TechnicalIndicators.siegelslopes_ma, raw=True
        )
    
    @staticmethod
    def calc_vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> pd.Series:
        """计算日内VWAP"""
        typical_price = (high + low + close) / 3
        cumulative_tp_volume = (typical_price * volume).cumsum()
        cumulative_volume = volume.cumsum()
        
        # 避免除零
        vwap = cumulative_tp_volume / cumulative_volume.where(cumulative_volume > 0, 1)
        return vwap
    # technical_indicators.py - 在文件末尾添加

class EntryTimingSignals:
    """入场时机信号计算"""
    
    @staticmethod
    def calculate_overnight_gap(minute_data: pd.DataFrame) -> pd.DataFrame:
        """
        计算隔夜跳空信息
        
        Parameters:
        -----------
        minute_data: 包含Time, Symbol, open, close列的分钟数据
        
        Returns:
        --------
        DataFrame with gap_type, gap_pct, gap_strength added
        """
        df = minute_data.copy()
        
        if 'date' not in df.columns:
            df['date'] = pd.to_datetime(df['Time']).dt.date
        
        # 获取每日首根K线（开盘价）
        daily_open = df.groupby(['Symbol', 'date']).first().reset_index()
        daily_open = daily_open[['Symbol', 'date', 'Open']].copy()
        daily_open.columns = ['Symbol', 'date', 'today_open']
        
        # 获取每日最后一根K线（收盘价）
        daily_close = df.groupby(['Symbol', 'date']).last().reset_index()
        daily_close = daily_close[['Symbol', 'date', 'Close']].copy()
        daily_close.columns = ['Symbol', 'date', 'today_close']
        
        # 合并
        daily_data = daily_open.merge(daily_close, on=['Symbol', 'date'])
        daily_data = daily_data.sort_values(['Symbol', 'date'])
        
        # 获取前一日收盘价
        daily_data['yesterday_close'] = daily_data.groupby('Symbol')['today_close'].shift(1)
        
        # 计算跳空
        daily_data['gap_pct'] = (
            (daily_data['today_open'] - daily_data['yesterday_close']) / 
            daily_data['yesterday_close']
        )
        
        # 分类跳空类型
        daily_data['gap_type'] = 'FLAT'
        daily_data.loc[daily_data['gap_pct'] > 0.01, 'gap_type'] = 'GAP_UP'
        daily_data.loc[daily_data['gap_pct'] < -0.01, 'gap_type'] = 'GAP_DOWN'
        
        # 跳空强度
        daily_data['gap_strength'] = abs(daily_data['gap_pct'])
        daily_data['gap_strength_level'] = 'WEAK'
        daily_data.loc[
            (daily_data['gap_strength'] > 0.01) & (daily_data['gap_strength'] <= 0.02), 
            'gap_strength_level'
        ] = 'MEDIUM'
        daily_data.loc[
            (daily_data['gap_strength'] > 0.02) & (daily_data['gap_strength'] <= 0.03), 
            'gap_strength_level'
        ] = 'STRONG'
        daily_data.loc[daily_data['gap_strength'] > 0.03, 'gap_strength_level'] = 'EXTREME'
        
        # 合并回分钟数据
        gap_info = daily_data[['Symbol', 'date', 'gap_pct', 'gap_type', 'gap_strength_level']]
        df = df.merge(gap_info, on=['Symbol', 'date'], how='left')
        
        return df
    
    @staticmethod
    def calculate_kline_signals(minute_data: pd.DataFrame) -> pd.DataFrame:
        """
        计算K线信号（包含成交量）
        
        Parameters:
        -----------
        minute_data: 分钟级OHLCV数据
        
        Returns:
        --------
        DataFrame with kline signals added
        """
        df = minute_data.copy()
        df = df.sort_values(['Symbol', 'Time'])
        
        # 基础K线特征
        df['body'] = abs(df['Close'] - df['Open'])
        df['range'] = df['High'] - df['Low']
        df['body_pct'] = df['body'] / (df['range'] + 1e-10)
        df['is_bullish'] = (df['Close'] > df['Open']).astype(int)
        df['is_bearish'] = (df['Close'] < df['Open']).astype(int)
        
        # 成交量特征
        volume_ma20 = df.groupby('Symbol')['Volume'].transform(
            lambda x: x.rolling(window=20, min_periods=5).mean()
        )
        df['volume_ratio'] = df['Volume'] / (volume_ma20 + 1e-10)
        df['volume_surge'] = (df['volume_ratio'] > 1.5).astype(int)
        df['volume_dry'] = (df['volume_ratio'] < 0.7).astype(int)
        
        # 价格动量
        prev_close = df.groupby('Symbol')['Close'].shift(1)
        prev2_close = df.groupby('Symbol')['Close'].shift(2)
        price_change_5min = df.groupby('Symbol')['Close'].pct_change(5)
        
        # ========== 看跌信号 ==========
        
        # 1. 大阴线
        df['big_bearish'] = (
            (df['is_bearish'] == 1) & (df['body_pct'] > 0.6)
        ).astype(int)
        
        # 2. 放量大阴线
        df['big_bearish_volume'] = (
            (df['big_bearish'] == 1) & (df['volume_surge'] == 1)
        ).astype(int)
        
        # 3. 连续下跌
        df['falling'] = (
            (df['Close'] < prev_close) & (prev_close < prev2_close)
        ).fillna(False).astype(int)
        
        # 4. 放量下跌
        df['volume_dump'] = (
            (df['is_bearish'] == 1) & (df['volume_surge'] == 1)
        ).fillna(False).astype(int)
        
        # 5. 快速下跌
        df['sharp_drop'] = (price_change_5min < -0.01).fillna(False).astype(int)
        
        # ========== 看涨信号 ==========
        
        # 1. 大阳线
        df['big_bullish'] = (
            (df['is_bullish'] == 1) & (df['body_pct'] > 0.6)
        ).astype(int)
        
        # 2. 放量大阳线
        df['big_bullish_volume'] = (
            (df['big_bullish'] == 1) & (df['volume_surge'] == 1)
        ).astype(int)
        
        # 3. 连续上涨
        df['rising'] = (
            (df['Close'] > prev_close) & (prev_close > prev2_close)
        ).fillna(False).astype(int)
        
        # 4. 放量上涨
        df['volume_surge_bullish'] = (
            (df['is_bullish'] == 1) & (df['volume_surge'] == 1)
        ).fillna(False).astype(int)
        
        # ========== 综合评分 ==========
        
        df['bearish_score'] = (
            df['big_bearish'] * 2 +
            df['big_bearish_volume'] * 4 +
            df['falling'] * 2 +
            df['volume_dump'] * 3 +
            df['sharp_drop'] * 1
        )
        
        df['bullish_score'] = (
            df['big_bullish'] * 2 +
            df['big_bullish_volume'] * 4 +
            df['rising'] * 2 +
            df['volume_surge_bullish'] * 3
        )
        
        df['net_score'] = df['bullish_score'] - df['bearish_score']
        
        # ========== 入场信号 ==========
        
        # 安全入场：无看跌信号
        df['safe_to_enter'] = (df['bearish_score'] == 0).astype(int)
        
        # 理想入场：无看跌 + 有看涨
        df['ideal_to_enter'] = (
            (df['bearish_score'] == 0) & (df['bullish_score'] >= 3)
        ).astype(int)
        
        return df
    
    @staticmethod
    def get_optimal_entry_signal(minute_data: pd.DataFrame, symbol: str, 
                                  target_date: datetime.date) -> dict:
        """
        获取最优入场信号
        
        根据GAP_UP + STRONG组合的研究结论：
        - 跳空向上 + 强跳空 -> 等待看跌消退
        - 跳空向下 -> 等待理想信号
        - 其他情况 -> 等待安全信号
        
        Parameters:
        -----------
        minute_data: 包含跳空和K线信号的分钟数据
        symbol: 股票代码
        target_date: 目标日期
        
        Returns:
        --------
        dict: {
            'should_wait': bool,  # 是否应该等待
            'entry_price': float or None,  # 建议入场价格
            'entry_time': datetime or None,  # 建议入场时间
            'wait_minutes': float or None,  # 等待分钟数
            'signal_type': str,  # 信号类型
            'gap_info': dict  # 跳空信息
        }
        """
        day_data = minute_data[
            (minute_data['Symbol'] == symbol) &
            (minute_data['date'] == target_date)
        ].copy()
        
        if len(day_data) == 0:
            return {
                'should_wait': False,
                'entry_price': None,
                'entry_time': None,
                'wait_minutes': None,
                'signal_type': 'NO_DATA',
                'gap_info': {}
            }
        
        day_data = day_data.sort_values('Time')
        
        # 获取跳空信息
        gap_type = day_data.iloc[0]['gap_type']
        gap_strength = day_data.iloc[0]['gap_strength_level']
        gap_pct = day_data.iloc[0]['gap_pct']
        
        open_time = day_data.iloc[0]['Time']
        open_price = day_data.iloc[0]['Open']
        
        # ========== 决策逻辑（基于研究结论）==========
        
        # 最优组合：GAP_UP + STRONG -> 等待看跌消退
        if gap_type == 'GAP_UP' and gap_strength in ['STRONG', 'EXTREME']:
            target_bars = day_data[day_data['safe_to_enter'] == 1]
            signal_type = 'GAP_UP_STRONG_SAFE'
        
        # 跳空向下 -> 等待理想信号（需要更强确认）
        elif gap_type == 'GAP_DOWN':
            target_bars = day_data[day_data['ideal_to_enter'] == 1]
            signal_type = 'GAP_DOWN_IDEAL'
        
        # 其他情况 -> 等待安全信号
        else:
            target_bars = day_data[day_data['safe_to_enter'] == 1]
            signal_type = 'DEFAULT_SAFE'
        
        # 检查是否有符合条件的入场时机
        if len(target_bars) > 0:
            entry_bar = target_bars.iloc[0]
            entry_price = entry_bar['Close']
            entry_time = entry_bar['Time']
            wait_minutes = (entry_time - open_time).total_seconds() / 60
            
            return {
                'should_wait': True,
                'entry_price': entry_price,
                'entry_time': entry_time,
                'wait_minutes': wait_minutes,
                'signal_type': signal_type,
                'gap_info': {
                    'gap_type': gap_type,
                    'gap_strength': gap_strength,
                    'gap_pct': gap_pct
                }
            }
        else:
            # 整个交易日都没有符合条件的信号
            # 返回开盘价作为兜底
            return {
                'should_wait': False,
                'entry_price': open_price,
                'entry_time': open_time,
                'wait_minutes': 0,
                'signal_type': f'{signal_type}_FALLBACK',
                'gap_info': {
                    'gap_type': gap_type,
                    'gap_strength': gap_strength,
                    'gap_pct': gap_pct
                }
            }