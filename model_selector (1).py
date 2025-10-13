# region imports
from AlgorithmImports import *
# endregion
# model_selector.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge

class RollingICAnalyzer:
    """滚动IC分析器"""
    
    def __init__(self, forward_days=3):
        self.forward_days = forward_days
        self.rolling_ic_history = {}
    
    def calculate_rolling_ic(self, data, factor_name, end_date, window_days=20):
        """计算单个因子的滚动IC"""
        df = data.copy()
        
        # 确保Time列是datetime类型
        if not pd.api.types.is_datetime64_any_dtype(df['Time']):
            df['Time'] = pd.to_datetime(df['Time'])
        
        df['date'] = df['Time'].dt.date
        df = df.sort_values(['Symbol', 'Time'])
        
        all_dates = sorted(df['date'].unique())
        if end_date not in all_dates:
            return pd.Series(dtype=float)
        
        end_idx = all_dates.index(end_date)
        start_idx = max(0, end_idx - window_days + 1)
        window_dates = all_dates[start_idx:end_idx + 1]
        
        df_window = df[df['date'].isin(window_dates)].copy()
        
        # 计算forward return - 使用每日收盘价
        daily_close = df_window.groupby(['date', 'Symbol'])['Close'].last().reset_index()
        daily_close = daily_close.sort_values(['Symbol', 'date'])
        daily_close['forward_return'] = daily_close.groupby('Symbol')['Close'].transform(
            lambda x: x.shift(-self.forward_days) / x - 1
        )
        
        # 计算每日因子均值
        daily_factor = df_window.groupby(['date', 'Symbol'])[factor_name].mean().reset_index()
        
        # 合并
        daily_data = daily_factor.merge(daily_close[['date', 'Symbol', 'forward_return']], 
                                       on=['date', 'Symbol'])
        
        ic_list = []
        ic_dates = []
        
        for date in daily_data['date'].unique():
            date_data = daily_data[daily_data['date'] == date]
            
            if len(date_data) < 10:
                continue
            
            mask = date_data[factor_name].notna() & date_data['forward_return'].notna()
            if mask.sum() < 10:
                continue
            
            f_clean = date_data.loc[mask, factor_name]
            r_clean = date_data.loc[mask, 'forward_return']
            
            if f_clean.std() == 0 or r_clean.std() == 0:
                continue
            
            ic = f_clean.corr(r_clean)
            
            if not np.isnan(ic):
                ic_list.append(ic)
                ic_dates.append(date)
        
        return pd.Series(ic_list, index=ic_dates) if ic_list else pd.Series(dtype=float)
    
    def select_factors_by_recent_ic(self, data, factor_cols, train_end_date, 
                                   window_days=20, lookback_days=3, 
                                   max_factors=6, min_abs_ic=0.01, 
                                   correlation_threshold=0.7):
        """选择因子"""
        all_factor_ics = {}
        
        # 确保数据包含日期列
        if 'date' not in data.columns:
            data['date'] = pd.to_datetime(data['Time']).dt.date
        
        for factor in factor_cols:
            if factor not in data.columns:
                continue
                
            ic_series = self.calculate_rolling_ic(data, factor, train_end_date, window_days)
            
            mean_ic = np.nan
            if len(ic_series) >= min(lookback_days, len(ic_series)) and not ic_series.empty:
                mean_ic = ic_series.tail(min(lookback_days, len(ic_series))).mean()
            
            all_factor_ics[factor] = mean_ic
        
        # 筛选满足IC阈值的因子
        candidate_factors = {f: ic for f, ic in all_factor_ics.items() 
                           if not pd.isna(ic) and abs(ic) >= min_abs_ic}
        
        sorted_candidates = sorted(candidate_factors.items(), 
                                 key=lambda x: abs(x[1]), reverse=True)
        
        if not sorted_candidates:
            return [], all_factor_ics
        
        # 基于相关性的逐步选择
        selected_factors = []
        
        # 计算日均因子值用于相关性分析
        daily_factors = data.groupby(['date', 'Symbol'])[[f[0] for f in sorted_candidates]].mean().reset_index()
        factor_data = daily_factors.pivot(index='date', columns='Symbol', 
                                         values=[f[0] for f in sorted_candidates])
        
        # 计算因子间相关性
        corr_matrix = pd.DataFrame()
        for factor_name, _ in sorted_candidates:
            factor_values = []
            for date in factor_data.index:
                date_values = []
                for symbol in data['Symbol'].unique():
                    if (factor_name, symbol) in factor_data.columns:
                        value = factor_data.loc[date, (factor_name, symbol)]
                        if not pd.isna(value):
                            date_values.append(value)
                if date_values:
                    factor_values.extend(date_values)
            
            if not factor_values:
                continue
                
            for other_factor, _ in sorted_candidates:
                if other_factor not in corr_matrix.columns:
                    other_values = []
                    for date in factor_data.index:
                        date_values = []
                        for symbol in data['Symbol'].unique():
                            if (other_factor, symbol) in factor_data.columns:
                                value = factor_data.loc[date, (other_factor, symbol)]
                                if not pd.isna(value):
                                    date_values.append(value)
                        if date_values:
                            other_values.extend(date_values)
                    
                    if len(factor_values) == len(other_values) and len(factor_values) > 0:
                        corr = pd.Series(factor_values).corr(pd.Series(other_values))
                        if factor_name not in corr_matrix.index:
                            corr_matrix.loc[factor_name, other_factor] = abs(corr) if not pd.isna(corr) else 0
                        if other_factor not in corr_matrix.index:
                            corr_matrix.loc[other_factor, factor_name] = abs(corr) if not pd.isna(corr) else 0
        
        # 填充对角线
        for factor, _ in sorted_candidates:
            if factor in corr_matrix.index:
                corr_matrix.loc[factor, factor] = 1.0
        
        for factor, ic in sorted_candidates:
            if len(selected_factors) >= max_factors:
                break
            
            if not selected_factors:
                selected_factors.append(factor)
                continue
            
            # 检查与已选因子的相关性
            max_corr_with_selected = 0
            for selected in selected_factors:
                if factor in corr_matrix.index and selected in corr_matrix.columns:
                    max_corr_with_selected = max(max_corr_with_selected, 
                                                corr_matrix.loc[factor, selected])
            
            if max_corr_with_selected < correlation_threshold:
                selected_factors.append(factor)
        
        return selected_factors, all_factor_ics


# model_selector.py 的完整修改版本
from ir_optimizer import IROptimizer  # 新增导入

class AdaptiveTradingModel:
    """自适应交易模型 - IR优化版本"""
    
    def __init__(self, n_stocks=8, rebalance_days=3, train_window=20):
        self.n_stocks = n_stocks
        self.rebalance_days = rebalance_days
        self.train_window = train_window
        self.ic_analyzer = RollingICAnalyzer(forward_days=rebalance_days)
        self.ir_optimizer = IROptimizer(use_ledoit_wolf=True, regularization=0.01)  # 新增
        self.scaler = RobustScaler()
        self.model = Ridge(alpha=1.0, random_state=42)
        
    # model_selector.py - 完整修正版的train_and_predict方法
    # model_selector.py - 在AdaptiveTradingModel类中添加

    def generate_prediction_with_diagnostics(self, data, factor_cols, current_date,
                                            max_factors=7, min_abs_ic=0.05, 
                                            use_ir_optimization=True,
                                            n_stocks=8, train_window=20):
        """
        生成预测并返回诊断信息
        
        Returns:
            dict: {
                'success': bool,
                'message': str,
                'prediction': dict or None,  # train_and_predict的返回结果
                'diagnostics': dict  # 诊断信息
            }
        """
        # 数据验证
        if data.empty:
            return {
                'success': False,
                'message': '因子数据为空',
                'prediction': None,
                'diagnostics': {'data_rows': 0}
            }
        
        # 确保Time列是datetime类型
        if not pd.api.types.is_datetime64_any_dtype(data['Time']):
            data['Time'] = pd.to_datetime(data['Time'])
        
        data['date'] = data['Time'].dt.date
        available_dates = sorted(data['date'].unique())
        
        # 检查历史数据充足性
        if len(available_dates) < train_window:
            return {
                'success': False,
                'message': f'历史数据不足 ({len(available_dates)}/{train_window})',
                'prediction': None,
                'diagnostics': {
                    'available_dates': len(available_dates),
                    'required_dates': train_window
                }
            }
        
        # 准备训练数据
        train_dates = available_dates[-train_window:]
        train_data = data.loc[data['date'].isin(train_dates)]
        
        if len(train_data) < 50:
            return {
                'success': False,
                'message': f'训练数据不足 ({len(train_data)}条)',
                'prediction': None,
                'diagnostics': {
                    'train_data_rows': len(train_data)
                }
            }
        
        # 训练并预测
        try:
            prediction = self.train_and_predict(
                train_data,
                factor_cols,
                train_dates[-1],
                max_factors=max_factors,
                min_abs_ic=min_abs_ic,
                use_ir_optimization=use_ir_optimization,
                n_stocks=n_stocks  # 添加这个参数
            )
            
            if prediction is None:
                return {
                    'success': False,
                    'message': '模型无法生成交易信号',
                    'prediction': None,
                    'diagnostics': {}
                }
            
            # 提取结果
            long_stocks = prediction.get('long_stocks', [])[:n_stocks]
            factors_used = prediction.get('selected_factors', [])
            factor_weights = prediction.get('factor_weights', {})
            optimization_method = prediction.get('optimization_method', 'Unknown')
            
            return {
                'success': True,
                'message': f'预测成功 - 方法: {optimization_method}',
                'prediction': {
                    **prediction,
                    'long_stocks': long_stocks  # 限制到n_stocks
                },
                'diagnostics': {
                    'n_factors_used': len(factors_used),
                    'n_stocks_selected': len(long_stocks),
                    'optimization_method': optimization_method,
                    'train_dates': train_dates,
                    'train_data_rows': len(train_data)
                }
            }
            
        except Exception as e:
            return {
                'success': False,
                'message': f'预测过程出错: {str(e)}',
                'prediction': None,
                'diagnostics': {'error': str(e)}
            }

# model_selector.py - 完整修复版

    def train_and_predict(self, data, factor_cols, current_date, 
                        max_factors=7, min_abs_ic=0.05, use_ir_optimization=True, 
                        n_stocks=None):  # 添加n_stocks参数
        """训练模型并预测 - 支持IR优化和传统Ridge两种模式"""
        
        # 使用传入的n_stocks，如果没有则使用self.n_stocks
        if n_stocks is None:
            n_stocks = self.n_stocks
        
        df = data.copy()
        
        # 确保Time列是datetime类型
        if not pd.api.types.is_datetime64_any_dtype(df['Time']):
            df['Time'] = pd.to_datetime(df['Time'])
        
        df['date'] = df['Time'].dt.date
        all_dates = sorted(df['date'].unique())
        
        try:
            current_idx = all_dates.index(current_date)
        except ValueError:
            return None
        
        train_end_idx = current_idx
        train_start_idx = max(0, train_end_idx - self.train_window + 1)
        train_dates = all_dates[train_start_idx : train_end_idx + 1]
        train_end_date = all_dates[train_end_idx]
        
        # 获取训练数据
        train_data = df[df['date'].isin(train_dates)].copy()
        
        # 选择因子（使用原有的IC分析器）
        selected_factors, all_factor_ics = self.ic_analyzer.select_factors_by_recent_ic(
            train_data, factor_cols, train_end_date, 
            window_days=self.train_window,
            lookback_days=3, 
            max_factors=max_factors, 
            min_abs_ic=min_abs_ic, 
            correlation_threshold=0.7
        )
        
        if len(selected_factors) < 3:
            print(f"因子数量不足: {len(selected_factors)}")
            return None
        
        # 获取预测日数据
        predict_data = df[df['date'] == current_date].copy()
        if predict_data.empty:
            print(f"预测日期无数据: {current_date}")
            return None
        
        # 初始化signals_df为None
        signals_df = None
        factor_weights = {}
        
        if use_ir_optimization:
            # ========== IR优化模式 ==========
            try:
                # 1. 计算因子收益率矩阵
                factor_returns_dict = {}
                
                # 获取收盘价数据用于计算实际收益率
                price_data = train_data.groupby(['date', 'Symbol'])['Close'].last().reset_index()
                price_pivot = price_data.pivot(index='date', columns='Symbol', values='Close')
                stock_returns = price_pivot.pct_change().dropna()
                
                for factor in selected_factors:
                    factor_returns = []
                    
                    # 计算每个因子的日均值
                    factor_daily = train_data.groupby(['date', 'Symbol'])[factor].mean().reset_index()
                    factor_pivot = factor_daily.pivot(index='date', columns='Symbol', values=factor)
                    
                    # 清洗因子数据
                    factor_pivot = factor_pivot.replace([np.inf, -np.inf], np.nan)
                    factor_pivot = factor_pivot.fillna(factor_pivot.mean())
                    
                    # 对于每个日期，构建因子多空组合
                    for date in factor_pivot.index:
                        if date not in stock_returns.index:
                            continue
                        
                        factor_values = factor_pivot.loc[date].dropna()
                        
                        if len(factor_values) < 10:
                            continue
                        
                        # 因子值标准化
                        factor_std = factor_values.std()
                        if factor_std > 1e-8:
                            factor_values_norm = (factor_values - factor_values.mean()) / factor_std
                        else:
                            continue
                        
                        # 选择多空股票
                        sorted_stocks = factor_values_norm.sort_values()
                        n = len(sorted_stocks)
                        n_select = max(1, int(n * 0.3))
                        
                        long_stocks = sorted_stocks.tail(n_select).index
                        short_stocks = sorted_stocks.head(n_select).index
                        
                        # 计算多空收益
                        if date in stock_returns.index:
                            long_returns = stock_returns.loc[date, long_stocks].mean()
                            short_returns = stock_returns.loc[date, short_stocks].mean()
                            
                            # 检查收益率有效性
                            if pd.notna(long_returns) and pd.notna(short_returns):
                                factor_return = long_returns - short_returns
                                # 限制在合理范围
                                factor_return = np.clip(factor_return, -0.5, 0.5)
                                factor_returns.append(factor_return)
                    
                    if len(factor_returns) > 0:
                        factor_returns_dict[factor] = factor_returns
                
                # 2. 构建因子收益率DataFrame并优化权重
                if factor_returns_dict and len(factor_returns_dict) > 0:
                    min_length = min(len(v) for v in factor_returns_dict.values())
                    
                    if min_length > 2:  # 至少需要3个数据点
                        factor_returns_df = pd.DataFrame({
                            factor: values[:min_length] 
                            for factor, values in factor_returns_dict.items()
                        })
                        
                        # 最终清洗
                        factor_returns_df = factor_returns_df.replace([np.inf, -np.inf], np.nan)
                        factor_returns_df = factor_returns_df.fillna(0)
                        
                        # 使用IR优化器获取最优权重
                        factor_weights = self.ir_optimizer.optimize_weights_max_ir(
                            factor_returns_df, 
                            all_factor_ics
                        )
                    else:
                        # 数据不足，使用IC加权
                        factor_weights = self._ic_based_weights(selected_factors, all_factor_ics)
                else:
                    # 无法计算因子收益率，使用IC加权
                    factor_weights = self._ic_based_weights(selected_factors, all_factor_ics)
                
                # 3. 计算预测得分
                predict_daily = predict_data.groupby('Symbol')[selected_factors].mean()
                
                scores = np.zeros(len(predict_daily))
                for factor, weight in factor_weights.items():
                    if factor in predict_daily.columns:
                        factor_values = predict_daily[factor].fillna(0).values
                        # 标准化
                        if factor_values.std() > 1e-8:
                            factor_values = (factor_values - factor_values.mean()) / factor_values.std()
                        scores += weight * factor_values
                
                # 创建信号DataFrame
                signals_df = pd.DataFrame({
                    'Symbol': predict_daily.index,
                    'score': scores
                }).sort_values('score', ascending=False)
                
            except Exception as e:
                print(f"IR优化失败，切换到Ridge模式: {e}")
                use_ir_optimization = False  # 切换到Ridge模式
        
        # 如果IR优化失败或者选择使用Ridge模式
        if not use_ir_optimization or signals_df is None:
            # ========== 传统Ridge回归模式 ==========
            try:
                # 聚合到日频计算forward returns
                daily_data = train_data.groupby(['date', 'Symbol']).agg({
                    'Close': 'last',
                    **{factor: 'mean' for factor in selected_factors}
                }).reset_index()
                
                daily_data = daily_data.sort_values(['Symbol', 'date'])
                daily_data['forward_return'] = daily_data.groupby('Symbol')['Close'].transform(
                    lambda x: x.shift(-self.rebalance_days) / x - 1
                )
                
                train_data_clean = daily_data.dropna(subset=['forward_return'] + selected_factors)
                
                if len(train_data_clean) < 50:
                    print(f"训练数据不足: {len(train_data_clean)}")
                    return None
                
                # 训练Ridge模型
                X_train = train_data_clean[selected_factors]
                y_train = train_data_clean['forward_return']
                
                X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
                X_train_scaled = self.scaler.fit_transform(X_train)
                self.model.fit(X_train_scaled, y_train)
                
                # 预测
                predict_daily = predict_data.groupby('Symbol')[selected_factors].mean()
                
                X_pred = predict_daily.fillna(0)
                X_pred = X_pred.replace([np.inf, -np.inf], np.nan).fillna(0)
                X_pred_scaled = self.scaler.transform(X_pred)
                scores = self.model.predict(X_pred_scaled)
                
                signals_df = pd.DataFrame({
                    'Symbol': predict_daily.index,
                    'score': scores
                }).sort_values('score', ascending=False)
                
                factor_weights = {f: 1/len(selected_factors) for f in selected_factors}  # Ridge模式下返回等权
                
            except Exception as e:
                print(f"Ridge模式也失败: {e}")
                return None
        
        # 最终检查signals_df是否已创建
        if signals_df is None or signals_df.empty:
            print("无法生成交易信号")
            return None
        
        # 使用传入的n_stocks参数（关键修改）
        long_stocks = signals_df.head(n_stocks)['Symbol'].tolist()
        
        return {
            'long_stocks': long_stocks,
            'selected_factors': selected_factors,
            'all_factor_ics': all_factor_ics,
            'factor_weights': factor_weights,
            'signals_df': signals_df,
            'optimization_method': 'IR' if use_ir_optimization else 'Ridge'
        }

    def _ic_based_weights(self, factors, factor_ics):
        """基于IC的简单加权（备用方法）"""
        weights = {}
        
        if not factors:
            return weights
        
        # 获取IC绝对值
        ic_values = []
        for factor in factors:
            ic_val = abs(factor_ics.get(factor, 0)) if factor_ics else 0
            # 清洗IC值
            if np.isfinite(ic_val):
                ic_values.append(ic_val)
            else:
                ic_values.append(0)
        
        ic_sum = sum(ic_values)
        
        if ic_sum > 1e-8:
            for i, factor in enumerate(factors):
                weights[factor] = ic_values[i] / ic_sum
        else:
            # 等权重
            for factor in factors:
                weights[factor] = 1.0 / len(factors)
        
        return weights