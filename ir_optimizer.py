# region imports
from AlgorithmImports import *
# endregion

# ir_optimizer.py - 修复版
import pandas as pd
import numpy as np
from sklearn.covariance import LedoitWolf
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

class IROptimizer:
    """
    基于最大化IR的因子权重优化器
    支持Ledoit-Wolf协方差矩阵压缩
    """
    
    def __init__(self, use_ledoit_wolf=True, regularization=0.01):
        self.use_ledoit_wolf = use_ledoit_wolf
        self.regularization = regularization
        self.optimal_weights = None
        self.selected_factors = None
        
    def clean_data(self, data):
        """清洗数据，处理无穷大和NaN值"""
        if isinstance(data, pd.DataFrame):
            # 替换无穷大为NaN
            data = data.replace([np.inf, -np.inf], np.nan)
            # 填充NaN为0
            data = data.fillna(0)
        elif isinstance(data, np.ndarray):
            # 处理numpy数组
            data = np.where(np.isfinite(data), data, 0)
        return data
    
    def calculate_factor_ir(self, factor_returns, benchmark_returns=None):
        """计算单个因子或组合的IR"""
        # 清洗数据
        factor_returns = self.clean_data(factor_returns)
        
        if benchmark_returns is not None:
            benchmark_returns = self.clean_data(benchmark_returns)
            active_returns = factor_returns - benchmark_returns
        else:
            active_returns = factor_returns
            
        if len(active_returns) < 2:
            return 0
            
        # 过滤掉全为0的数据
        if isinstance(active_returns, pd.Series):
            active_returns = active_returns[active_returns != 0]
        else:
            active_returns = active_returns[active_returns != 0]
            
        if len(active_returns) < 2:
            return 0
            
        mean_return = np.mean(active_returns)
        std_return = np.std(active_returns)
        
        if std_return < 1e-8:  # 避免除零
            return 0
            
        # IR = mean / std * sqrt(252) for daily data
        ir = mean_return / std_return * np.sqrt(252)
        
        # 限制IR在合理范围内
        ir = np.clip(ir, -10, 10)
        
        return ir
    
    def estimate_covariance_matrix(self, factor_returns_matrix):
        """估计因子收益率的协方差矩阵"""
        # 清洗数据
        factor_returns_matrix = self.clean_data(factor_returns_matrix)
        
        # 确保是numpy数组
        if isinstance(factor_returns_matrix, pd.DataFrame):
            factor_returns_matrix = factor_returns_matrix.values
        
        # 检查数据有效性
        if factor_returns_matrix.shape[0] < 2:
            # 数据太少，返回单位矩阵
            n_features = factor_returns_matrix.shape[1]
            return np.eye(n_features)
        
        # 移除全为零的列
        col_std = np.std(factor_returns_matrix, axis=0)
        valid_cols = col_std > 1e-10
        
        if not any(valid_cols):
            # 所有列都是常数，返回单位矩阵
            n_features = factor_returns_matrix.shape[1]
            return np.eye(n_features)
        
        # 只保留有效列
        valid_matrix = factor_returns_matrix[:, valid_cols]
        
        try:
            if self.use_ledoit_wolf and valid_matrix.shape[0] > 1:
                # 使用Ledoit-Wolf压缩估计
                lw = LedoitWolf()
                cov_matrix_valid, shrinkage = lw.fit(valid_matrix).covariance_, lw.shrinkage_
                self.shrinkage_parameter = shrinkage
                
                # 恢复完整矩阵
                n_features = factor_returns_matrix.shape[1]
                cov_matrix = np.eye(n_features) * 1e-6  # 初始化为小的对角矩阵
                
                # 填充有效部分
                valid_indices = np.where(valid_cols)[0]
                for i, idx_i in enumerate(valid_indices):
                    for j, idx_j in enumerate(valid_indices):
                        cov_matrix[idx_i, idx_j] = cov_matrix_valid[i, j]
                
                return cov_matrix
            else:
                # 使用样本协方差矩阵
                return np.cov(factor_returns_matrix.T)
        except Exception as e:
            # 如果出错，返回对角矩阵
            print(f"协方差矩阵计算失败: {e}")
            n_features = factor_returns_matrix.shape[1]
            return np.eye(n_features)
    
    def optimize_weights_max_ir(self, factor_returns_df, factor_ics=None):
        """通过最大化IR来优化因子权重"""
        # 清洗输入数据
        factor_returns_df = self.clean_data(factor_returns_df)
        
        factors = factor_returns_df.columns.tolist()
        n_factors = len(factors)
        
        if n_factors == 0:
            return {}
        
        # 如果只有一个因子，直接返回权重1
        if n_factors == 1:
            return {factors[0]: 1.0}
        
        # 转换为numpy数组
        returns_matrix = factor_returns_df.values
        
        # 再次清洗
        returns_matrix = np.nan_to_num(returns_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 计算期望收益率和协方差矩阵
        mean_returns = np.mean(returns_matrix, axis=0)
        
        # 检查是否所有收益率都是0
        if np.all(np.abs(mean_returns) < 1e-10):
            # 返回等权重
            return {f: 1/n_factors for f in factors}
        
        cov_matrix = self.estimate_covariance_matrix(returns_matrix)
        
        # 添加正则化项防止矩阵奇异
        cov_matrix = cov_matrix + self.regularization * np.eye(n_factors)
        
        # 定义目标函数：负IR（因为scipy minimize是最小化）
        def negative_ir(weights):
            portfolio_return = np.dot(weights, mean_returns)
            portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
            
            if portfolio_variance <= 1e-10:
                return 1e6  # 返回大的惩罚值
                
            portfolio_std = np.sqrt(portfolio_variance)
            ir = portfolio_return / portfolio_std
            
            # 检查IR是否有效
            if not np.isfinite(ir):
                return 1e6
            
            # 添加L2正则化惩罚集中度
            l2_penalty = self.regularization * np.sum(weights ** 2)
            
            return -ir + l2_penalty
        
        # 约束条件
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},  # 权重和为1
        ]
        
        # 边界条件：每个权重在[0, 1]之间（做多约束）
        bounds = [(0, 1) for _ in range(n_factors)]
        
        # 初始权重
        if factor_ics:
            ic_values = np.array([abs(factor_ics.get(f, 0)) for f in factors])
            ic_values = np.nan_to_num(ic_values, nan=0.0, posinf=0.0, neginf=0.0)
            
            if ic_values.sum() > 0:
                initial_weights = ic_values / ic_values.sum()
            else:
                initial_weights = np.ones(n_factors) / n_factors
        else:
            initial_weights = np.ones(n_factors) / n_factors
        
        # 优化
        try:
            result = minimize(
                negative_ir,
                initial_weights,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 1000, 'ftol': 1e-9}
            )
            
            if result.success:
                self.optimal_weights = dict(zip(factors, result.x))
                
                # 过滤掉权重过小的因子
                min_weight_threshold = 0.01
                self.optimal_weights = {
                    k: v for k, v in self.optimal_weights.items() 
                    if v >= min_weight_threshold
                }
                
                # 重新归一化
                total_weight = sum(self.optimal_weights.values())
                if total_weight > 0:
                    self.optimal_weights = {
                        k: v/total_weight for k, v in self.optimal_weights.items()
                    }
                else:
                    # 如果所有权重都太小，返回等权重
                    self.optimal_weights = {f: 1/n_factors for f in factors}
                
                return self.optimal_weights
            else:
                # 如果优化失败，返回等权重
                print(f"优化失败: {result.message}")
                return {f: 1/n_factors for f in factors}
                
        except Exception as e:
            print(f"优化过程出错: {e}")
            # 返回等权重作为后备方案
            return {f: 1/n_factors for f in factors}
    
    def select_factors_by_ir_contribution(self, factor_returns_df, max_factors=7):
        """基于IR贡献度选择因子"""
        # 清洗数据
        factor_returns_df = self.clean_data(factor_returns_df)
        
        n_factors = len(factor_returns_df.columns)
        
        if n_factors <= max_factors:
            # 如果因子数量不超过最大值，全部使用
            weights = self.optimize_weights_max_ir(factor_returns_df)
            return list(weights.keys()), weights
        
        # 计算每个因子的单独IR
        factor_irs = {}
        for factor in factor_returns_df.columns:
            ir = self.calculate_factor_ir(factor_returns_df[factor])
            factor_irs[factor] = abs(ir)  # 使用绝对值
        
        # 按IR排序选择前max_factors个
        sorted_factors = sorted(factor_irs.items(), key=lambda x: x[1], reverse=True)
        selected_factors = [f[0] for f in sorted_factors[:max_factors]]
        
        # 对选中的因子优化权重
        selected_returns = factor_returns_df[selected_factors]
        weights = self.optimize_weights_max_ir(selected_returns, factor_irs)
        
        self.selected_factors = selected_factors
        
        return selected_factors, weights