# main.py
from AlgorithmImports import *
from factor_calculations import FactorCalculator
from model_selector import AdaptiveTradingModel
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from QuantConnect.Data.Consolidators import TradeBarConsolidator

# main.py - 修改部分

class AdaptiveFactorStrategy(QCAlgorithm):
    
    def Initialize(self):
        """初始化策略"""
        # 设置回测参数
        self.SetStartDate(2025, 1, 25)
        self.SetCash(100000)
        
        # 策略参数
        self.n_stocks = 8
        self.rebalance_days = 2
        self.train_window = 20
        self.lookback_days = 30
        
        # 止损参数
        self.single_stock_stop_loss = -0.03  # 单只股票止损-3%
        self.portfolio_stop_loss = -0.01     # 总仓位止损-1%
        self.holding_stocks_stop_loss = -0.02  # 持仓股票平均止损-2%
        
        # 动态止损参数
        self.profit_threshold_1 = 0.03  # 第一档浮盈阈值3%
        self.profit_threshold_2 = 0.06  # 第二档浮盈阈值6%
        self.stop_loss_move_1 = 0.00    # 第一档止损线：保本
        self.stop_loss_move_2 = 0.03    # 第二档止损线：+3%
        
        # 止损时间限制
        self.stop_loss_start_time = datetime.strptime("10:00", "%H:%M").time()
        
        # 实盘检测
        self.is_live_mode = self.LiveMode
        self.live_initialized = False
        
        # 初始化容器
        self.symbols = []
        self.last_rebalance = None
        self.current_holdings = []
        self.entry_prices = {}  # 记录入场价格 {symbol: price}
        self.dynamic_stop_prices = {}  # 记录动态止损价格 {symbol: stop_price}
        
        # 存储每日预测结果
        self.daily_predictions = {}
        
        # 核心数据存储结构
        self.historical_minute_data = {}
        self.daily_factors = pd.DataFrame()
        self.calculated_dates = set()
        self.today_minute_data = {}
        self.current_processing_date = None
        self.today_order_flow = {}
        self.historical_order_flow = {}
        self.last_trade_price = {}
        self.last_trade_direction = {}
        self.small_order_share_threshold = 200  # 小单阈值（股数）
        self.minute_consolidators = {}
        
        # 股票池
        tickers = ["HOOD", "PLTR", "NVDA", "AAPL", "GOOG", "UNH", "NVO", 'OPEN', 'CCL','ORLY','NXT','EADSY','AGESY','USFD','AGRX','BDRBF','PEP'
           "AVGO", "MSFT", "MA", "NFLX", "KO", "XOM", "JPM", 'COST','VST','VTV','WMT','RTX','NEE','SEZL','LYFT','EMA','IBDRY','NTOIY'
           "RKLB", "AMZN", "META", "TSLA", "CRDO", "AMD","GME",'GLD','BABA','NBIS','TSM','JNJ','PYPL','QURE','SSRM','COPX','WDC']
        
        # 添加股票到universe
        for ticker in tickers:
            try:
                equity = self.AddEquity(ticker, Resolution.Tick)
                symbol = equity.Symbol
                self.symbols.append(symbol)
                self.today_minute_data[symbol] = []
                self.today_order_flow[symbol] = {}
                self.last_trade_price[symbol] = None
                self.last_trade_direction[symbol] = 0

                consolidator = TradeBarConsolidator(timedelta(minutes=1))
                consolidator.DataConsolidated += self._create_minute_bar_handler(symbol)
                self.SubscriptionManager.AddConsolidator(symbol, consolidator)
                self.minute_consolidators[symbol] = consolidator
            except Exception as e:
                self.Debug(f"无法添加股票: {ticker} -> {str(e)}")
                continue

        # 添加SPY作为市场基准
        self.spy = self.AddEquity("SPY", Resolution.Minute).Symbol
        
        # 初始化模型和因子计算器
        self.factor_calculator = FactorCalculator()
        self.trading_model = AdaptiveTradingModel(
            n_stocks=self.n_stocks,
            rebalance_days=self.rebalance_days,
            train_window=self.train_window
        )
        
        # 'chip_dist1', 'chip_dist2', 'chip_dist3', 
        #     'chip_dist4', 'chip_dist5', 'chip_dist6',
        #     'asr_t', 'asr_upper_t', 'asr_lower_t',
        #     'asr_above_t', 'asr_below_t',
        # 定义因子列表
        self.factor_columns = [
            
            'cs_adjusted_momentum', 'contrarian_momentum_corr_factor',
            'dP_P_Corr', 'trend_following_intensity',
            'diff_std_factor', 'volume_sr_factor',
            'resiliency_factor', 'small_order_misalignment',
            'LoneGoose', 'drift_factor', 'attention_spillover',
            "swing_index", "accumulated_swing_index",
            "vwap_volume_change_corr", "vwap_volume_divergence",'illiq_factor'
        ]
        
        # 实盘模式下的初始化Schedule
        if self.is_live_mode:
            self.Schedule.On(
                self.DateRules.EveryDay(self.spy),
                self.TimeRules.At(8, 0),
                self.LiveModeInitialization
            )
        
        # 设置每日收盘后计算当日因子
        self.Schedule.On(
            self.DateRules.EveryDay(self.spy),
            self.TimeRules.At(15, 55),
            self.CalculateDailyFactors
        )
        
        # 开盘后30分钟统一检查并换仓
        self.Schedule.On(
            self.DateRules.EveryDay(self.spy),
            self.TimeRules.AfterMarketOpen(self.spy, 30),
            self.CheckAndRebalance
        )
        
        # 开盘前检查
        self.Schedule.On(
            self.DateRules.EveryDay(self.spy),
            self.TimeRules.BeforeMarketOpen(self.spy, 1),
            self.PreMarketCheck
        )
        
        # 设置预热期
        warmup_days = 60 if self.is_live_mode else self.lookback_days
        self.SetWarmUp(timedelta(days=warmup_days))
        
        self.Debug(f"策略初始化完成 - {'实盘模式' if self.is_live_mode else '回测模式'}")
        self.Debug(f"固定止损: 单股-3%, 持仓平均-2%, 总仓位-1%")
        self.Debug(f"动态止损: 浮盈3%->保本, 浮盈6%->锁定+3%")
        self.Debug(f"止损时间: 10:00之后")
    
    
    def LiveModeInitialization(self):
        """实盘模式专用初始化"""
        if self.live_initialized or self.IsWarmingUp:
            return
        
        self.Debug(f"{self.Time}: 开始实盘初始化...")
        
        try:
            lookback = timedelta(days=self.lookback_days + 10)
            
            for symbol in self.symbols:
                try:
                    history = self.History(symbol, lookback, Resolution.Daily)
                    
                    if history.empty:
                        self.Debug(f"警告: {symbol.Value} 无历史数据")
                        continue
                    
                    history_df = history.reset_index()
                    history_df['Symbol'] = symbol.Value
                    history_df['date'] = history_df['time'].dt.date
                    
                    history_df = history_df[['date', 'Symbol', 'open', 'high', 'low', 'close', 'volume']]
                    history_df.columns = ['date', 'Symbol', 'Open', 'High', 'Low', 'Close', 'Volume']
                    
                    if not history_df.empty:
                        self.ProcessHistoricalDailyData(history_df)
                        
                except Exception as e:
                    self.Debug(f"获取{symbol.Value}历史数据失败: {str(e)}")
                    continue
            
            self.live_initialized = True
            self.Debug(f"{self.Time}: 实盘初始化完成 - 已加载{len(self.calculated_dates)}天历史因子")
            
            self.SyncRealHoldings()
            
        except Exception as e:
            self.Debug(f"{self.Time}: 实盘初始化错误: {str(e)}")
            import traceback
            self.Debug(traceback.format_exc())

    def ProcessHistoricalDailyData(self, daily_df):
        """处理历史日线数据并计算因子"""
        try:
            for date in daily_df['date'].unique():
                if date in self.calculated_dates:
                    continue
                
                day_data = daily_df[daily_df['date'] == date].copy()
                
                all_daily_data = day_data.copy()
                
                if not self.daily_factors.empty:
                    historical = self.daily_factors.reset_index()
                    all_daily_data = pd.concat([historical, day_data], ignore_index=True)
                
                all_daily_with_factors = self.factor_calculator.calculate_daily_only_factors(
                    all_daily_data
                )
                
                today_factors = all_daily_with_factors[all_daily_with_factors['date'] == date]
                
                minute_factors = ['dP_P_Corr', 'trend_following_intensity', 'diff_std_factor',
                                'volume_sr_factor', 'resiliency_factor', 'LoneGoose', 'drift_factor',
                                'contrarian_momentum_corr_factor', 'attention_spillover',
                                'swing_index', 'accumulated_swing_index',
                                'vwap_volume_change_corr', 'vwap_volume_divergence']
                
                for col in minute_factors:
                    if col not in today_factors.columns:
                        today_factors[col] = 0
                
                today_factors_indexed = today_factors.set_index(['date', 'Symbol'])
                
                if self.daily_factors.empty:
                    self.daily_factors = today_factors_indexed
                else:
                    if date in self.daily_factors.index.get_level_values('date'):
                        self.daily_factors = self.daily_factors.drop(index=date, level='date')
                    self.daily_factors = pd.concat([self.daily_factors, today_factors_indexed])
                
                self.calculated_dates.add(date)
                
        except Exception as e:
            self.Debug(f"处理历史日线数据错误: {str(e)}")
            import traceback
            self.Debug(traceback.format_exc())

    def SyncRealHoldings(self):
        """同步真实持仓到策略记录"""
        try:
            actual_holdings = self.GetActualHoldings()
            
            if actual_holdings:
                self.current_holdings = actual_holdings
                # 同步入场价格和动态止损价格
                for ticker in actual_holdings:
                    symbol_obj = self.GetSymbol(ticker)
                    if symbol_obj and symbol_obj in self.Securities:
                        holding = self.Portfolio[symbol_obj]
                        if holding.Invested:
                            self.entry_prices[ticker] = holding.AveragePrice
                            # 初始化动态止损价格为入场价的97%
                            self.dynamic_stop_prices[ticker] = holding.AveragePrice * (1 + self.single_stock_stop_loss)
                
                self.Debug(f"{self.Time}: 已同步真实持仓: {', '.join(actual_holdings)}")
            else:
                self.Debug(f"{self.Time}: 当前无持仓")
                
        except Exception as e:
            self.Debug(f"{self.Time}: 同步持仓错误: {str(e)}")
    
    def OnData(self, data):
        """处理数据事件 - 包含动态止损监控"""
        current_time = self.Time
        current_date = current_time.date()

        # 收集分钟数据
        if self.current_processing_date != current_date:
            if self.current_processing_date is not None and self.today_minute_data:
                if self.current_processing_date not in self.historical_minute_data:
                    self.historical_minute_data[self.current_processing_date] = {}

                for symbol, bars in self.today_minute_data.items():
                    if bars:
                        self.historical_minute_data[self.current_processing_date][symbol.Value] = bars.copy()

                if self.current_processing_date not in self.historical_order_flow:
                    self.historical_order_flow[self.current_processing_date] = {}

                for symbol, flow_map in self.today_order_flow.items():
                    if flow_map:
                        serialized = self._serialize_order_flow(symbol, flow_map)
                        self.historical_order_flow[self.current_processing_date][symbol.Value] = serialized

            for symbol in self.today_minute_data:
                self.today_minute_data[symbol] = []
            for symbol in self.today_order_flow:
                self.today_order_flow[symbol] = {}
                self.last_trade_price[symbol] = None
                self.last_trade_direction[symbol] = 0

            self.current_processing_date = current_date

        for symbol in self.symbols:
            if data.Ticks.ContainsKey(symbol):
                for tick in data.Ticks[symbol]:
                    self.ProcessTradeTick(symbol, tick)

        # 动态止损监控（仅在非预热期且有持仓时）
        if not self.IsWarmingUp and self.current_holdings:
            # 检查时间：必须晚于10:00
            if current_time.time() >= self.stop_loss_start_time:
                self.CheckDynamicStopLoss()

    def _create_minute_bar_handler(self, symbol):
        def handler(sender, bar):
            self.OnMinuteBar(symbol, bar)
        return handler

    def OnMinuteBar(self, symbol, bar):
        """分钟级TradeBar合成回调"""
        try:
            bar_start = bar.EndTime - bar.Period
        except AttributeError:
            bar_start = bar.EndTime - timedelta(minutes=1)

        record = {
            'Time': bar_start,
            'Symbol': symbol.Value,
            'Open': bar.Open,
            'High': bar.High,
            'Low': bar.Low,
            'Close': bar.Close,
            'Volume': bar.Volume
        }

        if symbol not in self.today_minute_data:
            self.today_minute_data[symbol] = []

        self.today_minute_data[symbol].append(record)

    def ProcessTradeTick(self, symbol, tick):
        """聚合Tick级订单流数据"""
        if tick.TickType != TickType.Trade:
            return

        price = float(getattr(tick, 'LastPrice', 0) or tick.Value)
        quantity = getattr(tick, 'Quantity', 0)

        if price is None or quantity is None or quantity <= 0:
            return

        quantity = float(quantity)

        minute_time = tick.Time.replace(second=0, microsecond=0)

        flow_map = self.today_order_flow.setdefault(symbol, {})
        record = flow_map.setdefault(minute_time, {
            'small_buy_volume': 0.0,
            'small_sell_volume': 0.0,
            'small_buy_turnover': 0.0,
            'small_sell_turnover': 0.0,
            'small_trade_count': 0,
            'total_volume': 0.0,
            'total_turnover': 0.0,
            'total_trade_count': 0,
            'buy_volume': 0.0,
            'sell_volume': 0.0
        })

        direction = self._classify_tick_direction(symbol, price)

        record['total_volume'] += quantity
        record['total_turnover'] += quantity * price
        record['total_trade_count'] += 1

        if direction > 0:
            record['buy_volume'] += quantity
        elif direction < 0:
            record['sell_volume'] += quantity

        if quantity <= self.small_order_share_threshold:
            if direction > 0:
                record['small_buy_volume'] += quantity
                record['small_buy_turnover'] += quantity * price
            elif direction < 0:
                record['small_sell_volume'] += quantity
                record['small_sell_turnover'] += quantity * price

            record['small_trade_count'] += 1

    def _classify_tick_direction(self, symbol, price):
        last_price = self.last_trade_price.get(symbol)
        direction = 0

        if last_price is None:
            direction = 0
        elif price > last_price:
            direction = 1
        elif price < last_price:
            direction = -1
        else:
            direction = self.last_trade_direction.get(symbol, 0)

        self.last_trade_price[symbol] = price

        if direction != 0:
            self.last_trade_direction[symbol] = direction

        return direction

    def _serialize_order_flow(self, symbol, flow_map):
        records = []
        for minute_time, metrics in sorted(flow_map.items()):
            record = {
                'Time': minute_time,
                'Symbol': symbol.Value,
                'small_buy_volume': metrics.get('small_buy_volume', 0.0),
                'small_sell_volume': metrics.get('small_sell_volume', 0.0),
                'small_buy_turnover': metrics.get('small_buy_turnover', 0.0),
                'small_sell_turnover': metrics.get('small_sell_turnover', 0.0),
                'small_trade_count': metrics.get('small_trade_count', 0),
                'total_volume': metrics.get('total_volume', 0.0),
                'total_turnover': metrics.get('total_turnover', 0.0),
                'total_trade_count': metrics.get('total_trade_count', 0),
                'buy_volume': metrics.get('buy_volume', 0.0),
                'sell_volume': metrics.get('sell_volume', 0.0)
            }
            records.append(record)
        return records

    def GetOrderFlowData(self, process_date, symbol_str):
        """根据日期与标的获取分钟订单流DataFrame"""
        records = []
        symbol_obj = self.GetSymbol(symbol_str)

        if symbol_obj and process_date == self.current_processing_date:
            flow_map = self.today_order_flow.get(symbol_obj, {})
            records = self._serialize_order_flow(symbol_obj, flow_map)
        else:
            day_flow = self.historical_order_flow.get(process_date, {})
            records = day_flow.get(symbol_str, [])

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        if 'Time' in df.columns:
            df['Time'] = pd.to_datetime(df['Time'])
        return df
    
    def CheckDynamicStopLoss(self):
        """检查动态止损条件"""
        try:
            # 计算持仓股票的盈亏
            holdings_pnl = []
            stocks_to_liquidate = []

            for ticker in self.current_holdings:
                symbol_obj = self.GetSymbol(ticker)

                if not symbol_obj or symbol_obj not in self.Securities:
                    continue

                security = self.Securities[symbol_obj]

                if not security.HasData:
                    continue

                current_price = security.Price
                entry_price = self.entry_prices.get(ticker)

                if not entry_price or entry_price <= 0:
                    continue
                
                # 计算浮动盈亏
                pnl_pct = (current_price - entry_price) / entry_price
                holdings_pnl.append(pnl_pct)
                
                # ========== 动态止损逻辑 ==========
                
                # 更新动态止损价格
                if pnl_pct >= self.profit_threshold_2:
                    # 浮盈>=6%，止损线上移到+3%
                    new_stop_price = entry_price * (1 + self.stop_loss_move_2)
                    if new_stop_price > self.dynamic_stop_prices.get(ticker, 0):
                        self.dynamic_stop_prices[ticker] = new_stop_price
                        self.Debug(f"{self.Time}: {ticker} 动态止损上移至+3% (${new_stop_price:.2f})")
                
                elif pnl_pct >= self.profit_threshold_1:
                    # 浮盈>=3%且<6%，止损线上移到成本价（保本）
                    new_stop_price = entry_price * (1 + self.stop_loss_move_1)
                    if new_stop_price > self.dynamic_stop_prices.get(ticker, 0):
                        self.dynamic_stop_prices[ticker] = new_stop_price
                        self.Debug(f"{self.Time}: {ticker} 动态止损上移至保本 (${new_stop_price:.2f})")
                
                # 检查是否触发止损
                current_stop_price = self.dynamic_stop_prices.get(ticker, entry_price * (1 + self.single_stock_stop_loss))
                
                if current_price <= current_stop_price:
                    stop_pnl = (current_price - entry_price) / entry_price
                    stocks_to_liquidate.append(ticker)
                    self.Debug(f"{self.Time}: 单股止损触发 - {ticker} "
                             f"当前${current_price:.2f}, 止损线${current_stop_price:.2f}, "
                             f"盈亏{stop_pnl*100:+.2f}%")
            
            # 执行单股止损
            if stocks_to_liquidate:
                for ticker in stocks_to_liquidate:
                    symbol_obj = self.GetSymbol(ticker)
                    if symbol_obj:
                        self.Liquidate(symbol_obj)
                        self.current_holdings.remove(ticker)
                        if ticker in self.entry_prices:
                            del self.entry_prices[ticker]
                        if ticker in self.dynamic_stop_prices:
                            del self.dynamic_stop_prices[ticker]
                        self.Debug(f"  平仓 {ticker}")
            
            # 如果还有持仓，检查持仓股票平均止损
            if self.current_holdings and holdings_pnl:
                avg_holdings_pnl = np.mean(holdings_pnl)
                
                if avg_holdings_pnl <= self.holding_stocks_stop_loss:
                    self.Debug(f"{self.Time}: 持仓股票平均止损触发 - 平均亏损{avg_holdings_pnl*100:.2f}%")
                    self.LiquidateAllHoldings()
                    return
            
            # 检查总仓位止损
            portfolio_value = self.Portfolio.TotalPortfolioValue
            cash = self.Portfolio.Cash
            
            # 计算持仓总市值
            holdings_value = sum(
                self.Portfolio[self.GetSymbol(ticker)].HoldingsValue 
                for ticker in self.current_holdings 
                if self.GetSymbol(ticker) and self.GetSymbol(ticker) in self.Portfolio
            )
            
            # 计算持仓成本
            holdings_cost = sum(
                self.Portfolio[self.GetSymbol(ticker)].Quantity * self.entry_prices.get(ticker, 0)
                for ticker in self.current_holdings 
                if self.GetSymbol(ticker) and self.GetSymbol(ticker) in self.Portfolio and ticker in self.entry_prices
            )
            
            if holdings_cost > 0:
                portfolio_pnl = (holdings_value - holdings_cost) / holdings_cost
                
                if portfolio_pnl <= self.portfolio_stop_loss:
                    self.Debug(f"{self.Time}: 总仓位止损触发 - 亏损{portfolio_pnl*100:.2f}%")
                    self.LiquidateAllHoldings()
                    
        except Exception as e:
            self.Debug(f"{self.Time}: 止损检查错误: {str(e)}")
            import traceback
            self.Debug(traceback.format_exc())
    
    def LiquidateAllHoldings(self):
        """清空所有持仓"""
        try:
            for ticker in self.current_holdings[:]:  # 使用切片创建副本
                symbol_obj = self.GetSymbol(ticker)
                if symbol_obj:
                    self.Liquidate(symbol_obj)
                    self.Debug(f"  全仓平仓 - {ticker}")
            
            self.current_holdings = []
            self.entry_prices = {}
            self.dynamic_stop_prices = {}
            
        except Exception as e:
            self.Debug(f"清空持仓错误: {str(e)}")
    
    # ... CalculateDailyFactors, CalculateHistoricalFactors, ProcessDailyFactors 等方法保持不变 ...

    def CalculateDailyFactors(self):
        """每日收盘后计算当日因子"""
        current_date = self.Time.date()
        
        if current_date in self.calculated_dates:
            return
        
        try:
            if self.IsWarmingUp:
                self.Debug(f"预热期 - 计算{current_date}的因子...")
                self.CalculateHistoricalFactors(current_date)
            else:
                self.Debug(f"{self.Time}: 计算{current_date}的因子...")
                
                today_data = []
                for symbol, bars in self.today_minute_data.items():
                    if bars:
                        df = pd.DataFrame(bars)
                        today_data.append(df)
                
                if not today_data:
                    self.Debug(f"{self.Time}: 无当日数据")
                    return
                
                combined_today = pd.concat(today_data, ignore_index=True)
                combined_today['date'] = current_date
                
                self.ProcessDailyFactors(combined_today, current_date)
                
        except Exception as e:
            self.Debug(f"{self.Time}: 计算因子错误: {str(e)}")
            import traceback
            self.Debug(traceback.format_exc())
    
    def CalculateHistoricalFactors(self, target_date):
        """计算历史因子（用于预热期）"""
        if not self.historical_minute_data:
            return
        
        dates_to_calculate = [
            date for date in self.historical_minute_data.keys()
            if date not in self.calculated_dates and date <= target_date
        ]
        
        if not dates_to_calculate:
            return
        
        self.Debug(f"批量计算{len(dates_to_calculate)}天的历史因子...")
        
        for date in sorted(dates_to_calculate):
            try:
                day_data_list = []
                date_data = self.historical_minute_data.get(date, {})
                
                for symbol_str, bars in date_data.items():
                    if bars:
                        df = pd.DataFrame(bars)
                        day_data_list.append(df)
                
                if not day_data_list:
                    continue
                
                combined_day = pd.concat(day_data_list, ignore_index=True)
                combined_day['date'] = date
                
                self.ProcessDailyFactors(combined_day, date)
                
            except Exception as e:
                self.Debug(f"计算{date}因子失败: {str(e)}")
                continue
    
    def ProcessDailyFactors(self, combined_data, process_date):
        """处理单日因子计算"""
        
        minute_factors_data = []
        for symbol_str in combined_data['Symbol'].unique():
            symbol_data = combined_data[combined_data['Symbol'] == symbol_str].copy()

            if len(symbol_data) == 0:
                continue

            symbol_data = self.factor_calculator.calculate_all_minute_factors(
                symbol_data,
                symbol=symbol_str,
                order_flow=self.GetOrderFlowData(process_date, symbol_str)
            )

            minute_factors_data.append(symbol_data)
        
        if minute_factors_data:
            combined_data = pd.concat(minute_factors_data, ignore_index=True)
        
        lone_goose = self.factor_calculator.calculate_lone_goose_factor(combined_data)
        drift_dict = self.factor_calculator.calculate_drift_factor_single_day(
            combined_data, process_date
        )
        
        daily_results = []
        
        minute_factor_names = [
            'dP_P_Corr', 'trend_following_intensity', 'diff_std_factor',
            'volume_sr_factor', 'resiliency_factor', 'contrarian_momentum_corr_factor',
            'small_order_misalignment', 'attention_spillover', 'swing_index', 'accumulated_swing_index',
            'vwap_volume_change_corr', 'vwap_volume_divergence','illiq_factor'
        ]
        
        for symbol_str in combined_data['Symbol'].unique():
            symbol_data = combined_data[combined_data['Symbol'] == symbol_str].copy()
            
            if len(symbol_data) == 0:
                continue
            
            symbol_data['LoneGoose'] = lone_goose[symbol_data.index].values if len(lone_goose) > 0 else 0
            
            daily_agg = {
                'Open': symbol_data['Open'].iloc[0] if len(symbol_data) > 0 else 0,
                'High': symbol_data['High'].max() if len(symbol_data) > 0 else 0,
                'Low': symbol_data['Low'].min() if len(symbol_data) > 0 else 0,
                'Close': symbol_data['Close'].iloc[-1] if len(symbol_data) > 0 else 0,
                'Volume': symbol_data['Volume'].sum() if len(symbol_data) > 0 else 0,
                'LoneGoose': symbol_data['LoneGoose'].mean() if 'LoneGoose' in symbol_data else 0,
                'drift_factor': drift_dict.get(symbol_str, 0)
            }
            
            for factor_name in minute_factor_names:
                if factor_name in symbol_data.columns:
                    daily_agg[factor_name] = symbol_data[factor_name].mean()
                else:
                    daily_agg[factor_name] = 0
            
            daily_results.append({
                'date': process_date,
                'Symbol': symbol_str,
                **daily_agg
            })
        
        if not daily_results:
            return
        
        today_daily_df = pd.DataFrame(daily_results)
        
        if not self.daily_factors.empty:
            historical_daily = self.daily_factors.reset_index()
            all_daily_data = pd.concat([historical_daily, today_daily_df], ignore_index=True)
        else:
            all_daily_data = today_daily_df
        
        all_daily_with_factors = self.factor_calculator.calculate_all_daily_factors(all_daily_data)
        
        today_factors = all_daily_with_factors[all_daily_with_factors['date'] == process_date]
        
        for col in self.factor_columns:
            if col not in today_factors.columns:
                today_factors[col] = 0
        
        today_factors_indexed = today_factors.set_index(['date', 'Symbol'])
        
        if self.daily_factors.empty:
            self.daily_factors = today_factors_indexed
        else:
            if process_date in self.daily_factors.index.get_level_values('date'):
                self.daily_factors = self.daily_factors.drop(index=process_date, level='date')
            self.daily_factors = pd.concat([self.daily_factors, today_factors_indexed])
        
        self.calculated_dates.add(process_date)
        
        self.Debug(f"完成{process_date}的因子计算，包含{len(self.factor_columns)}个因子")
    
    def OnWarmupFinished(self):
        """预热期结束时的处理"""
        self.Debug(f"预热期结束，已计算{len(self.calculated_dates)}天的历史因子")
        self.Debug(f"因子数据集大小: {len(self.daily_factors)}")
        
        self.historical_minute_data.clear()
        
        # 生成首次预测
        self.Debug(f"\n{'='*60}")
        self.Debug(f"预热完成 - 生成明日开盘候选池")
        self.Debug(f"{'='*60}")
        
        try:
            if not self.daily_factors.empty:
                latest_date = max(self.daily_factors.index.get_level_values('date').unique())
                
                prediction_result = self._generate_prediction(latest_date)
                
                if prediction_result['success']:
                    pred = prediction_result['prediction']
                    diag = prediction_result['diagnostics']
                    
                    self.Debug(f"\n预测完成 - {diag['optimization_method']}")
                    self.Debug(f"训练窗口: {len(diag.get('train_dates', []))}天")
                    self.Debug(f"使用因子数: {diag['n_factors_used']}")
                    
                    factors_used = pred.get('selected_factors', [])
                    factor_weights = pred.get('factor_weights', {})
                    all_factor_ics = pred.get('all_factor_ics', {})
                    
                    self.Debug(f"\n选中的因子:")
                    for i, factor in enumerate(factors_used, 1):
                        weight = factor_weights.get(factor, 0)
                        ic = all_factor_ics.get(factor, 0) if all_factor_ics else 0
                        self.Debug(f"  {i}. {factor:30s} | 权重: {weight:+.4f} | IC: {ic:+.4f}")
                    
                    long_stocks = pred['long_stocks']
                    self.Debug(f"\n明日开盘候选池 (Top {len(long_stocks)}):")
                    for i, stock in enumerate(long_stocks, 1):
                        latest_price = None
                        try:
                            latest_price = self.daily_factors.loc[(latest_date, stock), 'Close']
                        except:
                            pass
                        
                        if latest_price:
                            self.Debug(f"  {i}. {stock:8s} | 最新收盘: ${latest_price:.2f}")
                        else:
                            self.Debug(f"  {i}. {stock}")
                    
                    self.daily_predictions[latest_date] = {
                        'long_stocks': long_stocks,
                        'factors_used': factors_used,
                        'factor_weights': factor_weights,
                        'optimization_method': diag['optimization_method']
                    }
                    
                    self.Debug(f"\n提示: 策略将在开盘后30分钟执行首次换仓")
                    
                else:
                    self.Debug(f"\n预测失败: {prediction_result['message']}")
            
            else:
                self.Debug(f"\n警告: 因子数据为空，无法生成预测")
        
        except Exception as e:
            self.Debug(f"\n生成预热后预测时出错: {str(e)}")
            import traceback
            self.Debug(traceback.format_exc())
        
        self.Debug(f"{'='*60}\n")
    
    def CheckAndRebalance(self):
        """检查是否需要换仓"""
        if self.IsWarmingUp:
            return
        
        if self.is_live_mode and not self.live_initialized:
            self.Debug(f"{self.Time}: 等待实盘初始化完成")
            return
        
        current_date = self.Time.date()
        
        is_rebalance_day = self._is_rebalance_day(current_date)
        
        self.Debug(f"\n{'='*60}")
        self.Debug(f"{self.Time}: 检查换仓")
        self.Debug(f"今日日期: {current_date}")
        self.Debug(f"是否换仓日: {'是' if is_rebalance_day else '否'}")
        if self.last_rebalance:
            self.Debug(f"距上次换仓: {(current_date - self.last_rebalance).days}天")
        
        # 显示当前持仓状态
        if self.current_holdings:
            self.Debug(f"当前持仓数: {len(self.current_holdings)}/{self.n_stocks}")
        
        prediction_result = self._generate_prediction(current_date)
        
        if not prediction_result['success']:
            self.Debug(f"预测失败: {prediction_result['message']}")
            self.Debug(f"{'='*60}\n")
            return
        
        self._log_prediction(prediction_result, is_rebalance_day)
        
        if is_rebalance_day:
            target_stocks = prediction_result['prediction']['long_stocks']
            self.Debug(f"\n执行换仓")
            self.ExecuteTrades(target_stocks)
            self.last_rebalance = current_date
            self.current_holdings = target_stocks
            self.Debug(f"换仓完成")
        else:
            self.Debug(f"\n非换仓日，仅作预测参考")
            self._compare_holdings_with_prediction(
                prediction_result['prediction']['long_stocks']
            )
        
        self.Debug(f"{'='*60}\n")
    
    def _is_rebalance_day(self, current_date):
        """判断是否是换仓日（考虑止损清仓情况）"""
        # 如果被止损清仓了，等到下一个正常换仓日再重新建仓
        if self.last_rebalance is None:
            return True
        
        days_since_rebalance = (current_date - self.last_rebalance).days
        return days_since_rebalance >= self.rebalance_days
    def _log_prediction(self, prediction_result, is_rebalance_day):
        """输出预测日志"""
        pred = prediction_result['prediction']
        diag = prediction_result['diagnostics']
        
        self.Debug(f"\n预测完成 - {diag['optimization_method']}")
        self.Debug(f"使用因子数: {diag['n_factors_used']}")
        
        factors_used = pred.get('selected_factors', [])
        factor_weights = pred.get('factor_weights', {})
        all_factor_ics = pred.get('all_factor_ics', {})
        
        self.Debug(f"\n选中的因子:")
        for i, factor in enumerate(factors_used, 1):
            weight = factor_weights.get(factor, 0)
            ic = all_factor_ics.get(factor, 0) if all_factor_ics else 0
            self.Debug(f"  {i}. {factor:30s} | 权重: {weight:+.4f} | IC: {ic:+.4f}")
        
        long_stocks = pred['long_stocks']
        self.Debug(f"\n预测持仓 (Top {len(long_stocks)}):")
        for i, stock in enumerate(long_stocks, 1):
            self.Debug(f"  {i}. {stock}")
    
    def _compare_holdings_with_prediction(self, predicted_stocks):
        """对比当前持仓与预测"""
        if not self.current_holdings:
            return
        
        overlap = set(self.current_holdings) & set(predicted_stocks)
        new_stocks = set(predicted_stocks) - set(self.current_holdings)
        removed_stocks = set(self.current_holdings) - set(predicted_stocks)
        
        self.Debug(f"\n持仓对比:")
        self.Debug(f"  当前持仓: {', '.join(self.current_holdings)}")
        self.Debug(f"  重叠股票: {', '.join(overlap)} ({len(overlap)}/{len(self.current_holdings)})")
        if new_stocks:
            self.Debug(f"  新增股票: {', '.join(new_stocks)}")
        if removed_stocks:
            self.Debug(f"  移除股票: {', '.join(removed_stocks)}")

    # ... _generate_prediction, _log_prediction, _compare_holdings_with_prediction 方法保持不变 ...
    def _generate_prediction(self, current_date):
        """生成预测"""
        model_data = self.daily_factors.reset_index()
        model_data['Time'] = pd.to_datetime(model_data['date'])
        
        for col in self.factor_columns:
            if col not in model_data.columns:
                model_data[col] = 0
        
        result = self.trading_model.generate_prediction_with_diagnostics(
            data=model_data,
            factor_cols=self.factor_columns,
            current_date=current_date,
            max_factors=7,
            min_abs_ic=0.05,
            use_ir_optimization=True,
            n_stocks=self.n_stocks,
            train_window=self.train_window
        )
        
        if result['success']:
            pred = result['prediction']
            self.daily_predictions[current_date] = {
                'long_stocks': pred['long_stocks'],
                'factors_used': pred.get('selected_factors', []),
                'factor_weights': pred.get('factor_weights', {}),
                'optimization_method': pred.get('optimization_method', 'Unknown')
            }
        
        return result

    def ExecuteTrades(self, long_stocks):
        """执行交易（简化版 - 无择时，开盘直接入场）"""
        try:
            current_positions = []
            for holding in self.Portfolio.Values:
                if holding.Invested and holding.Symbol.Value != "SPY":
                    current_positions.append(holding.Symbol.Value)
            
            stocks_to_sell = [s for s in current_positions if s not in long_stocks]
            stocks_to_buy = [s for s in long_stocks if s not in current_positions]
            
            # 先卖出
            for ticker in stocks_to_sell:
                for symbol in self.symbols:
                    if symbol.Value == ticker:
                        self.Liquidate(symbol)
                        self.Debug(f"  卖出 {ticker}")
                        if ticker in self.entry_prices:
                            del self.entry_prices[ticker]
                        if ticker in self.dynamic_stop_prices:
                            del self.dynamic_stop_prices[ticker]
                        break
            
            if not long_stocks:
                self.current_holdings = []
                self.entry_prices = {}
                self.dynamic_stop_prices = {}
                return
            
            # 等权配置
            base_position_size = 0.95 / len(long_stocks)
            
            # 执行买入/调整
            self.Debug(f"\n执行交易:")
            for ticker in long_stocks:
                symbol_obj = self.GetSymbol(ticker)
                
                if not symbol_obj:
                    continue
                
                # 记录入场价格和初始止损价格
                if ticker in stocks_to_buy:
                    current_price = self.Securities[symbol_obj].Price if symbol_obj in self.Securities else None
                    if current_price:
                        self.entry_prices[ticker] = current_price
                        # 初始化动态止损价格为入场价-3%
                        self.dynamic_stop_prices[ticker] = current_price * (1 + self.single_stock_stop_loss)
                
                self.SetHoldings(symbol_obj, base_position_size)
                
                action = "买入" if ticker in stocks_to_buy else "调整"
                entry_price = self.entry_prices.get(ticker, 0)
                stop_price = self.dynamic_stop_prices.get(ticker, 0)
                self.Debug(f"  {action} {ticker}, 仓位: {base_position_size:.2%}, "
                         f"入场: ${entry_price:.2f}, 初始止损: ${stop_price:.2f}")
            
            self.current_holdings = long_stocks
        
        except Exception as e:
            self.Debug(f"{self.Time}: 执行交易错误: {str(e)}")
            import traceback
            self.Debug(traceback.format_exc())
    
    def PreMarketCheck(self):
        """开盘前检查"""
        try:
            if self.IsWarmingUp:
                return
            
            self.Debug(f"\n{'='*60}")
            self.Debug(f"{self.Time}: 开盘前检查")
            
            if self.is_live_mode and not self.live_initialized:
                self.Debug(f"等待实盘初始化完成...")
                self.Debug(f"{'='*60}\n")
                return
            
            actual_holdings = self.GetActualHoldings()
            self.Debug(f"实际持仓: {actual_holdings if actual_holdings else '空'}")
            
            # 显示持仓成本和动态止损线
            if actual_holdings:
                self.Debug(f"\n持仓详情:")
                for ticker in actual_holdings:
                    entry_price = self.entry_prices.get(ticker, 0)
                    stop_price = self.dynamic_stop_prices.get(ticker, 0)
                    symbol_obj = self.GetSymbol(ticker)
                    
                    if symbol_obj and symbol_obj in self.Securities:
                        current_price = self.Securities[symbol_obj].Price
                        if entry_price > 0:
                            pnl_pct = (current_price - entry_price) / entry_price
                            stop_distance_pct = (current_price - stop_price) / entry_price if stop_price > 0 else 0
                            
                            self.Debug(f"  {ticker}: "
                                     f"入场${entry_price:.2f}, "
                                     f"当前${current_price:.2f}, "
                                     f"止损${stop_price:.2f}, "
                                     f"盈亏{pnl_pct*100:+.2f}%, "
                                     f"距止损{stop_distance_pct*100:+.2f}%")
            
            # 获取昨日预测
            yesterday = (self.Time.date() - timedelta(days=1))
            if yesterday in self.daily_predictions:
                pred = self.daily_predictions[yesterday]
                self.Debug(f"\n昨日预测回顾:")
                self.Debug(f"  使用因子: {', '.join(pred['factors_used'][:3])}...")
                self.Debug(f"  预测持仓: {', '.join(pred['long_stocks'][:5])}")
            
            self.Debug(f"{'='*60}\n")
            
        except Exception as e:
            self.Debug(f"{self.Time}: PreMarketCheck错误: {str(e)}")
            import traceback
            self.Debug(traceback.format_exc())
    
    # ... GetActualHoldings, GetSymbol 方法保持不变 ...
    
    def GetActualHoldings(self):
        """获取账户实际持仓"""
        actual_holdings = []
        for holding in self.Portfolio.Values:
            try:
                if holding.Invested and holding.Symbol.Value != 'SPY':
                    actual_holdings.append(holding.Symbol.Value)
            except Exception:
                continue
        return actual_holdings
    
    def GetSymbol(self, symbol_str):
        """根据字符串获取Symbol对象"""
        for symbol in self.symbols + [self.spy]:
            try:
                if symbol.Value == symbol_str:
                    return symbol
            except Exception:
                continue
        return None