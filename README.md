import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

class QuantitativeDataEngine:
    def __init__(self):
        self.symbols = {
            'Gold': 'GC=F',
            'US30': '^DJI', 
            'NASDAQ': '^IXIC'
        }
        self.alternative_data_sources = {
            'VIX': '^VIX',
            'DXY': 'DX=F',  # US Dollar Index
            'Rates': '^TNX',  # 10-Year Treasury
            'Oil': 'CL=F'
        }
        
    def fetch_market_data(self, period="2y"):
        """Collect massive datasets for analysis"""
        data = {}
        
        # Primary assets
        for name, symbol in self.symbols.items():
            data[name] = yf.download(symbol, period=period, interval='1d')
        
        # Alternative data for cross-asset signals
        for name, symbol in self.alternative_data_sources.items():
            data[name] = yf.download(symbol, period=period, interval='1d')
            
        return data
    
    def create_technical_features(self, df, symbol_name):
        """Generate comprehensive feature set"""
        features = pd.DataFrame(index=df.index)
        
        # Price-based features
        features['returns_1d'] = df['Close'].pct_change()
        features['returns_5d'] = df['Close'].pct_change(5)
        features['volatility_20d'] = df['Close'].pct_change().rolling(20).std()
        
        # Momentum indicators
        features['rsi_14'] = self.calculate_rsi(df['Close'], 14)
        features['macd'] = self.calculate_macd(df['Close'])
        features['momentum_10'] = df['Close'] / df['Close'].shift(10) - 1
        
        # Mean reversion features
        features['bb_upper'], features['bb_lower'] = self.bollinger_bands(df['Close'])
        features['price_vs_ma'] = df['Close'] / df['Close'].rolling(20).mean() - 1
        
        # Volume features
        if 'Volume' in df.columns:
            features['volume_ratio'] = df['Volume'] / df['Volume'].rolling(20).mean()
            
        # Volatility features
        features['atr_14'] = self.average_true_range(df)
        
        # Asset-specific features
        if symbol_name == 'Gold':
            # Gold-specific features would go here
            features['gold_safe_haven'] = self.calculate_safe_haven_signal(df)
            
        return features.dropna()
    
    def calculate_rsi(self, prices, window=14):
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    def calculate_macd(self, prices, fast=12, slow=26, signal=9):
        exp1 = prices.ewm(span=fast).mean()
        exp2 = prices.ewm(span=slow).mean()
        macd = exp1 - exp2
        return macd
    
    def bollinger_bands(self, prices, window=20, num_std=2):
        rolling_mean = prices.rolling(window=window).mean()
        rolling_std = prices.rolling(window=window).std()
        upper_band = rolling_mean + (rolling_std * num_std)
        lower_band = rolling_mean - (rolling_std * num_std)
        return upper_band, lower_band
    
    def average_true_range(self, df, window=14):
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        true_range = np.maximum(high_low, np.maximum(high_close, low_close))
        return true_range.rolling(window).mean()
    
    def calculate_safe_haven_signal(self, gold_data):
        """Calculate gold's safe-haven status vs market stress"""
        return gold_data['Close'].pct_change()

class MLModelZoo:
    def __init__(self):
        self.models = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        self.scaler = StandardScaler()
        self.model_performance = {}
        
    def prepare_features_target(self, features, lookahead_days=5):
        """Create features and target variable for prediction"""
        # Target: Forward returns (binary classification for direction)
        target = (features['returns_1d'].shift(-lookahead_days) > 0).astype(int)
        feature_data = features.drop(['returns_1d'], axis=1, errors='ignore')
        
        return feature_data.iloc[:-lookahead_days], target.iloc[:-lookahead_days]
    
    def walk_forward_validation(self, features, target, model_name, n_splits=5):
        """Rigorous time-series cross-validation"""
        tscv = TimeSeriesSplit(n_splits=n_splits)
        performances = []
        feature_importance = []
        
        for train_idx, test_idx in tscv.split(features):
            X_train, X_test = features.iloc[train_idx], features.iloc[test_idx]
            y_train, y_test = target.iloc[train_idx], target.iloc[test_idx]
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train and predict
            model = self.models[model_name]
            model.fit(X_train_scaled, y_train)
            predictions = model.predict(X_test_scaled)
            
            # Calculate performance metrics
            accuracy = np.mean((predictions > 0.5) == y_test)
            sharpe_ratio = self.calculate_sharpe_ratio(predictions, y_test)
            
            performances.append({
                'accuracy': accuracy,
                'sharpe_ratio': sharpe_ratio
            })
            
            # Feature importance
            if hasattr(model, 'feature_importances_'):
                feature_importance.append(model.feature_importances_)
        
        avg_performance = pd.DataFrame(performances).mean().to_dict()
        return avg_performance, np.mean(feature_importance, axis=0) if feature_importance else None
    
    def calculate_sharpe_ratio(self, predictions, actual_returns):
        """Calculate Sharpe ratio for strategy"""
        # Convert predictions to returns (long when prediction > 0.5)
        strategy_returns = actual_returns * (predictions > 0.5).astype(int)
        return np.mean(strategy_returns) / np.std(strategy_returns) if np.std(strategy_returns) > 0 else 0
    
    def validate_all_models(self, features, target, feature_names):
        """Validate all models in the zoo and rank them"""
        leaderboard = []
        
        for model_name in self.models.keys():
            performance, importance = self.walk_forward_validation(
                features, target, model_name
            )
            
            leaderboard.append({
                'model': model_name,
                'accuracy': performance['accuracy'],
                'sharpe_ratio': performance['sharpe_ratio'],
                'feature_importance': dict(zip(feature_names, importance)) if importance is not None else None
            })
        
        # Rank by Sharpe ratio (primary) and accuracy (secondary)
        leaderboard_df = pd.DataFrame(leaderboard)
        leaderboard_df = leaderboard_df.sort_values(
            ['sharpe_ratio', 'accuracy'], ascending=[False, False]
        )
        
        return leaderboard_df

class RLStrategicAgent:
    def __init__(self, assets):
        self.assets = assets
        self.portfolio_value = 1000000  # Starting capital
        self.positions = {asset: 0 for asset in assets}
        self.state_size = len(assets) * 3 + 5  # Price features + market regime features
        self.action_size = len(assets) * 3  # [LONG, SHORT, CASH] for each asset
        
        # Simple Q-learning setup (in practice, use DQN or PPO)
        self.q_table = np.random.uniform(low=-1, high=1, 
                                       size=(self.state_size, self.action_size))
        self.learning_rate = 0.1
        self.discount_factor = 0.95
        self.epsilon = 0.1
        
    def get_state(self, current_prices, market_regime):
        """Encode current market state"""
        price_features = []
        for asset in self.assets:
            # Normalized price features
            price_features.extend([
                current_prices[asset]['returns_1d'],
                current_prices[asset]['volatility_20d'],
                current_prices[asset]['rsi_14'] / 100  # Normalize RSI
            ])
        
        # Market regime features
        regime_features = [
            market_regime['vix'] / 50,  # Normalized VIX
            market_regime['trend_strength'],
            market_regime['correlation'],
            market_regime['momentum'],
            market_regime['volatility_regime']
        ]
        
        return np.array(price_features + regime_features)
    
    def get_action(self, state):
        """Epsilon-greedy action selection"""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)
        else:
            return np.argmax(self.q_table[state])
    
    def decode_action(self, action_idx):
        """Convert action index to portfolio allocation"""
        allocations = {}
        action_types = ['LONG', 'SHORT', 'CASH']
        
        for i, asset in enumerate(self.assets):
            action_type = action_types[action_idx % 3]
            allocations[asset] = action_type
            action_idx //= 3
            
        return allocations
    
    def calculate_reward(self, portfolio_returns, market_returns, drawdown):
        """Risk-adjusted reward function"""
        # Sharpe ratio component
        sharpe_component = portfolio_returns / (np.std(portfolio_returns) + 1e-6)
        
        # Drawdown penalty
        drawdown_penalty = -drawdown * 10
        
        # Outperformance bonus
        alpha = portfolio_returns - market_returns
        alpha_bonus = alpha * 100
        
        return sharpe_component + alpha_bonus + drawdown_penalty
    
    def update_q_table(self, state, action, reward, next_state):
        """Q-learning update"""
        current_q = self.q_table[state, action]
        next_max_q = np.max(self.q_table[next_state])
        
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * next_max_q - current_q
        )
        self.q_table[state, action] = new_q

class RiskManagement:
    def __init__(self, max_position_size=0.3, max_drawdown=0.15):
        self.max_position_size = max_position_size
        self.max_drawdown = max_drawdown
        self.portfolio_peak = 1000000
        self.current_drawdown = 0
        
    def validate_trade(self, asset, action, current_portfolio):
        """Validate trade against risk parameters"""
        # Position size limits
        if abs(current_portfolio.get(asset, 0)) > self.max_position_size:
            return False
            
        # Drawdown limits
        if self.current_drawdown > self.max_drawdown:
            # Only allow risk-reducing trades
            if action == 'LONG' and current_portfolio.get(asset, 0) > 0:
                return False
            elif action == 'SHORT' and current_portfolio.get(asset, 0) < 0:
                return False
                
        return True
    
    def update_drawdown(self, current_portfolio_value):
        """Update drawdown calculations"""
        if current_portfolio_value > self.portfolio_peak:
            self.portfolio_peak = current_portfolio_value
            
        self.current_drawdown = (self.portfolio_peak - current_portfolio_value) / self.portfolio_peak

class AdaptiveAlphaFusionAlgo:
    def __init__(self):
        self.data_engine = QuantitativeDataEngine()
        self.ml_zoo = MLModelZoo()
        self.assets = ['Gold', 'US30', 'NASDAQ']
        self.rl_agent = RLStrategicAgent(self.assets)
        self.risk_manager = RiskManagement()
        self.current_allocations = {asset: 'CASH' for asset in self.assets}
        
    def run_daily_analysis(self):
        """Main daily trading routine"""
        print("=== Adaptive Alpha Fusion Daily Analysis ===")
        
        # 1. Fetch and process data
        print("Fetching market data...")
        market_data = self.data_engine.fetch_market_data()
        
        # 2. ML Phase: Validate and rank models for each asset
        model_leaderboards = {}
        for asset in self.assets:
            print(f"\n--- {asset} ML Analysis ---")
            features = self.data_engine.create_technical_features(
                market_data[asset], asset
            )
            feature_data, target = self.ml_zoo.prepare_features_target(features)
            
            leaderboard = self.ml_zoo.validate_all_models(
                feature_data, target, feature_data.columns.tolist()
            )
            model_leaderboards[asset] = leaderboard
            print(f"Top model: {leaderboard.iloc[0]['model']} "
                  f"(Sharpe: {leaderboard.iloc[0]['sharpe_ratio']:.3f})")
        
        # 3. AI Phase: RL agent makes strategic allocation decisions
        print("\n--- AI Strategic Decision Making ---")
        current_prices = self.get_current_market_state(market_data)
        market_regime = self.analyze_market_regime(market_data)
        
        state = self.rl_agent.get_state(current_prices, market_regime)
        action_idx = self.rl_agent.get_action(state)
        new_allocations = self.rl_agent.decode_action(action_idx)
        
        # 4. Apply risk management
        final_allocations = self.apply_risk_management(new_allocations)
        
        # 5. Execute trades based on AI decision
        self.execute_portfolio_changes(final_allocations)
        
        # 6. Update RL agent with today's performance
        self.update_learning(market_data)
        
        return final_allocations, model_leaderboards
    
    def get_current_market_state(self, market_data):
        """Extract current price features for all assets"""
        current_state = {}
        for asset in self.assets:
            features = self.data_engine.create_technical_features(
                market_data[asset], asset
            )
            current_state[asset] = features.iloc[-1].to_dict()
        return current_state
    
    def analyze_market_regime(self, market_data):
        """Determine current market regime for AI agent"""
        # Calculate regime indicators
        vix_current = market_data['VIX']['Close'].iloc[-1]
        vix_avg = market_data['VIX']['Close'].mean()
        
        # Correlation between assets
        returns = pd.DataFrame({
            'Gold': market_data['Gold']['Close'].pct_change(),
            'US30': market_data['US30']['Close'].pct_change(), 
            'NASDAQ': market_data['NASDAQ']['Close'].pct_change()
        }).dropna()
        
        avg_correlation = returns.corr().mean().mean()
        
        # Trend strength (absolute average returns)
        trend_strength = np.abs(returns.mean()).mean() * 100
        
        # Recent momentum
        recent_momentum = (returns.iloc[-10:].mean() * 100).mean()
        
        return {
            'vix': vix_current,
            'trend_strength': trend_strength,
            'correlation': avg_correlation,
            'momentum': recent_momentum,
            'volatility_regime': 1 if vix_current > vix_avg else 0
        }
    
    def apply_risk_management(self, allocations):
        """Apply risk management rules to proposed allocations"""
        final_allocations = {}
        for asset, action in allocations.items():
            if self.risk_manager.validate_trade(asset, action, self.current_allocations):
                final_allocations[asset] = action
            else:
                final_allocations[asset] = 'CASH'  # Fallback to cash if risk limits breached
                print(f"Risk management override: {asset} moved to CASH")
                
        return final_allocations
    
    def execute_portfolio_changes(self, new_allocations):
        """Execute the AI-determined portfolio changes"""
        print("\n--- Portfolio Allocation ---")
        for asset, action in new_allocations.items():
            if action != self.current_allocations[asset]:
                print(f"{asset}: {self.current_allocations[asset]} → {action} [TRADE]")
            else:
                print(f"{asset}: {action} (No change)")
        
        self.current_allocations = new_allocations
    
    def update_learning(self, market_data):
        """Update RL agent with today's performance"""
        # Calculate daily portfolio returns
        portfolio_return = self.calculate_daily_portfolio_return(market_data)
        market_return = self.calculate_market_return(market_data)
        
        # Update drawdown tracking
        self.risk_manager.update_drawdown(self.rl_agent.portfolio_value * (1 + portfolio_return))
        
        # Get next state for RL update
        current_prices = self.get_current_market_state(market_data)
        market_regime = self.analyze_market_regime(market_data)
        next_state = self.rl_agent.get_state(current_prices, market_regime)
        
        # Reward and update
        reward = self.rl_agent.calculate_reward(
            portfolio_return, market_return, self.risk_manager.current_drawdown
        )
        
        # Update portfolio value
        self.rl_agent.portfolio_value *= (1 + portfolio_return)
        
        print(f"Daily Update - Portfolio Return: {portfolio_return:.4f}, "
              f"Market Return: {market_return:.4f}, Reward: {reward:.4f}")
        print(f"Portfolio Value: ${self.rl_agent.portfolio_value:,.2f}, "
              f"Drawdown: {self.risk_manager.current_drawdown:.2%}")
    
    def calculate_daily_portfolio_return(self, market_data):
        """Calculate portfolio return based on allocations"""
        total_return = 0
        for asset, action in self.current_allocations.items():
            asset_return = market_data[asset]['Close'].iloc[-1] / market_data[asset]['Close'].iloc[-2] - 1
            
            if action == 'LONG':
                total_return += asset_return
            elif action == 'SHORT':
                total_return -= asset_return
            # CASH contributes 0 return
        
        return total_return / len(self.assets)  # Equal weight
    
    def calculate_market_return(self, market_data):
        """Calculate average market return as benchmark"""
        returns = []
        for asset in self.assets:
            asset_return = market_data[asset]['Close'].iloc[-1] / market_data[asset]['Close'].iloc[-2] - 1
            returns.append(asset_return)
        
        return np.mean(returns)
    
    def run_backtest(self, periods=30):
        """Run a multi-period backtest simulation"""
        print("\n" + "="*60)
        print("RUNNING BACKTEST SIMULATION")
        print("="*60)
        
        for day in range(periods):
            print(f"\n--- Day {day + 1} ---")
            allocations, leaderboards = self.run_daily_analysis()
            
            # Print top model performance summary
            if day == periods - 1:  # Print final leaderboard
                print("\n" + "="*50)
                print("FINAL MODEL LEADERBOARD:")
                print("="*50)
                for asset in self.assets:
                    leaderboard = leaderboards[asset]
                    print(f"\n{asset}:")
                    for _, model in leaderboard.iterrows():
                        print(f"  {model['model']:20} Sharpe: {model['sharpe_ratio']:.3f} "
                              f"Accuracy: {model['accuracy']:.3f}")

# Run the algorithm
if __name__ == "__main__":
    # Initialize the algorithm
    algo = AdaptiveAlphaFusionAlgo()
    
    # Run single day analysis
    print("INITIAL ANALYSIS")
    print("="*50)
    allocations, leaderboards = algo.run_daily_analysis()
    
    print("\n" + "="*50)
    print("FINAL PORTFOLIO DECISIONS:")
    print("="*50)
    for asset, action in allocations.items():
        print(f"{asset}: {action}")
    
    # Run extended backtest
    algo.run_backtest(periods=10)# PROJECT
 Introduction to GitHub for Version Control
