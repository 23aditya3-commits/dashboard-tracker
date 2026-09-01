import nltk
import ssl
import os
import sys

# Handle SSL certificate issues (common on some systems)
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download NLTK data automatically
def ensure_nltk_data():
    """Ensure NLTK required data is downloaded"""
    nltk_data_dir = os.path.join(os.path.expanduser('~'), 'nltk_data')
    
    # Create directory if it doesn't exist
    if not os.path.exists(nltk_data_dir):
        os.makedirs(nltk_data_dir)
    
    # Add to NLTK path
    if nltk_data_dir not in nltk.data.path:
        nltk.data.path.append(nltk_data_dir)
    
    # Download required packages
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', download_dir=nltk_data_dir, quiet=True)
    
    try:
        nltk.data.find('sentiment/vader_lexicon')
    except LookupError:
        nltk.download('vader_lexicon', download_dir=nltk_data_dir, quiet=True)

ensure_nltk_data()

# Now import all other libraries
import streamlit as st
import pandas as pd
import yfinance as yf
import gspread
from oauth2client.service_account import ServiceAccountCredentials
import numpy as np
from datetime import datetime, timedelta
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
import json
import re
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
warnings.filterwarnings('ignore')

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Wealth Tracker", page_icon="💰")

SHEET_NAME = "Stock Portfolio"

# ---------------- SECTOR BENCHMARKS ----------------
SECTOR_BENCHMARKS = {
    'BANKING': {
        'pe_ratio': {'min': 5, 'max': 15, 'ideal': 10},
        'pb_ratio': {'min': 0.8, 'max': 2.5, 'ideal': 1.5},
        'roe': {'min': 12, 'max': 25, 'ideal': 18},
        'debt_to_equity': {'min': 0, 'max': 10, 'ideal': 5},
        'profit_margin': {'min': 20, 'max': 40, 'ideal': 30},
        'revenue_growth': {'min': 8, 'max': 20, 'ideal': 14},
        'earnings_growth': {'min': 10, 'max': 25, 'ideal': 18},
        'current_ratio': {'min': 1, 'max': 2, 'ideal': 1.5}
    },
    'FMCG': {
        'pe_ratio': {'min': 20, 'max': 50, 'ideal': 35},
        'pb_ratio': {'min': 5, 'max': 15, 'ideal': 10},
        'roe': {'min': 15, 'max': 35, 'ideal': 25},
        'debt_to_equity': {'min': 0, 'max': 1, 'ideal': 0.3},
        'profit_margin': {'min': 10, 'max': 25, 'ideal': 18},
        'revenue_growth': {'min': 8, 'max': 20, 'ideal': 14},
        'earnings_growth': {'min': 10, 'max': 22, 'ideal': 16},
        'current_ratio': {'min': 1.5, 'max': 3, 'ideal': 2}
    },
    'TECHNOLOGY': {
        'pe_ratio': {'min': 15, 'max': 40, 'ideal': 25},
        'pb_ratio': {'min': 3, 'max': 10, 'ideal': 6},
        'roe': {'min': 15, 'max': 30, 'ideal': 22},
        'debt_to_equity': {'min': 0, 'max': 1, 'ideal': 0.2},
        'profit_margin': {'min': 15, 'max': 35, 'ideal': 25},
        'revenue_growth': {'min': 10, 'max': 30, 'ideal': 20},
        'earnings_growth': {'min': 12, 'max': 32, 'ideal': 22},
        'current_ratio': {'min': 1.5, 'max': 3, 'ideal': 2.2}
    },
    'AUTO': {
        'pe_ratio': {'min': 10, 'max': 25, 'ideal': 17},
        'pb_ratio': {'min': 1.5, 'max': 4, 'ideal': 2.5},
        'roe': {'min': 10, 'max': 25, 'ideal': 18},
        'debt_to_equity': {'min': 0, 'max': 1.5, 'ideal': 0.5},
        'profit_margin': {'min': 5, 'max': 15, 'ideal': 10},
        'revenue_growth': {'min': 5, 'max': 20, 'ideal': 12},
        'earnings_growth': {'min': 6, 'max': 22, 'ideal': 14},
        'current_ratio': {'min': 1, 'max': 2, 'ideal': 1.5}
    },
    'PHARMA': {
        'pe_ratio': {'min': 15, 'max': 35, 'ideal': 25},
        'pb_ratio': {'min': 2, 'max': 6, 'ideal': 4},
        'roe': {'min': 12, 'max': 28, 'ideal': 20},
        'debt_to_equity': {'min': 0, 'max': 1, 'ideal': 0.3},
        'profit_margin': {'min': 10, 'max': 25, 'ideal': 18},
        'revenue_growth': {'min': 8, 'max': 25, 'ideal': 16},
        'earnings_growth': {'min': 10, 'max': 28, 'ideal': 18},
        'current_ratio': {'min': 1.5, 'max': 3, 'ideal': 2}
    },
    'OIL_GAS': {
        'pe_ratio': {'min': 5, 'max': 20, 'ideal': 12},
        'pb_ratio': {'min': 0.5, 'max': 2, 'ideal': 1.2},
        'roe': {'min': 8, 'max': 20, 'ideal': 14},
        'debt_to_equity': {'min': 0, 'max': 2, 'ideal': 0.8},
        'profit_margin': {'min': 5, 'max': 15, 'ideal': 10},
        'revenue_growth': {'min': 3, 'max': 15, 'ideal': 8},
        'earnings_growth': {'min': 4, 'max': 16, 'ideal': 10},
        'current_ratio': {'min': 1, 'max': 2, 'ideal': 1.4}
    },
    'METALS': {
        'pe_ratio': {'min': 5, 'max': 15, 'ideal': 10},
        'pb_ratio': {'min': 0.5, 'max': 2, 'ideal': 1.2},
        'roe': {'min': 8, 'max': 20, 'ideal': 14},
        'debt_to_equity': {'min': 0, 'max': 1.5, 'ideal': 0.6},
        'profit_margin': {'min': 5, 'max': 15, 'ideal': 10},
        'revenue_growth': {'min': 3, 'max': 15, 'ideal': 8},
        'earnings_growth': {'min': 4, 'max': 16, 'ideal': 10},
        'current_ratio': {'min': 1, 'max': 2, 'ideal': 1.4}
    },
    'REALTY': {
        'pe_ratio': {'min': 8, 'max': 25, 'ideal': 15},
        'pb_ratio': {'min': 0.5, 'max': 2, 'ideal': 1.2},
        'roe': {'min': 5, 'max': 18, 'ideal': 12},
        'debt_to_equity': {'min': 0.5, 'max': 3, 'ideal': 1.5},
        'profit_margin': {'min': 5, 'max': 15, 'ideal': 10},
        'revenue_growth': {'min': 5, 'max': 20, 'ideal': 12},
        'earnings_growth': {'min': 6, 'max': 22, 'ideal': 14},
        'current_ratio': {'min': 1, 'max': 2, 'ideal': 1.4}
    },
    'DEFAULT': {
        'pe_ratio': {'min': 10, 'max': 30, 'ideal': 20},
        'pb_ratio': {'min': 1, 'max': 5, 'ideal': 3},
        'roe': {'min': 10, 'max': 25, 'ideal': 18},
        'debt_to_equity': {'min': 0, 'max': 2, 'ideal': 0.8},
        'profit_margin': {'min': 5, 'max': 20, 'ideal': 12},
        'revenue_growth': {'min': 5, 'max': 20, 'ideal': 12},
        'earnings_growth': {'min': 6, 'max': 22, 'ideal': 14},
        'current_ratio': {'min': 1, 'max': 2.5, 'ideal': 1.8}
    }
}

# Map stock symbols to sectors (expand this as needed)
SYMBOL_SECTOR_MAP = {
    'RELIANCE': 'OIL_GAS',
    'TCS': 'TECHNOLOGY',
    'INFY': 'TECHNOLOGY',
    'HDFCBANK': 'BANKING',
    'ICICIBANK': 'BANKING',
    'KOTAKBANK': 'BANKING',
    'AXISBANK': 'BANKING',
    'SBIN': 'BANKING',
    'YESBANK': 'BANKING',
    'ITC': 'FMCG',
    'HINDUNILVR': 'FMCG',
    'NESTLEIND': 'FMCG',
    'BRITANNIA': 'FMCG',
    'TITAN': 'FMCG',
    'MARUTI': 'AUTO',
    'TATAMOTORS': 'AUTO',
    'BAJAJ-AUTO': 'AUTO',
    'SUNPHARMA': 'PHARMA',
    'DRREDDY': 'PHARMA',
    'CIPLA': 'PHARMA',
    'ONGC': 'OIL_GAS',
    'TATASTEEL': 'METALS',
    'JSWSTEEL': 'METALS',
    'HINDALCO': 'METALS',
    'DLF': 'REALTY',
    'GODREJCP': 'REALTY',
    'WIPRO': 'TECHNOLOGY',
    'HCLTECH': 'TECHNOLOGY',
    'TECHM': 'TECHNOLOGY',
    'LT': 'DEFAULT',
    'ASIANPAINT': 'FMCG',
    'ULTRACEMCO': 'DEFAULT',
    'M&M': 'AUTO',
    'TATAELXSI': 'TECHNOLOGY',
    'COALINDIA': 'METALS',
    'POWERGRID': 'DEFAULT',
    'NTPC': 'DEFAULT',
}

# ---------------- GOOGLE SHEETS ----------------
@st.cache_resource
def connect_sheets():
    scope = [
        "https://spreadsheets.google.com/feeds",
        "https://www.googleapis.com/auth/drive"
    ]

    creds = ServiceAccountCredentials.from_json_keyfile_dict(
        st.secrets["google"], scope
    )

    client = gspread.authorize(creds)
    spreadsheet = client.open(SHEET_NAME)

    return {
        "stocks": spreadsheet.worksheet("Stocks"),
        "mf": spreadsheet.worksheet("MutualFunds"),
        "gold": spreadsheet.worksheet("Gold"),
        "fd": spreadsheet.worksheet("FD")
    }

# ---------------- PRICE FETCH ----------------
@st.cache_data(ttl=300)
def get_ltp(symbol):
    try:
        symbol = symbol.replace("NSE:", "").replace("-EQ", ".NS")
        ticker = yf.Ticker(symbol)
        return float(ticker.history(period="1d")["Close"].iloc[-1])
    except:
        return 0

@st.cache_data(ttl=3600)
def get_fundamental_data(symbol):
    """Fetch fundamental metrics for analysis"""
    try:
        symbol = symbol.replace("NSE:", "").replace("-EQ", ".NS")
        ticker = yf.Ticker(symbol)
        info = ticker.info
        
        metrics = {
            'pe_ratio': info.get('trailingPE', 0),
            'pb_ratio': info.get('priceToBook', 0),
            'roe': info.get('returnOnEquity', 0),
            'debt_to_equity': info.get('debtToEquity', 0),
            'current_ratio': info.get('currentRatio', 0),
            'profit_margin': info.get('profitMargins', 0),
            'revenue_growth': info.get('revenueGrowth', 0),
            'earnings_growth': info.get('earningsGrowth', 0),
            'sector': info.get('sector', 'Unknown'),
            'industry': info.get('industry', 'Unknown'),
            'market_cap': info.get('marketCap', 0),
            'dividend_yield': info.get('dividendYield', 0),
            'rsi': None,
            'volume': info.get('volume', 0),
            'avg_volume': info.get('averageVolume', 0)
        }
        
        # Calculate RSI
        hist = ticker.history(period="1mo")
        if len(hist) > 14:
            delta = hist['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            metrics['rsi'] = 100 - (100 / (1 + rs.iloc[-1]))
        
        return metrics
    except:
        return None

@st.cache_data(ttl=3600)
def get_technical_indicators(symbol):
    """Calculate technical indicators"""
    try:
        symbol = symbol.replace("NSE:", "").replace("-EQ", ".NS")
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="6mo")
        
        if len(hist) < 50:
            return None
            
        close = hist['Close']
        
        # Moving averages
        sma_20 = close.rolling(20).mean().iloc[-1]
        sma_50 = close.rolling(50).mean().iloc[-1]
        sma_200 = close.rolling(200).mean().iloc[-1] if len(close) > 200 else None
        
        # Volume indicators
        avg_volume = hist['Volume'].mean()
        current_volume = hist['Volume'].iloc[-1]
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0
        
        # Price position relative to averages
        current_price = close.iloc[-1]
        price_vs_sma50 = ((current_price - sma_50) / sma_50) * 100 if sma_50 else 0
        
        # Volatility
        returns = close.pct_change().dropna()
        volatility = returns.std() * (252 ** 0.5)
        
        return {
            'sma_20': sma_20,
            'sma_50': sma_50,
            'sma_200': sma_200,
            'volume_ratio': volume_ratio,
            'price_vs_sma50': price_vs_sma50,
            'volatility': volatility
        }
    except:
        return None

# ---------------- NEWS SENTIMENT ANALYZER ----------------
class NewsSentimentAnalyzer:
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
        self.news_cache = {}
        
    def get_news_for_stock(self, symbol, days=7):
        """Fetch news for a stock and analyze sentiment"""
        try:
            # Clean symbol
            clean_symbol = symbol.replace('.NS', '').replace('NSE:', '')
            
            # Yahoo Finance news
            yahoo_news = self._get_yahoo_news(clean_symbol)
            
            # Google News RSS
            google_news = self._get_google_news(clean_symbol)
            
            # Combine all news
            all_news = yahoo_news + google_news
            
            if not all_news:
                return None
            
            # Analyze sentiment for each news item
            analyzed_news = []
            for news in all_news:
                sentiment = self._analyze_text(news['title'] + " " + news.get('description', ''))
                news['sentiment'] = sentiment
                analyzed_news.append(news)
            
            # Calculate overall sentiment
            if analyzed_news:
                overall_sentiment = np.mean([n['sentiment']['compound'] for n in analyzed_news])
                sentiment_score = (overall_sentiment + 1) * 50
                
                positive = sum(1 for n in analyzed_news if n['sentiment']['compound'] > 0.05)
                negative = sum(1 for n in analyzed_news if n['sentiment']['compound'] < -0.05)
                neutral = len(analyzed_news) - positive - negative
                
                return {
                    'sentiment_score': sentiment_score,
                    'sentiment_label': 'Positive' if sentiment_score > 60 else 'Negative' if sentiment_score < 40 else 'Neutral',
                    'positive_count': positive,
                    'negative_count': negative,
                    'neutral_count': neutral,
                    'total_news': len(analyzed_news),
                    'top_news': analyzed_news[:3],
                    'summary': self._generate_sentiment_summary(analyzed_news)
                }
            
            return None
            
        except Exception as e:
            return None
    
    def _get_yahoo_news(self, symbol):
        """Get news from Yahoo Finance"""
        try:
            ticker = yf.Ticker(symbol + ".NS")
            news = ticker.news
            
            if not news:
                return []
            
            return [{
                'title': n.get('title', ''),
                'description': n.get('summary', ''),
                'link': n.get('link', ''),
                'source': 'Yahoo Finance',
                'timestamp': datetime.fromtimestamp(n.get('providerPublishTime', 0))
            } for n in news[:5]]
            
        except:
            return []
    
    def _get_google_news(self, symbol):
        """Get news from Google News RSS"""
        try:
            url = f"https://news.google.com/rss/search?q={symbol}+stock"
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                import xml.etree.ElementTree as ET
                root = ET.fromstring(response.content)
                
                news_items = []
                for item in root.findall('.//item')[:5]:
                    title = item.find('title').text if item.find('title') is not None else ''
                    description = item.find('description').text if item.find('description') is not None else ''
                    link = item.find('link').text if item.find('link') is not None else ''
                    
                    news_items.append({
                        'title': title,
                        'description': description,
                        'link': link,
                        'source': 'Google News',
                        'timestamp': datetime.now()
                    })
                
                return news_items
            
            return []
            
        except:
            return []
    
    def _analyze_text(self, text):
        """Analyze sentiment of text using VADER"""
        if not text:
            return {'compound': 0, 'pos': 0, 'neu': 1, 'neg': 0}
        
        text = re.sub(r'[^\w\s]', '', text)
        sentiment = self.analyzer.polarity_scores(text)
        return sentiment
    
    def _generate_sentiment_summary(self, news_items):
        """Generate a summary based on sentiment analysis"""
        if not news_items:
            return "No news available"
        
        pos_count = sum(1 for n in news_items if n['sentiment']['compound'] > 0.05)
        neg_count = sum(1 for n in news_items if n['sentiment']['compound'] < -0.05)
        total = len(news_items)
        
        if pos_count > total * 0.6:
            return "Mostly positive news flow. Market sentiment is bullish."
        elif neg_count > total * 0.6:
            return "Mostly negative news flow. Market sentiment is bearish."
        else:
            return "Mixed sentiment. News flow is neutral overall."

# ---------------- PORTFOLIO ANALYZER ----------------
class PortfolioAnalyzer:
    def __init__(self):
        self.sentiment_analyzer = NewsSentimentAnalyzer()
        self.fundamental_weights = {
            'pe_ratio': 0.15,
            'pb_ratio': 0.10,
            'roe': 0.20,
            'debt_to_equity': 0.15,
            'current_ratio': 0.10,
            'profit_margin': 0.15,
            'revenue_growth': 0.20,
            'earnings_growth': 0.20,
            'dividend_yield': 0.05
        }
        
    def get_sector_for_symbol(self, symbol):
        """Get sector for a symbol"""
        clean_symbol = symbol.replace('.NS', '').replace('NSE:', '')
        
        if clean_symbol in SYMBOL_SECTOR_MAP:
            return SYMBOL_SECTOR_MAP[clean_symbol]
        
        if 'BANK' in clean_symbol or clean_symbol.endswith('BANK'):
            return 'BANKING'
        elif 'TECH' in clean_symbol or 'INF' in clean_symbol:
            return 'TECHNOLOGY'
        elif 'PHARMA' in clean_symbol or 'DR' in clean_symbol:
            return 'PHARMA'
        elif 'AUTO' in clean_symbol:
            return 'AUTO'
        elif 'OIL' in clean_symbol or 'GAS' in clean_symbol:
            return 'OIL_GAS'
        
        return 'DEFAULT'
    
    def get_sector_benchmarks(self, sector):
        """Get benchmarking values for a sector"""
        return SECTOR_BENCHMARKS.get(sector, SECTOR_BENCHMARKS['DEFAULT'])
    
    def score_metric(self, value, benchmarks, metric_name):
        """Score a metric based on sector benchmarks"""
        if value is None or value == 0:
            return 50
        
        bench = benchmarks.get(metric_name)
        if not bench:
            return 50
        
        min_val = bench['min']
        max_val = bench['max']
        ideal_val = bench['ideal']
        
        lower_is_better = metric_name in ['pe_ratio', 'pb_ratio', 'debt_to_equity']
        
        if lower_is_better:
            if value <= ideal_val:
                return 90
            elif value <= max_val:
                return 90 - (40 * (value - ideal_val) / (max_val - ideal_val))
            else:
                return max(30, 50 - (20 * (value - max_val) / max_val))
        else:
            if value >= ideal_val:
                return 90
            elif value >= min_val:
                return 50 + (40 * (value - min_val) / (ideal_val - min_val))
            else:
                return max(30, 50 - (20 * (min_val - value) / min_val))
    
    def analyze_stock(self, symbol, current_price, avg_price, qty, invested_amount):
        """Comprehensive analysis of a single stock"""
        fundamental = get_fundamental_data(symbol)
        technical = get_technical_indicators(symbol)
        
        if not fundamental:
            return None
        
        sector = self.get_sector_for_symbol(symbol)
        benchmarks = self.get_sector_benchmarks(sector)
        
        current_value = qty * current_price
        unrealized_pnl = current_value - invested_amount
        returns_pct = ((current_price - avg_price) / avg_price) * 100
        
        # Sector-adjusted fundamental scores
        fund_scores = {}
        for metric, weight in self.fundamental_weights.items():
            value = fundamental.get(metric, 0)
            if metric == 'roe':
                value = value * 100 if value else 0
            elif metric == 'profit_margin':
                value = value * 100 if value else 0
            elif metric == 'revenue_growth':
                value = value * 100 if value else 0
            elif metric == 'earnings_growth':
                value = value * 100 if value else 0
            
            score = self.score_metric(value, benchmarks, metric)
            fund_scores[metric] = score
        
        # Weighted fundamental score
        fund_score = sum(fund_scores.get(m, 50) * self.fundamental_weights.get(m, 0.1) 
                        for m in self.fundamental_weights.keys())
        fund_score = min(100, max(0, fund_score))
        
        # Technical score
        tech_score = self._calculate_technical_score(technical, current_price)
        
        # News sentiment
        news_analysis = self.sentiment_analyzer.get_news_for_stock(symbol)
        sentiment_score = news_analysis['sentiment_score'] if news_analysis else 50
        
        # Overall health score
        health_score = (fund_score * 0.4 + tech_score * 0.3 + sentiment_score * 0.3)
        
        # Generate recommendation
        recommendation = self._generate_recommendation(
            health_score, 
            returns_pct,
            fundamental,
            technical,
            current_value,
            invested_amount,
            news_analysis
        )
        
        return {
            'symbol': symbol,
            'current_price': current_price,
            'avg_price': avg_price,
            'qty': qty,
            'current_value': current_value,
            'invested_amount': invested_amount,
            'unrealized_pnl': unrealized_pnl,
            'returns_pct': returns_pct,
            'health_score': health_score,
            'fundamental_score': fund_score,
            'technical_score': tech_score,
            'sentiment_score': sentiment_score,
            'fundamental': fundamental,
            'technical': technical,
            'news': news_analysis,
            'recommendation': recommendation,
            'sector': sector,
            'sector_benchmarks': benchmarks,
            'pe_ratio': fundamental.get('pe_ratio', 0),
            'roe': fundamental.get('roe', 0) * 100 if fundamental.get('roe') else 0,
            'debt_to_equity': fundamental.get('debt_to_equity', 0),
            'profit_margin': fundamental.get('profit_margin', 0) * 100 if fundamental.get('profit_margin') else 0
        }
    
    def _calculate_technical_score(self, technical, current_price):
        """Calculate technical health score"""
        if not technical:
            return 50
            
        score = 50
        
        pvsma = technical.get('price_vs_sma50', 0)
        if -5 < pvsma < 5:
            score += 10
        elif pvsma < -10:
            score -= 10
        elif pvsma > 20:
            score += 5
        
        volume_ratio = technical.get('volume_ratio', 1)
        if volume_ratio > 1.5:
            score += 5
        
        vol = technical.get('volatility', 0)
        if vol < 0.2:
            score += 5
        elif vol > 0.4:
            score -= 5
        
        return min(100, max(0, score))
    
    def _generate_recommendation(self, health_score, returns_pct, fundamental, technical, 
                                 current_value, invested, news_analysis):
        """Generate action recommendation with sentiment consideration"""
        if health_score >= 70:
            if returns_pct > 50:
                return {
                    'action': '🟢 STRONG HOLD',
                    'priority': 'Low',
                    'reason': 'Excellent fundamentals and strong performance. Sentiment is positive. Continue holding for long-term growth.',
                    'news_impact': self._get_news_impact(news_analysis)
                }
            elif returns_pct > 20:
                return {
                    'action': '🟢 HOLD',
                    'priority': 'Low',
                    'reason': 'Healthy stock with moderate returns. Good for long-term portfolio.',
                    'news_impact': self._get_news_impact(news_analysis)
                }
            else:
                return {
                    'action': '🟢 ACCUMULATE',
                    'priority': 'Low',
                    'reason': 'Excellent fundamentals. Current price may be undervalued. Consider accumulating more.',
                    'news_impact': self._get_news_impact(news_analysis)
                }
        
        elif health_score >= 50:
            if news_analysis and news_analysis['sentiment_label'] == 'Negative':
                return {
                    'action': '🔴 SELL ON STRENGTH',
                    'priority': 'High',
                    'reason': 'Weak fundamentals combined with negative news sentiment. Consider reducing position.',
                    'news_impact': 'Negative news outweighs fundamentals. Immediate action recommended.'
                }
            elif returns_pct < -15:
                return {
                    'action': '🟡 REVIEW',
                    'priority': 'Medium',
                    'reason': 'Weakening fundamentals. Monitor quarterly results and news flow. Consider partial exit if no improvement.',
                    'news_impact': self._get_news_impact(news_analysis)
                }
            else:
                return {
                    'action': '🟡 HOLD & MONITOR',
                    'priority': 'Medium',
                    'reason': 'Mixed signals. Hold for now but watch for next earnings report and news developments.',
                    'news_impact': self._get_news_impact(news_analysis)
                }
        
        else:
            if news_analysis and news_analysis['sentiment_label'] == 'Negative':
                return {
                    'action': '🔴 IMMEDIATE SELL',
                    'priority': 'High',
                    'reason': 'Poor fundamentals and negative news. Risk of further downside. Exit immediately.',
                    'news_impact': 'Negative news confirms weak fundamentals. Immediate action advised.'
                }
            elif returns_pct < -20:
                return {
                    'action': '🔴 SELL',
                    'priority': 'High',
                    'reason': 'Poor fundamentals and significant losses. Consider selling and rotating capital to better opportunities.',
                    'news_impact': self._get_news_impact(news_analysis)
                }
            elif returns_pct < -10:
                return {
                    'action': '🔴 PARTIAL SELL',
                    'priority': 'High',
                    'reason': 'Weak fundamentals. Consider reducing position to minimize further downside.',
                    'news_impact': self._get_news_impact(news_analysis)
                }
            else:
                return {
                    'action': '🔴 SELL',
                    'priority': 'Medium',
                    'reason': 'Poor fundamentals. Better opportunities elsewhere. Consider exiting.',
                    'news_impact': self._get_news_impact(news_analysis)
                }
    
    def _get_news_impact(self, news_analysis):
        """Get news impact description"""
        if not news_analysis:
            return "No news available for analysis"
        
        if news_analysis['sentiment_score'] > 60:
            return f"Positive news sentiment ({news_analysis['positive_count']} positive, {news_analysis['negative_count']} negative articles)"
        elif news_analysis['sentiment_score'] < 40:
            return f"Negative news sentiment ({news_analysis['negative_count']} negative, {news_analysis['positive_count']} positive articles)"
        else:
            return f"Neutral news sentiment ({news_analysis['total_news']} articles analyzed)"

def generate_portfolio_report(analyzed_stocks):
    """Generate comprehensive portfolio report"""
    if not analyzed_stocks:
        return None
        
    total_value = sum(s['current_value'] for s in analyzed_stocks)
    total_invested = sum(s['invested_amount'] for s in analyzed_stocks)
    total_pnl = total_value - total_invested
    total_returns = (total_pnl / total_invested) * 100 if total_invested > 0 else 0
    
    sector_allocation = {}
    for stock in analyzed_stocks:
        sector = stock['sector']
        value = stock['current_value']
        sector_allocation[sector] = sector_allocation.get(sector, 0) + value
    
    recommendations = {
        'STRONG HOLD': [],
        'HOLD': [],
        'ACCUMULATE': [],
        'HOLD & MONITOR': [],
        'REVIEW': [],
        'PARTIAL SELL': [],
        'SELL': [],
        'SELL ON STRENGTH': [],
        'IMMEDIATE SELL': []
    }
    
    for stock in analyzed_stocks:
        rec = stock['recommendation']
        action = rec['action'].replace('🟢', '').replace('🟡', '').replace('🔴', '').strip()
        
        if 'IMMEDIATE SELL' in action:
            recommendations['IMMEDIATE SELL'].append(stock)
        elif 'SELL ON STRENGTH' in action:
            recommendations['SELL ON STRENGTH'].append(stock)
        elif 'SELL' in action:
            recommendations['SELL'].append(stock)
        elif 'PARTIAL SELL' in action:
            recommendations['PARTIAL SELL'].append(stock)
        elif 'REVIEW' in action:
            recommendations['REVIEW'].append(stock)
        elif 'HOLD & MONITOR' in action:
            recommendations['HOLD & MONITOR'].append(stock)
        elif 'ACCUMULATE' in action:
            recommendations['ACCUMULATE'].append(stock)
        elif 'STRONG HOLD' in action:
            recommendations['STRONG HOLD'].append(stock)
        else:
            recommendations['HOLD'].append(stock)
    
    return {
        'total_value': total_value,
        'total_invested': total_invested,
        'total_pnl': total_pnl,
        'total_returns': total_returns,
        'sector_allocation': sector_allocation,
        'recommendations': recommendations,
        'analyzed_stocks': analyzed_stocks
    }

# ---------------- STOCK FUNCTIONS ----------------
def load_stock_data():
    sheet = connect_sheets()["stocks"]
    return pd.DataFrame(sheet.get_all_records())

def add_stock(symbol, qty, price, tax):
    sheet = connect_sheets()["stocks"]
    records = sheet.get_all_records()

    for i, row in enumerate(records):
        if row["Stock"] == symbol:
            new_qty = row["Qty"] + qty
            new_avg = ((row["Qty"] * row["Avg Price"]) + (qty * price)) / new_qty
            invested = new_qty * new_avg

            sheet.update(f"B{i+2}:D{i+2}", [[new_qty, new_avg, invested]])
            return

    sheet.append_row([symbol, qty, price, qty * price, 0, 0, tax])

# ---------------- MAIN APP ----------------
def main():
    # ---------------- TABS ----------------
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "💼 Net Worth",
        "📈 Stocks",
        "🤖 AI Analysis",
        "📊 Mutual Funds",
        "🥇 Gold/Silver",
        "🏦 FD/RD/PF"
    ])

    # =========================================================
    # 💼 TAB 1: NET WORTH
    # =========================================================
    with tab1:
        st.title("💼 Net Worth Dashboard")

        stock_df = load_stock_data()
        stock_total = 0

        if not stock_df.empty:
            for _, row in stock_df.iterrows():
                ltp = get_ltp(row["Stock"])
                stock_total += row["Qty"] * ltp

        mf_sheet = connect_sheets()["mf"]
        mf_df = pd.DataFrame(mf_sheet.get_all_records())
        mf_total = mf_df["Value"].sum() if not mf_df.empty else 0

        gold_sheet = connect_sheets()["gold"]
        gold_df = pd.DataFrame(gold_sheet.get_all_records())
        gold_total = gold_df["Value"].sum() if not gold_df.empty else 0

        fd_sheet = connect_sheets()["fd"]
        fd_df = pd.DataFrame(fd_sheet.get_all_records())
        fd_total = fd_df["Value"].sum() if not fd_df.empty else 0

        total = stock_total + mf_total + gold_total + fd_total

        st.metric("🔥 Total Net Worth", f"₹{total:,.2f}")

        col1, col2, col3 = st.columns(3)
        col1.metric("📈 Stocks", f"₹{stock_total:,.2f}")
        col2.metric("📊 Mutual Funds", f"₹{mf_total:,.2f}")
        col3.metric("🥇 Gold/Silver", f"₹{gold_total:,.2f}")

    # =========================================================
    # 📈 TAB 2: STOCKS
    # =========================================================
    with tab2:
        st.title("📈 Stocks & ETF")

        st.subheader("➕ Add / SIP Investment")

        c1, c2, c3, c4 = st.columns(4)
        symbol = c1.text_input("Stock Symbol (e.g., RELIANCE, TCS)")
        qty = c2.number_input("Qty", min_value=1, step=1)
        price = c3.number_input("Buy Price (₹)", min_value=0.0, step=0.5)
        tax = c4.number_input("Tax (₹)", value=0.0, step=0.5)

        if st.button("Add / SIP"):
            if symbol:
                add_stock(symbol.upper(), qty, price, tax)
                st.success("✅ Updated successfully!")
                st.balloons()
            else:
                st.error("⚠️ Please enter stock symbol")

        df = load_stock_data()

        if not df.empty:
            ltp, value, pnl = [], [], []
            total = 0

            for _, row in df.iterrows():
                l = get_ltp(row["Stock"])
                v = row["Qty"] * l
                p = v - row["Invested"] - row["Tax"]

                ltp.append(l)
                value.append(v)
                pnl.append(p)

                total += v

            df["LTP"] = ltp
            df["Value"] = value
            df["P&L"] = pnl

            display_df = df.copy()
            display_df["LTP"] = display_df["LTP"].apply(lambda x: f"₹{x:,.2f}")
            display_df["Value"] = display_df["Value"].apply(lambda x: f"₹{x:,.2f}")
            display_df["P&L"] = display_df["P&L"].apply(lambda x: f"₹{x:,.2f}")
            display_df["Invested"] = display_df["Invested"].apply(lambda x: f"₹{x:,.2f}")
            display_df["Avg Price"] = display_df["Avg Price"].apply(lambda x: f"₹{x:,.2f}")

            st.dataframe(display_df, use_container_width=True)
            st.success(f"💰 Total Portfolio Value: ₹{total:,.2f}")

            if st.button("🤖 Run AI Analysis on Portfolio", use_container_width=True):
                st.session_state['run_analysis'] = True
                st.rerun()

    # =========================================================
    # 🤖 TAB 3: AI ANALYSIS
    # =========================================================
    with tab3:
        st.title("🤖 AI-Powered Portfolio Analysis")
        st.markdown("**Smart recommendations based on fundamentals, technicals, news sentiment, and sector-specific benchmarks**")
        
        if 'run_analysis' not in st.session_state:
            st.session_state['run_analysis'] = False
            
        if not st.session_state.get('run_analysis', False):
            st.info("📊 Click 'Run AI Analysis' in the Stocks tab to analyze your portfolio")
            st.stop()
            
        with st.spinner("🔍 Analyzing your portfolio... This may take a moment."):
            df = load_stock_data()
            
            if df.empty:
                st.warning("⚠️ No stocks in portfolio. Add some stocks first!")
                st.stop()
            
            analyzer = PortfolioAnalyzer()
            analyzed_stocks = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, (_, row) in enumerate(df.iterrows()):
                status_text.text(f"Analyzing {row['Stock']}... ({idx+1}/{len(df)})")
                progress_bar.progress((idx + 1) / len(df))
                
                ltp = get_ltp(row["Stock"])
                analysis = analyzer.analyze_stock(
                    row["Stock"],
                    ltp,
                    row["Avg Price"],
                    row["Qty"],
                    row["Invested"]
                )
                if analysis:
                    analyzed_stocks.append(analysis)
            
            status_text.text("✅ Analysis complete!")
            report = generate_portfolio_report(analyzed_stocks)
            
            if not report:
                st.error("❌ Could not analyze stocks. Please check internet connection.")
                st.stop()
            
            # Portfolio Summary
            st.subheader("📊 Portfolio Summary")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Value", f"₹{report['total_value']:,.2f}")
            with col2:
                st.metric("Total Invested", f"₹{report['total_invested']:,.2f}")
            with col3:
                st.metric("P&L", f"₹{report['total_pnl']:,.2f}", 
                         delta=f"{report['total_returns']:.2f}%")
            with col4:
                avg_health = np.mean([s['health_score'] for s in analyzed_stocks])
                st.metric("Avg Health Score", f"{avg_health:.1f}/100")
            
            # Sector Allocation
            st.subheader("🏢 Sector Allocation")
            sector_df = pd.DataFrame({
                'Sector': list(report['sector_allocation'].keys()),
                'Value': list(report['sector_allocation'].values())
            })
            sector_df['Percentage'] = (sector_df['Value'] / report['total_value'] * 100).round(2)
            st.dataframe(sector_df, use_container_width=True)
            
            # Recommendations by Priority
            st.subheader("🎯 AI Recommendations")
            
            # High Priority - Sell/Immediate Action
            high_priority = []
            for action in ['IMMEDIATE SELL', 'SELL ON STRENGTH', 'SELL', 'PARTIAL SELL']:
                high_priority.extend(report['recommendations'][action])
            
            if high_priority:
                st.warning("🔴 HIGH PRIORITY - Action Recommended")
                sell_data = []
                for stock in high_priority:
                    sell_data.append({
                        'Stock': stock['symbol'],
                        'Current Value': f"₹{stock['current_value']:,.2f}",
                        'Returns': f"{stock['returns_pct']:.1f}%",
                        'Health Score': f"{stock['health_score']:.1f}",
                        'Action': stock['recommendation']['action'],
                        'Reason': stock['recommendation']['reason'],
                        'News Impact': stock['recommendation'].get('news_impact', 'N/A')
                    })
                st.dataframe(pd.DataFrame(sell_data), use_container_width=True)
            
            # Medium Priority - Review/Monitor
            medium_priority = []
            for action in ['REVIEW', 'HOLD & MONITOR']:
                medium_priority.extend(report['recommendations'][action])
            
            if medium_priority:
                st.info("🟡 MEDIUM PRIORITY - Monitor Closely")
                review_data = []
                for stock in medium_priority:
                    review_data.append({
                        'Stock': stock['symbol'],
                        'Current Value': f"₹{stock['current_value']:,.2f}",
                        'Returns': f"{stock['returns_pct']:.1f}%",
                        'Health Score': f"{stock['health_score']:.1f}",
                        'Action': stock['recommendation']['action'],
                        'Reason': stock['recommendation']['reason'],
                        'News Impact': stock['recommendation'].get('news_impact', 'N/A')
                    })
                st.dataframe(pd.DataFrame(review_data), use_container_width=True)
            
            # Low Priority - Hold/Accumulate
            low_priority = []
            for action in ['STRONG HOLD', 'HOLD', 'ACCUMULATE']:
                low_priority.extend(report['recommendations'][action])
            
            if low_priority:
                st.success("🟢 LOW PRIORITY - Hold/Accumulate")
                hold_data = []
                for stock in low_priority:
                    hold_data.append({
                        'Stock': stock['symbol'],
                        'Current Value': f"₹{stock['current_value']:,.2f}",
                        'Returns': f"{stock['returns_pct']:.1f}%",
                        'Health Score': f"{stock['health_score']:.1f}",
                        'Action': stock['recommendation']['action'],
                        'News Impact': stock['recommendation'].get('news_impact', 'N/A')
                    })
                st.dataframe(pd.DataFrame(hold_data), use_container_width=True)
            
            # Detailed Analysis
            st.subheader("📋 Detailed Stock Analysis with Sentiment")
            detail_data = []
            for stock in analyzed_stocks:
                news_sentiment = stock.get('news', {})
                detail_data.append({
                    'Stock': stock['symbol'],
                    'Price': f"₹{stock['current_price']:,.2f}",
                    'Returns': f"{stock['returns_pct']:.1f}%",
                    'Health': f"{stock['health_score']:.0f}",
                    'Sector': stock['sector'],
                    'P/E': f"{stock['pe_ratio']:.1f}",
                    'ROE': f"{stock['roe']:.1f}%",
                    'Sentiment': f"{news_sentiment.get('sentiment_label', 'N/A')} ({stock['sentiment_score']:.0f})",
                    'News': news_sentiment.get('total_news', 0),
                    'Action': stock['recommendation']['action']
                })
            
            st.dataframe(pd.DataFrame(detail_data), use_container_width=True)
            
            # News Section
            st.subheader("📰 News Sentiment Summary")
            for stock in analyzed_stocks:
                news = stock.get('news')
                if news:
                    with st.expander(f"📰 {stock['symbol']} - {news['sentiment_label']} Sentiment ({news['total_news']} articles)"):
                        st.write(f"**Sentiment Score:** {news['sentiment_score']:.1f}/100")
                        st.write(f"**Summary:** {news['summary']}")
                        st.write(f"**Positive:** {news['positive_count']} | **Negative:** {news['negative_count']} | **Neutral:** {news['neutral_count']}")
                        
                        if news.get('top_news'):
                            st.write("**Top News:**")
                            for n in news['top_news']:
                                sentiment_emoji = "🟢" if n['sentiment']['compound'] > 0.05 else "🔴" if n['sentiment']['compound'] < -0.05 else "⚪"
                                st.write(f"{sentiment_emoji} {n['title'][:100]}... ({n['source']})")
            
            if st.button("🔄 Clear Analysis", use_container_width=True):
                st.session_state['run_analysis'] = False
                st.rerun()

    # =========================================================
    # 📊 TAB 4: MUTUAL FUNDS
    # =========================================================
    with tab4:
        st.title("📊 Mutual Funds")
        st.info("💡 Add MF logic similar to stocks (NAV-based)")
        
        mf_sheet = connect_sheets()["mf"]
        mf_df = pd.DataFrame(mf_sheet.get_all_records())
        if not mf_df.empty:
            st.dataframe(mf_df, use_container_width=True)
        else:
            st.info("No mutual funds added yet")

    # =========================================================
    # 🥇 TAB 5: GOLD
    # =========================================================
    with tab5:
        st.title("🥇 Gold & Silver")
        st.info("💡 Store grams + price in sheet")
        
        gold_sheet = connect_sheets()["gold"]
        gold_df = pd.DataFrame(gold_sheet.get_all_records())
        if not gold_df.empty:
            st.dataframe(gold_df, use_container_width=True)
        else:
            st.info("No gold/silver holdings yet")

    # =========================================================
    # 🏦 TAB 6: FD
    # =========================================================
    with tab6:
        st.title("🏦 FD / RD / PF")
        st.info("💡 Store bank-wise entries in sheet")
        
        fd_sheet = connect_sheets()["fd"]
        fd_df = pd.DataFrame(fd_sheet.get_all_records())
        if not fd_df.empty:
            st.dataframe(fd_df, use_container_width=True)
        else:
            st.info("No FD/RD/PF entries yet")

if __name__ == "__main__":
    main()
