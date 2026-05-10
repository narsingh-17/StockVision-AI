import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
import feedparser
import numpy as np

from datetime import datetime
from sklearn.linear_model import LinearRegression

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="StockVision AI",
    page_icon="📈",
    layout="wide"
)



# =========================================================
# TITLE
# =========================================================

st.title("📈 StockVision AI Dashboard")
st.markdown("### Real-Time Stock Market Analytics Platform")

# =========================================================
# BANNER IMAGE
# =========================================================

st.image(
    "https://images.unsplash.com/photo-1611974789855-9c2a0a7236a3",
    use_container_width=True
)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("📌 Stock Selection")

stocks = {
    "Apple": "AAPL",
    "Tesla": "TSLA",
    "Amazon": "AMZN",
    "Google": "GOOGL",
    "Microsoft": "MSFT",
    "NVIDIA": "NVDA",
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD"
}

company_domains = {
    "Apple": "apple.com",
    "Tesla": "tesla.com",
    "Amazon": "amazon.com",
    "Google": "google.com",
    "Microsoft": "microsoft.com",
    "NVIDIA": "nvidia.com",
    "Bitcoin": "bitcoin.org",
    "Ethereum": "ethereum.org"
}

selected_company = st.sidebar.selectbox(
    "Choose Company",
    list(stocks.keys())
)

ticker = stocks[selected_company]

# =========================================================
# COMPANY WEBSITE
# =========================================================

company_domain = company_domains[selected_company]

st.sidebar.markdown(
    f"[🌐 Visit {selected_company} Website](https://{company_domain})"
)

# =========================================================
# TIME PERIOD
# =========================================================

period = st.sidebar.selectbox(
    "Select Time Period",
    ["1mo", "3mo", "6mo", "1y", "5y"]
)

# =========================================================
# THEME
# =========================================================


theme = st.sidebar.radio(
    "Select Theme",
    ["Dark", "Light"]
)

# mediya
st.sidebar.link_button("🐙 GitHub", "https://github.com/narsingh-17")
st.sidebar.link_button("💼 LinkedIn", "https://www.linkedin.com/in/%20nar-singh17")

plot_theme = "plotly_dark" if theme == "Dark" else "plotly_white"

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data(ticker, period):

    stock_data = yf.download(
        ticker,
        period=period,
        auto_adjust=True
    )

    return stock_data


with st.spinner("Loading stock data..."):
    data = load_data(ticker, period)

# =========================================================
# CHECK DATA
# =========================================================

if data.empty:
    st.error("❌ No stock data found!")

else:

    # =====================================================
    # FIX SERIES
    # =====================================================

    def unwrap_series(column):
        return column.iloc[:, 0] if isinstance(column, pd.DataFrame) else column

    close_data = unwrap_series(data["Close"])
    high_data = unwrap_series(data["High"])
    low_data = unwrap_series(data["Low"])
    volume_data = unwrap_series(data["Volume"])

    # =====================================================
    # METRICS
    # =====================================================

    current_price = float(close_data.iloc[-1])
    high_price = float(high_data.max())
    low_price = float(low_data.min())
    avg_volume = float(volume_data.mean())

    price_change = close_data.iloc[-1] - close_data.iloc[-2]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Current Price",
        f"${current_price:.2f}",
        f"{price_change:.2f}"
    )

    col2.metric(
        "Highest Price",
        f"${high_price:.2f}"
    )

    col3.metric(
        "Lowest Price",
        f"${low_price:.2f}"
    )

    col4.metric(
        "Avg Volume",
        f"{avg_volume:,.0f}"
    )

    # =====================================================
    # MOVING AVERAGE
    # =====================================================

    data["MA50"] = close_data.rolling(window=50).mean()

    # =====================================================
    # CANDLESTICK CHART
    # =====================================================

    st.subheader("📈 Candlestick Chart")

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=data.index,
        open=data["Open"],
        high=data["High"],
        low=data["Low"],
        close=close_data,
        name="Candlestick"
    ))

    fig.add_trace(go.Scatter(
        x=data.index,
        y=data["MA50"],
        mode='lines',
        name='50-Day MA',
        line=dict(width=2)
    ))

    fig.update_layout(
        template=plot_theme,
        height=700,
        xaxis_rangeslider_visible=False
    )

    st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # RSI
    # =====================================================

    delta = close_data.diff()

    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss

    data["RSI"] = 100 - (100 / (1 + rs))

    st.subheader("📉 RSI Indicator")

    st.line_chart(data["RSI"])

    # =====================================================
    # MACD
    # =====================================================

    exp1 = close_data.ewm(span=12, adjust=False).mean()
    exp2 = close_data.ewm(span=26, adjust=False).mean()

    data["MACD"] = exp1 - exp2
    data["Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    st.subheader("📈 MACD Indicator")

    
    macd_df = pd.DataFrame({
    "MACD": data["MACD"],
    "Signal": data["Signal"]
   })

    st.line_chart(macd_df)

    # =====================================================
    # BOLLINGER BANDS
    # =====================================================

    data["20MA"] = close_data.rolling(window=20).mean()

    data["Upper Band"] = (
        data["20MA"] + 2 * close_data.rolling(window=20).std()
    )

    data["Lower Band"] = (
        data["20MA"] - 2 * close_data.rolling(window=20).std()
    )

    st.subheader("📊 Bollinger Bands")

    bb_fig = go.Figure()

    bb_fig.add_trace(go.Scatter(
        x=data.index,
        y=close_data,
        mode='lines',
        name='Close Price'
    ))

    bb_fig.add_trace(go.Scatter(
        x=data.index,
        y=data["Upper Band"],
        mode='lines',
        name='Upper Band'
    ))

    bb_fig.add_trace(go.Scatter(
        x=data.index,
        y=data["Lower Band"],
        mode='lines',
        name='Lower Band'
    ))

    bb_fig.update_layout(
        template=plot_theme,
        height=600
    )

    st.plotly_chart(bb_fig, use_container_width=True)
    # =====================================================
    # AI PRICE PREDICTION
    # =====================================================

    st.subheader("🤖 AI Predicted Price")

    # Use Close Price Only
    prediction_data = close_data.dropna()

    # Check Data Exists
    if len(prediction_data) > 10:

        X = np.array(range(len(prediction_data))).reshape(-1, 1)

        y = prediction_data.values

        model = LinearRegression()

        model.fit(X, y)

        future_day = [[len(prediction_data) + 1]]

        predicted_price = model.predict(future_day)

        st.success(
            f"Predicted Next Price: ${predicted_price[0]:.2f}"
        )

    else:

        st.error("Not enough data for prediction")

    # =====================================================
    # DAILY RETURNS
    # =====================================================

    data["Daily Return %"] = close_data.pct_change() * 100

    st.subheader("📊 Daily Returns")

    st.area_chart(data["Daily Return %"])

    # =====================================================
    # VOLUME
    # =====================================================

    st.subheader("📊 Volume Traded")

    st.bar_chart(volume_data)

    # =====================================================
    # STOCK NEWS
    # =====================================================

    st.subheader("📰 Latest Stock News")

    news_url = f"https://finance.yahoo.com/rss/headline?s={ticker}"

    feed = feedparser.parse(news_url)

    for entry in feed.entries[:5]:

        with st.expander(entry.title):

            st.write(entry.summary)

            st.markdown(
                f"[Read Full News]({entry.link})"
            )

    # =====================================================
    # TRADINGVIEW CHART
    # =====================================================

    st.subheader("📊 Live TradingView Chart")

    tradingview_url = f"""
    https://s.tradingview.com/widgetembed/?symbol=NASDAQ:{ticker}
    &interval=D
    &theme=dark
    """

    st.components.v1.iframe(
        tradingview_url,
        height=600
    )

    # =====================================================
    # PORTFOLIO TRACKER
    # =====================================================

    st.subheader("💰 Portfolio Tracker")

    investment = st.number_input(
        "Enter Investment Amount ($)",
        min_value=0.0,
        value=1000.0
    )

    shares = investment / current_price

    st.success(
        f"You can buy approximately {shares:.2f} shares"
    )

    # =====================================================
    # COMPANY INFO
    # =====================================================

    stock = yf.Ticker(ticker)

    info = stock.info

    st.subheader("🏢 Company Information")

    st.write("Sector:", info.get("sector"))
    st.write("Industry:", info.get("industry"))
    st.write("Market Cap:", info.get("marketCap"))
    st.write("Employees:", info.get("fullTimeEmployees"))

    # =====================================================
    # BUY / SELL SIGNAL
    # =====================================================

    st.subheader("🔔 Buy / Sell Signal")

    latest_rsi = data["RSI"].iloc[-1]

    if latest_rsi > 70:
        st.error("🔴 SELL Signal (Overbought)")

    elif latest_rsi < 30:
        st.success("🟢 BUY Signal (Oversold)")

    else:
        st.warning("🟡 HOLD Signal")

    # =====================================================
    # MARKET STATUS
    # =====================================================

    st.subheader("📈 Market Status")

    current_hour = datetime.now().hour

    if 9 <= current_hour <= 16:
        st.success("🟢 Market Open")

    else:
        st.error("🔴 Market Closed")

    # =====================================================
    # COMPARE STOCKS
    # =====================================================

    st.subheader("📊 Compare Stocks")

    selected = st.multiselect(
        "Compare Stocks",
        list(stocks.keys())
    )

    if len(selected) >= 2:

        compare_fig = go.Figure()

        for company in selected:

            ticker_symbol = stocks[company]

            compare_data = yf.download(
                ticker_symbol,
                period=period,
                auto_adjust=True
            )

            compare_fig.add_trace(go.Scatter(
                x=compare_data.index,
                y=compare_data["Close"],
                mode='lines',
                name=company
            ))

        compare_fig.update_layout(
            template=plot_theme,
            height=600
        )

        st.plotly_chart(
            compare_fig,
            use_container_width=True
        )

    # =====================================================
    # DATA TABLE
    # =====================================================

    st.subheader("📁 Stock Data")

    st.dataframe(data.tail(10))

    # =====================================================
    # DOWNLOAD CSV
    # =====================================================

    csv = data.to_csv().encode("utf-8")

    st.download_button(
        label="⬇ Download CSV",
        data=csv,
        file_name=f"{selected_company}_stock_data.csv",
        mime="text/csv"
    )

    # =====================================================
    # ABOUT SECTION
    # =====================================================

    st.markdown("---")

    st.markdown("""
    ### 📌 About StockVision AI

    Features Included:
    - Real-time stock tracking
    - Candlestick charts
    - RSI Indicator
    - MACD Indicator
    - Bollinger Bands
    - AI Price Prediction
    - TradingView Integration
    - Live Market News
    - Portfolio Tracker
    - Buy/Sell Signals
    - Multi-stock comparison
    - CSV Export

    Developed using Python 🚀
    """)