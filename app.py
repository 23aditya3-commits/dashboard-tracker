import streamlit as st
import pandas as pd
import yfinance as yf
import gspread
from oauth2client.service_account import ServiceAccountCredentials

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Wealth Tracker", page_icon="💰")

SHEET_NAME = "Stock Portfolio"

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
        return float(yf.Ticker(symbol).history(period="1d")["Close"].iloc[-1])
    except:
        return 0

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

# ---------------- TABS ----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💼 Net Worth",
    "📈 Stocks",
    "📊 Mutual Funds",
    "🥇 Gold/Silver",
    "🏦 FD/RD/PF"
])

# =========================================================
# 💼 TAB 1: NET WORTH
# =========================================================
with tab1:
    st.title("💼 Net Worth Dashboard")

    # ---- STOCKS ----
    stock_df = load_stock_data()
    stock_total = 0

    if not stock_df.empty:
        for _, row in stock_df.iterrows():
            ltp = get_ltp(row["Stock"])
            stock_total += row["Qty"] * ltp

    # ---- MF ----
    mf_sheet = connect_sheets()["mf"]
    mf_df = pd.DataFrame(mf_sheet.get_all_records())
    mf_total = mf_df["Value"].sum() if not mf_df.empty else 0

    # ---- GOLD ----
    gold_sheet = connect_sheets()["gold"]
    gold_df = pd.DataFrame(gold_sheet.get_all_records())
    gold_total = gold_df["Value"].sum() if not gold_df.empty else 0

    # ---- FD ----
    fd_sheet = connect_sheets()["fd"]
    fd_df = pd.DataFrame(fd_sheet.get_all_records())
    fd_total = fd_df["Value"].sum() if not fd_df.empty else 0

    total = stock_total + mf_total + gold_total + fd_total

    st.metric("🔥 Total Net Worth", f"₹{total:,.2f}")

# =========================================================
# 📈 TAB 2: STOCKS
# =========================================================
with tab2:
    st.title("📈 Stocks & ETF")

    st.subheader("➕ Add / SIP Investment")

    c1, c2, c3, c4 = st.columns(4)
    symbol = c1.text_input("Stock")
    qty = c2.number_input("Qty", min_value=1)
    price = c3.number_input("Buy Price")
    tax = c4.number_input("Tax")

    if st.button("Add / SIP"):
        if symbol:
            add_stock(symbol.upper(), qty, price, tax)
            st.success("Updated")
        else:
            st.error("Enter stock")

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

        st.dataframe(df, use_container_width=True)
        st.success(f"Total: ₹{total:,.2f}")

# =========================================================
# 📊 TAB 3: MUTUAL FUNDS
# =========================================================
with tab3:
    st.title("📊 Mutual Funds")
    st.info("Add MF logic similar to stocks (NAV-based)")

# =========================================================
# 🥇 TAB 4: GOLD
# =========================================================
with tab4:
    st.title("🥇 Gold & Silver")
    st.info("Store grams + price in sheet")

# =========================================================
# 🏦 TAB 5: FD
# =========================================================
with tab5:
    st.title("🏦 FD / RD / PF")
    st.info("Store bank-wise entries in sheet")
