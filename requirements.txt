import streamlit as st
import pandas as pd
import yfinance as yf
import gspread
from oauth2client.service_account import ServiceAccountCredentials

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Portfolio Tracker", page_icon="💰")

SHEET_NAME = "Stock Portfolio"

# ---------------- GOOGLE SHEETS ----------------
@st.cache_resource
def connect_sheet():
    scope = [
        "https://spreadsheets.google.com/feeds",
        "https://www.googleapis.com/auth/drive"
    ]

    creds = ServiceAccountCredentials.from_json_keyfile_name(
        "credentials.json", scope
    )

    client = gspread.authorize(creds)
    sheet = client.open(SHEET_NAME).sheet1

    return sheet

# ---------------- PRICE FETCH ----------------
@st.cache_data(ttl=300)
def get_ltp(symbol):
    try:
        symbol = symbol.replace("NSE:", "").replace("-EQ", ".NS")
        data = yf.Ticker(symbol).history(period="1d")
        return float(data["Close"].iloc[-1])
    except:
        return 0

# ---------------- ADD / SIP STOCK ----------------
def add_stock(symbol, qty, price, tax):
    sheet = connect_sheet()
    records = sheet.get_all_records()

    for i, row in enumerate(records):
        if row["Stock"] == symbol:
            old_qty = row["Qty"]
            old_avg = row["Avg Price"]

            new_qty = old_qty + qty

            new_avg = ((old_qty * old_avg) + (qty * price)) / new_qty
            invested = new_qty * new_avg

            sheet.update(f"B{i+2}:D{i+2}", [[new_qty, new_avg, invested]])
            return

    invested = qty * price
    sheet.append_row([symbol, qty, price, invested, 0, 0, tax])

# ---------------- LOAD DATA ----------------
def load_data():
    sheet = connect_sheet()
    data = sheet.get_all_records()
    return pd.DataFrame(data)

# ---------------- UI ----------------
st.title("📈 Stocks & ETF Portfolio")

# -------- ADD STOCK --------
st.subheader("➕ Add / SIP Investment")

col1, col2, col3, col4 = st.columns(4)

symbol = col1.text_input("Stock (e.g. INFY or TCS)")
qty = col2.number_input("Qty", min_value=1)
price = col3.number_input("Buy Price")
tax = col4.number_input("Tax")

if st.button("Add / SIP"):
    if symbol:
        symbol = symbol.upper()
        add_stock(symbol, qty, price, tax)
        st.success("Updated Successfully")
    else:
        st.error("Enter stock name")

# -------- DISPLAY --------
st.subheader("📊 Portfolio")

df = load_data()

if not df.empty:
    ltp_list = []
    value_list = []
    profit_list = []
    total = 0

    for _, row in df.iterrows():
        ltp = get_ltp(row["Stock"])
        value = row["Qty"] * ltp
        invested = row["Invested"]

        profit = value - invested - row["Tax"]

        ltp_list.append(ltp)
        value_list.append(value)
        profit_list.append(profit)

        total += value

    df["LTP"] = ltp_list
    df["Value"] = value_list
    df["P&L"] = profit_list

    st.dataframe(df, use_container_width=True)

    st.success(f"💰 Total Value: ₹{total:,.2f}")

else:
    st.info("No data yet. Add your first stock 🚀")
