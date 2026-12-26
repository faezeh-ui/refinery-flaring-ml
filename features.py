"""منطق مشترک ساخت ویژگی‌ها — هم نوت‌بوک و هم app.py از همین فایل استفاده می‌کنند،
تا آموزش مدل و پیش‌بینی در اپ دقیقاً یک‌جور حساب شوند."""
import pandas as pd

SAMPLE_MINUTES = 15      # فاصله‌ی نمونه‌برداری
HORIZON_MINUTES = 30     # افق پیش‌بینی (آزمایشی)
ROLL_WINDOW = 4          # تعداد قرائت برای میانگین متحرک

RAW_COLS = ["Temperature", "Pressure", "Flow_Rate", "Load"]

FEATURE_COLS = [
    "Temperature", "Pressure", "Flow_Rate", "Load",
    "P_T_Ratio", "Temp_Roll", "Pres_Roll",
    "Temp_Delta", "Pressure_Delta", "Hour",
]


def add_features(df):
    """df باید ستون Timestamp و ستون‌های RAW_COLS را داشته باشد."""
    df = df.sort_values("Timestamp").reset_index(drop=True).copy()
    df["P_T_Ratio"] = (df["Pressure"] / df["Temperature"]).round(4)
    df["Temp_Roll"] = df["Temperature"].rolling(ROLL_WINDOW, min_periods=1).mean().round(2)
    df["Pres_Roll"] = df["Pressure"].rolling(ROLL_WINDOW, min_periods=1).mean().round(2)
    df["Temp_Delta"] = df["Temperature"].diff().fillna(0).round(2)
    df["Pressure_Delta"] = df["Pressure"].diff().fillna(0).round(2)
    df["Hour"] = df["Timestamp"].dt.hour
    return df


def make_live_row(readings, last_timestamp):
    """readings: جدول با ستون‌های RAW_COLS، قدیمی‌ترین قرائت اول (حداقل ROLL_WINDOW ردیف).
    last_timestamp: زمان آخرین قرائت.
    خروجی: یک ردیف با FEATURE_COLS برای پیش‌بینی."""
    if len(readings) < ROLL_WINDOW:
        raise ValueError(f"حداقل {ROLL_WINDOW} قرائت لازم است.")
    r = readings[RAW_COLS].tail(ROLL_WINDOW).reset_index(drop=True).astype(float)
    r["Timestamp"] = pd.date_range(
        end=pd.Timestamp(last_timestamp), periods=len(r), freq=f"{SAMPLE_MINUTES}min"
    )
    return add_features(r).iloc[[-1]][FEATURE_COLS]


def out_of_range(readings, ranges):
    """هشدار برای مقادیری که بیرون از محدوده‌ی داده‌ی آموزش‌اند."""
    msgs = []
    for col in RAW_COLS:
        lo, hi = ranges[col]
        vals = readings[col].astype(float)
        if (vals < lo).any() or (vals > hi).any():
            msgs.append(f"{col}: بازه‌ی آموزش {lo:.1f}–{hi:.1f}")
    return msgs
