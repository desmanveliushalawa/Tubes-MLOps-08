import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema

RAW_SCHEMA = DataFrameSchema(
    {
        "hotel": Column(str, nullable=False),
        "is_canceled": Column(int, pa.Check.isin([0, 1]), nullable=False),
        "lead_time": Column(int, pa.Check.ge(0), nullable=False),
        "arrival_date_year": Column(int, pa.Check.isin([2015, 2016, 2017]), nullable=False),
        "stays_in_weekend_nights": Column(int, pa.Check.ge(0), nullable=False),
        "stays_in_week_nights": Column(int, pa.Check.ge(0), nullable=False),
        "adults": Column(int, pa.Check.ge(0), nullable=False),
        "adr": Column(float, nullable=False),
    },
    coerce=True,
)


def validate_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validasi skema dan tipe data mentah hotel_bookings."""
    return RAW_SCHEMA.validate(df)