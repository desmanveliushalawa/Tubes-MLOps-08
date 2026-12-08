# Model Card: Hotel Booking Cancellation Predictor

- **Tujuan**: Memprediksi risiko pembatalan reservasi hotel (`is_canceled`).
- **Batas penggunaan**: Untuk estimasi risiko overbooking atau deposit. Penolakan reservasi memerlukan verifikasi staf.
- **Data**: Hotel Booking Demand 2015–2016 untuk model v1. Data 2017 menjadi batch evaluasi baru.
- **Metrik utama**: F1-score dengan ambang promosi minimal 0,78.
- **Risiko bias**: Performa dapat berbeda menurut musim dan negara asal tamu (`country`).
