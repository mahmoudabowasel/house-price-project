import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

st.set_page_config(page_title="house price predictor")

cat = ["Neighborhood"]
num = ["GarageCars", "LotArea", "FullBath", "BedroomAbvGr"]
features = cat + num


@st.cache_resource(show_spinner="training the model...")
def train():
    df = fetch_openml(data_id=42165, as_frame=True).frame
    bad = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000)
    small = df[~bad][features].copy()
    small[cat] = small[cat].astype("object")
    small[num] = small[num].astype(float)
    y = np.log1p(df.loc[~bad, "SalePrice"].astype(float))
    x_train, x_test, y_train, y_test = train_test_split(small, y, test_size=0.2, random_state=42)
    model = Pipeline([
        ("prep", ColumnTransformer(
            [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), cat)],
            remainder="passthrough")),
        ("model", HistGradientBoostingRegressor(
            categorical_features=[True] * len(cat) + [False] * len(num),
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, random_state=42)),
    ])
    model.fit(x_train, y_train)
    mae = int(round(mean_absolute_error(np.expm1(y_test), np.expm1(model.predict(x_test)))))
    limits = {c: [int(small[c].min()), int(small[c].max()), int(small[c].median())] for c in num}
    return model, sorted(small["Neighborhood"].unique()), limits, mae


model, neighborhoods, limits, mae = train()

st.title("house price predictor")
st.caption("trained on ames, iowa data. prices in usd, areas in square feet (1 m2 = 10.76 ft2).")

labels = {
    "GarageCars": "garage capacity (cars)",
    "LotArea": "lot area (sq ft)",
    "FullBath": "full bathrooms",
    "BedroomAbvGr": "bedrooms",
}

values = {"Neighborhood": st.selectbox("neighborhood", neighborhoods)}

for name in num:
    low, high, middle = limits[name]
    number = st.number_input(labels[name], min_value=low, max_value=high, value=middle, key=name)
    values[name] = float(number)

if st.button("predict price"):
    row = pd.DataFrame([values])[features]
    price = float(np.expm1(model.predict(row)[0]))
    st.success(f"estimated price: ${price:,.0f}")
    st.write(f"typical error: about ${mae:,}")
