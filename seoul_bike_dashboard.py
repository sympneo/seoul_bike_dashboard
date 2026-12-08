# /// script
# dependencies = [
#     "altair==6.3.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "pingouin==0.7.0",
#     "statsmodels==0.15.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    return alt, mo, np, pd, sm


@app.cell
def _():
    return


@app.cell
def _(pd):
    # Load the public Seoul Bike Sharing dataset
    url = "https://raw.githubusercontent.com/Andy403/Seoul_bike_rental/main/SeoulBikeData.csv"

    df = pd.read_csv(url, encoding="ISO-8859-1")
    return (df,)


@app.cell
def _(mo):
    ###
    mo.md("""
    # Group 06 · Seoul's Shared Bikes: Demand Drivers & Predictive Insights
    **Team:** Anusha Ponna, Rajan Vamja, Niels
    """)


@app.cell
def _():
    #dataset exploration
    # df.shape
    return


@app.cell
def _():
    # df.columns.tolist()
    return


@app.cell
def _():
    # df.head()
    return


@app.cell
def _(df):
    #data quality checks
    df.info()


@app.cell
def _():
    # df.isnull().sum()
    return


@app.cell
def _():
    # df["Functioning Day"].value_counts()
    return


@app.cell
def _():
    # df["Seasons"].value_counts()
    return


@app.cell
def _():
    # df["Holiday"].value_counts()
    return


@app.cell
def _(df, pd):
    #Clean the dataset
    #Remove observations when the bike rental system is not operating
    df_clean = df[df["Functioning Day"] == "Yes"].copy()

    # Mark weekends (Saturday, Sunday) before the date is dropped
    df_clean["Weekend"] = (
        pd.to_datetime(df_clean["Date"], format="%d/%m/%Y").dt.day_of_week >= 5
    ).astype(int)

    # Remove columns that are not required for our model
    df_clean = df_clean.drop(
        columns=["Date", "Functioning Day", "Dew point temperature(°C)"]
    )

    # df_clean
    return (df_clean,)


@app.cell
def _():
    # Explore the distribution of hourly bike rentals

    # df_clean["Rented Bike Count"].describe()
    return


@app.cell
def _():
    # Count hours with zero bike rentals

    # (df_clean["Rented Bike Count"] == 0).sum()
    return


@app.cell
def _():
    # Distribution of hourly bike rental counts

    # alt.Chart(df_clean).mark_bar().encode(
    #     x=alt.X("Rented Bike Count:Q", bin=alt.Bin(maxbins=40), title="Bikes rented per hour"),
    #     y=alt.Y("count():Q", title="Number of hours"),
    #     tooltip=["count():Q"]
    # ).properties(
    #     title="Distribution of Hourly Bike Rentals",
    #     width=600,
    #     height=350
    # )
    return


@app.cell
def _(df_clean, pd):
    # Prepare categorical predictors using dummy encoding

    df_model = pd.get_dummies(
        df_clean,
        columns=["Hour", "Seasons", "Holiday"],
        drop_first=True,
        dtype=int
    )

    # df_model
    return (df_model,)


@app.cell
def _():
    # Review the model-ready dataset dimensions

    # df_model.shape
    return


@app.cell
def _():
    # Review the model-ready predictor names

    # df_model.columns.tolist()
    return


@app.cell
def _(df_model, sm):
    # Prepare dependent and independent variables for Poisson regression

    y = df_model["Rented Bike Count"]

    X = df_model.drop(columns=["Rented Bike Count"])

    # Add the intercept to the independent variables
    X = sm.add_constant(X)

    # X
    return X, y


@app.cell
def _(X, sm, y):
    # Fit the Poisson Generalized Linear Model (GLM)

    poisson_model = sm.GLM(
        y,
        X,
        family=sm.families.Poisson()
    ).fit()

    # poisson_model.summary()
    return (poisson_model,)


@app.cell
def _():
    # Check Poisson model dispersion

    # pd.Series({
    #     "Pearson chi-square": poisson_model.pearson_chi2,
    #     "Residual degrees of freedom": poisson_model.df_resid,
    #     "Pearson dispersion ratio": (
    #         poisson_model.pearson_chi2 / poisson_model.df_resid
    #     ),
    #     "Deviance dispersion ratio": (
    #         poisson_model.deviance / poisson_model.df_resid
    #     )
    # })
    return


@app.cell
def _():
    # Inspect the Poisson model's predicted rental counts

    # poisson_model.fittedvalues.describe()
    return


@app.cell
def _(pd, poisson_model, y):
    # Inspect observations with the smallest Poisson predictions

    poisson_diagnostics = pd.DataFrame({
        "Actual rentals": y,
        "Predicted rentals": poisson_model.fittedvalues,
        "Pearson residuals": poisson_model.resid_pearson
    })

    # poisson_diagnostics.nsmallest(10, "Predicted rentals")


@app.cell
def _():
    # Identify observations with the largest absolute Pearson residuals

    # poisson_diagnostics.assign(
    #     Absolute_residual=lambda x: x["Pearson residuals"].abs()
    # ).nlargest(10, "Absolute_residual")
    return


@app.cell
def _():
    # Inspect original predictor values for observations with the largest residuals

    problem_indices = [3997, 6501, 5034, 5132, 4012]

    # df_clean.loc[
    #     problem_indices,
    #     [
    #         "Rented Bike Count",
    #         "Hour",
    #         "Temperature(°C)",
    #         "Humidity(%)",
    #         "Wind speed (m/s)",
    #         "Visibility (10m)",
    #         "Solar Radiation (MJ/m2)",
    #         "Rainfall(mm)",
    #         "Snowfall (cm)",
    #         "Seasons",
    #         "Holiday"
    #     ]
    # ]


@app.cell
def _(np, pd, poisson_model):
    # Calculate Poisson multipliers and percentage effects

    poisson_effects = pd.DataFrame({
        "Coefficient": poisson_model.params,
        "Multiplier": np.exp(poisson_model.params),
        "Percentage Effect (%)": (
            (np.exp(poisson_model.params) - 1) * 100
        )
    })

    # poisson_effects
    return (poisson_effects,)


@app.cell
def _(poisson_effects):
    # Visualise Poisson model effects by hour

    hour_effects = poisson_effects.loc[
        poisson_effects.index.str.startswith("Hour_")
    ].reset_index(names="Hour")

    # alt.Chart(hour_effects).mark_bar().encode(
    #     x=alt.X("Hour:N", sort=None, title="Hour of the day"),
    #     y=alt.Y("Percentage Effect (%):Q", title="Change in rentals (%)"),
    #     color=alt.condition(
    #         alt.datum["Percentage Effect (%)"] >= 0,
    #         alt.value("steelblue"),
    #         alt.value("salmon")
    #     ),
    #     tooltip=["Hour", "Percentage Effect (%)"]
    # ).properties(
    #     title="Estimated Hourly Rental Effects (Poisson Model)",
    #     width=650,
    #     height=350
    # )


@app.cell
def _(poisson_effects):
    # Visualise Poisson model effects for weather variables

    weather_names = [
        "Temperature(°C)",
        "Humidity(%)",
        "Wind speed (m/s)",
        "Visibility (10m)",
        "Solar Radiation (MJ/m2)",
        "Rainfall(mm)",
        "Snowfall (cm)"
    ]

    weather_effects = poisson_effects.loc[
        weather_names
    ].reset_index(names="Weather")

    # alt.Chart(weather_effects).mark_bar().encode(
    #     x=alt.X(
    #         "Percentage Effect (%):Q",
    #         title="Change in rentals (%)"
    #     ),
    #     y=alt.Y(
    #         "Weather:N",
    #         sort="-x",
    #         title="Weather variable"
    #     ),
    #     color=alt.condition(
    #         alt.datum["Percentage Effect (%)"] >= 0,
    #         alt.value("steelblue"),
    #         alt.value("salmon")
    #     ),
    #     tooltip=["Weather", "Percentage Effect (%)"]
    # ).properties(
    #     title="Weather Effects on Hourly Bike Rentals (Poisson Model)",
    #     width=650,
    #     height=350
    # )


@app.cell
def _(poisson_effects):
    # Visualise seasonal and holiday effects

    category_names = [
        "Seasons_Spring",
        "Seasons_Summer",
        "Seasons_Winter",
        "Holiday_No Holiday"
    ]

    category_effects = poisson_effects.loc[
        category_names
    ].reset_index(names="Category")

    # alt.Chart(category_effects).mark_bar().encode(
    #     x=alt.X(
    #         "Percentage Effect (%):Q",
    #         title="Change in rentals (%)"
    #     ),
    #     y=alt.Y(
    #         "Category:N",
    #         sort="-x",
    #         title="Category"
    #     ),
    #     color=alt.condition(
    #         alt.datum["Percentage Effect (%)"] >= 0,
    #         alt.value("steelblue"),
    #         alt.value("salmon")
    #     ),
    #     tooltip=["Category", "Percentage Effect (%)"]
    # ).properties(
    #     title="Seasonal and Holiday Effects (Poisson Model)",
    #     width=650,
    #     height=300
    # )


@app.cell
def _(X, np, poisson_model, sm, y):
    # Get predicted rental counts from the Poisson model
    mu = poisson_model.fittedvalues

    # Estimate alpha for the NB2 variance: mu + alpha * mu^2
    numerator = np.sum((y - mu) ** 2 - mu)
    denominator = np.sum(mu ** 2)

    nb_alpha_raw = numerator / denominator

    # Alpha must be positive for the Negative Binomial model
    nb_alpha = max(float(nb_alpha_raw), 1e-8)

    # Fit the Negative Binomial GLM using the estimated alpha
    negative_binomial_model = sm.GLM(
        y,
        X,
        family=sm.families.NegativeBinomial(alpha=nb_alpha)
    ).fit()

    # Estimate alpha by maximum likelihood, starting from the fit above
    nb_alpha = sm.NegativeBinomial(y, X).fit(
        start_params=np.append(negative_binomial_model.params, nb_alpha),
        method="newton",
        disp=0
    ).params["alpha"]

    # Refit the Negative Binomial GLM with this alpha
    negative_binomial_model = sm.GLM(
        y,
        X,
        family=sm.families.NegativeBinomial(alpha=nb_alpha)
    ).fit()

    # nb_alpha, negative_binomial_model.summary()
    return nb_alpha, negative_binomial_model


@app.cell
def _(negative_binomial_model, np, pd, poisson_model):
    # Compare Poisson and Negative Binomial effects
    model_effect_comparison = pd.DataFrame({
        "Poisson coefficient": poisson_model.params,
        "Negative Binomial coefficient": negative_binomial_model.params,
        "Poisson multiplier": np.exp(poisson_model.params),
        "Negative Binomial multiplier": np.exp(negative_binomial_model.params),
        "Poisson effect (%)": (np.exp(poisson_model.params) - 1) * 100,
        "Negative Binomial effect (%)": (
            np.exp(negative_binomial_model.params) - 1
        ) * 100
    })

    # model_effect_comparison.round(3)
    return (model_effect_comparison,)


@app.cell
def _(model_effect_comparison):
    # Compare Poisson and Negative Binomial model effects for weather variables
    comparison_weather_names = [
        "Temperature(°C)",
        "Humidity(%)",
        "Wind speed (m/s)",
        "Visibility (10m)",
        "Solar Radiation (MJ/m2)",
        "Rainfall(mm)",
        "Snowfall (cm)"
    ]

    comparison_weather_data = (
        model_effect_comparison
        .loc[
            comparison_weather_names,
            ["Poisson effect (%)", "Negative Binomial effect (%)"]
        ]
        .rename_axis("Weather variable")
        .reset_index()
        .melt(
            id_vars="Weather variable",
            var_name="Model",
            value_name="Estimated change (%)"
        )
    )

    # alt.Chart(comparison_weather_data).mark_bar().encode(
    #     x=alt.X("Weather variable:N", title="Weather variable"),
    #     y=alt.Y("Estimated change (%):Q", title="Change in rentals (%)"),
    #     xOffset="Model:N",
    #     color="Model:N",
    #     tooltip=[
    #         "Weather variable",
    #         "Model",
    #         alt.Tooltip("Estimated change (%):Q", format=".2f")
    #     ]
    # ).properties(
    #     title="Weather effects: Poisson vs Negative Binomial",
    #     width=700,
    #     height=350
    # )


@app.cell
def _(model_effect_comparison):

    important_effect_names = [
        "Temperature(°C)",
        "Humidity(%)",
        "Rainfall(mm)",
        "Hour_8",
        "Seasons_Spring",
        "Holiday_No Holiday"
    ]

    available_effect_names = [
        name for name in important_effect_names
        if name in model_effect_comparison.index
    ]

    key_model_effects = model_effect_comparison.loc[
        available_effect_names,
        [
            "Poisson effect (%)",
            "Negative Binomial effect (%)"
        ]
    ].round(2)

    # mo.md(f"""
    # ### Comparing the estimated effects

    # The estimated Negative Binomial overdispersion parameter is
    # **alpha = {nb_alpha:.4f}**.

    # The table below compares the estimated percentage changes from both
    # models. Weather effects are per one unit of the variable. Hour and
    # season effects are relative to the dropped reference categories.
    # `Holiday_No Holiday` is compared with the reference holiday category.

    # ```text
    # {key_model_effects.to_string()}
    # ```
    # """)


@app.cell
def _(negative_binomial_model, np, pd, poisson_model):
    ## partially written with AI
    # readable labels and steps
    weather_steps = {
        "Temperature(°C)": ("+1 °C", 1),
        "Humidity(%)": ("+10 % humidity", 10),
        "Wind speed (m/s)": ("+1 m/s wind", 1),
        "Visibility (10m)": ("+1 km visibility", 100),
        "Solar Radiation (MJ/m2)": ("+1 MJ/m² sunshine", 1),
        "Rainfall(mm)": ("+1 mm rain", 1),
        "Snowfall (cm)": ("+1 cm snow", 1),
    }
    _terms = pd.DataFrame(
        [(f"Hour_{hour}", "Time of day", f"{hour}:00", 1) for hour in range(1, 24)]
        + [(term, "Weather", label, step) for term, (label, step) in weather_steps.items()]
        + [
            ("Seasons_Spring", "Season & day", "Spring", 1),
            ("Seasons_Summer", "Season & day", "Summer", 1),
            ("Seasons_Winter", "Season & day", "Winter", 1),
            ("Weekend", "Season & day", "Weekend", 1),
            ("Holiday_No Holiday", "Season & day", "Public holiday", -1),
        ],
        columns=["term", "group", "label", "step"],
    )

    # percent per step with 95% interval, both models (holiday flipped: holiday vs normal day)
    _step = _terms["step"].to_numpy()
    _frames = []
    for _name, _model in [("Negative binomial", negative_binomial_model), ("Poisson", poisson_model)]:
        _coef = _model.params[_terms["term"]].to_numpy() * _step
        _ci = _model.conf_int().loc[_terms["term"]].to_numpy() * _step[:, None]
        _frames.append(
            _terms.assign(
                model=_name,
                percent=(np.exp(_coef) - 1) * 100,
                lower=(np.exp(_ci.min(axis=1)) - 1) * 100,
                upper=(np.exp(_ci.max(axis=1)) - 1) * 100,
            )
        )
    effect_sizes = pd.concat(_frames, ignore_index=True)

    # lookup for the texts
    nb_percent = effect_sizes[effect_sizes["model"] == "Negative binomial"].set_index("term")["percent"]
    poisson_percent = effect_sizes[effect_sizes["model"] == "Poisson"].set_index("term")["percent"]
    return effect_sizes, nb_percent, poisson_percent, weather_steps


@app.cell
def _(mo):
    ## partially written with AI
    effect_group = mo.ui.dropdown(
        options=["Time of day", "Weather", "Season & day"], value="Time of day", label="Show effects of"
    )
    weather_variable = mo.ui.dropdown(
        options=["Temperature", "Humidity", "Wind", "Visibility", "Sunshine", "Rain", "Snow"],
        value="Temperature",
        label="Weather variable",
    )
    compare_group = mo.ui.dropdown(
        options=["Time of day", "Weather", "Season & day"], value="Weather", label="Compare effects of"
    )
    residual_group = mo.ui.dropdown(
        options=["Hour of day", "Weather", "Type of day"], value="Hour of day", label="Group the misses by"
    )
    plan_hour = mo.ui.slider(0, 23, value=8, label="Hour", show_value=True)
    plan_season = mo.ui.dropdown(options=["Spring", "Summer", "Autumn", "Winter"], value="Spring", label="Season")
    plan_day = mo.ui.dropdown(options=["Weekday", "Weekend", "Public holiday"], value="Weekday", label="Type of day")
    return (
        compare_group,
        effect_group,
        plan_day,
        plan_hour,
        plan_season,
        residual_group,
        weather_variable,
    )


@app.cell
def _(df_clean, negative_binomial_model, np, pd, y):
    ## partially written with AI
    # misses of the negative binomial, in units of the spread it expects (Pearson residuals)
    _rain = df_clean["Rainfall(mm)"]
    misses = pd.DataFrame({
        "residual": negative_binomial_model.resid_pearson,
        "actual": y,
        "expected": negative_binomial_model.fittedvalues,
        "Hour of day": df_clean["Hour"],
        "Season": df_clean["Seasons"],
        "Weather": np.select(
            [_rain > 1, _rain > 0, df_clean["Snowfall (cm)"] > 0],
            ["Rain over 1 mm", "Rain up to 1 mm", "Snow"],
            "Dry",
        ),
        "Type of day": np.select(
            [df_clean["Holiday"] == "Holiday", df_clean["Weekend"] == 1],
            ["Public holiday", "Weekend"],
            "Weekday",
        ),
    })

    # typical miss per group
    miss_by = {
        _group: misses.groupby(_group)["residual"].apply(lambda residual: residual.abs().mean())
        for _group in ["Hour of day", "Weather", "Type of day"]
    }

    # real vs expected rentals in light rain and on weekend mornings
    _light_rain = misses[misses["Weather"] == "Rain up to 1 mm"]
    light_rain_actual = _light_rain["actual"].mean()
    light_rain_expected = _light_rain["expected"].mean()
    _weekend_morning = misses[(misses["Type of day"] == "Weekend") & misses["Hour of day"].between(6, 9)]
    weekend_morning_over = (_weekend_morning["expected"].sum() / _weekend_morning["actual"].sum() - 1) * 100
    return (
        light_rain_actual,
        light_rain_expected,
        miss_by,
        misses,
        weekend_morning_over,
    )


@app.cell
def _(
    X,
    df_clean,
    nb_alpha,
    negative_binomial_model,
    np,
    pd,
    poisson_model,
    weather_steps,
    y,
):
    ## partially written with AI
    def plausible_range(hour, season, day):
        # typical weather: median of this hour in this season
        match = (df_clean["Hour"] == hour) & (df_clean["Seasons"] == season)
        row = pd.Series(0.0, index=X.columns)
        row["const"] = 1
        row[list(weather_steps)] = df_clean.loc[match, list(weather_steps)].median()
        row["Weekend"] = int(day == "Weekend")
        row["Holiday_No Holiday"] = int(day != "Public holiday")
        if hour > 0:
            row[f"Hour_{hour}"] = 1
        if season != "Autumn":
            row[f"Seasons_{season}"] = 1

        # simulate 10,000 such hours with each model, keep the middle 90 %
        rng = np.random.default_rng(1)
        lam_poisson = float(np.exp(row @ poisson_model.params))
        lam_nb = float(np.exp(row @ negative_binomial_model.params))
        draws = {
            "Poisson": rng.poisson(lam_poisson, size=10_000),
            "Negative binomial": rng.negative_binomial(n=1 / nb_alpha, p=1 / (1 + nb_alpha * lam_nb), size=10_000),
        }
        ranges = pd.DataFrame({
            "model": list(draws),
            "expected": [lam_poisson, lam_nb],
            "low": [np.percentile(draw, 5) for draw in draws.values()],
            "high": [np.percentile(draw, 95) for draw in draws.values()],
        }).set_index("model")
        return ranges, row[list(weather_steps)]


    # the example from the brief
    typical_range, _ = plausible_range(8, "Spring", "Weekday")

    # each real hour against its own 90 % range
    range_check = {}
    for _name, _model in [("Poisson", poisson_model), ("Negative binomial", negative_binomial_model)]:
        _distribution = _model.get_distribution()
        range_check[_name] = {
            "inside": ((y >= _distribution.ppf(0.05)) & (y <= _distribution.ppf(0.95))).mean() * 100,
            "above": (y > _distribution.ppf(0.95)).mean() * 100,
        }
    return plausible_range, range_check, typical_range


@app.cell
def _(
    alt,
    df_clean,
    effect_group,
    effect_sizes,
    misses,
    mo,
    nb_percent,
    np,
    pd,
    weather_variable,
):
    ## partially written with AI
    _effects = effect_sizes[(effect_sizes["model"] == "Negative binomial") & (effect_sizes["group"] == effect_group.value)]
    if effect_group.value == "Time of day":
        _order = _effects["label"].tolist()
    else:
        _order = _effects.sort_values("percent", ascending=False)["label"].tolist()
    _reference = {
        "Time of day": "compared with midnight (0:00)",
        "Weather": "per step, for an otherwise identical hour",
        "Season & day": "seasons vs autumn, weekend vs weekday, holiday vs normal day",
    }

    _base = alt.Chart(_effects).encode(y=alt.Y("label:N", sort=_order, title=None, axis=alt.Axis(labelLimit=200)))
    _intervals = _base.mark_rule(strokeWidth=2, color="#5e3c99").encode(
        x=alt.X("lower:Q", title="Change in rentals in %"), x2="upper:Q"
    )
    _points = _base.mark_circle(size=70, opacity=1, color="#5e3c99").encode(
        x="percent:Q",
        tooltip=[
            alt.Tooltip("label:N", title="Condition"),
            alt.Tooltip("percent:Q", title="Change in %", format="+.1f"),
            alt.Tooltip("lower:Q", title="95% interval from", format="+.1f"),
            alt.Tooltip("upper:Q", title="to", format="+.1f"),
        ],
    )

    # zero line
    _zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="gray").encode(x="zero:Q")

    _chart = (_zero + _intervals + _points).properties(
        title=alt.Title(
            f"Effect on hourly rentals · {effect_group.value}",
            subtitle=f"Negative binomial · dot: estimate · line: 95% interval · {_reference[effect_group.value]}",
        ),
        width=380,
        height=max(150, 18 * len(_effects)),
    )

    # real vs predicted average rentals for the same hours
    _classes = {
        "Temperature": ("Temperature(°C)", [-np.inf, 0, 10, 20, 30, np.inf], ["up to 0 °C", "0–10 °C", "10–20 °C", "20–30 °C", "over 30 °C"]),
        "Humidity": ("Humidity(%)", [-np.inf, 40, 55, 70, 85, np.inf], ["up to 40 %", "40–55 %", "55–70 %", "70–85 %", "over 85 %"]),
        "Wind": ("Wind speed (m/s)", [-np.inf, 1, 2, 3, 4, np.inf], ["up to 1 m/s", "1–2 m/s", "2–3 m/s", "3–4 m/s", "over 4 m/s"]),
        "Visibility": ("Visibility (10m)", [-np.inf, 500, 1000, 1500, 1999, np.inf], ["up to 5 km", "5–10 km", "10–15 km", "15–20 km", "20 km (clear)"]),
        "Sunshine": ("Solar Radiation (MJ/m2)", [-np.inf, 0, 0.5, 1, 2, np.inf], ["none", "up to 0.5 MJ/m²", "0.5–1 MJ/m²", "1–2 MJ/m²", "over 2 MJ/m²"]),
        "Rain": ("Rainfall(mm)", [-np.inf, 0, 0.5, 2, 5, np.inf], ["none", "up to 0.5 mm", "0.5–2 mm", "2–5 mm", "over 5 mm"]),
        "Snow": ("Snowfall (cm)", [-np.inf, 0, 0.5, 1, 3, np.inf], ["none", "up to 0.5 cm", "0.5–1 cm", "1–3 cm", "over 3 cm"]),
    }
    _mean = {"actual": ("actual", "mean"), "expected": ("expected", "mean"), "hours": ("actual", "size")}
    if effect_group.value == "Time of day":
        _fit = (
            misses[misses["Type of day"] != "Public holiday"]
            .groupby(["Type of day", "Hour of day"])
            .agg(**_mean)
            .reset_index()
            .rename(columns={"Type of day": "panel", "Hour of day": "group"})
        )
        _fit["group"] = _fit["group"].astype(str) + ":00"
        _fit_order = [f"{hour}:00" for hour in range(24)]
        _fit_note = "public holidays not shown"
    elif effect_group.value == "Weather":
        _column, _bins, _labels = _classes[weather_variable.value]
        _fit = (
            misses.assign(group=pd.cut(df_clean[_column], _bins, labels=_labels), panel=weather_variable.value)
            .groupby(["panel", "group"], observed=True)
            .agg(**_mean)
            .reset_index()
        )
        _fit_order = _labels
        _fit_note = "grouped in classes"
    else:
        _fit = pd.concat([
            misses.groupby("Season").agg(**_mean).reset_index().rename(columns={"Season": "group"}).assign(panel="Season"),
            misses.groupby("Type of day").agg(**_mean).reset_index().rename(columns={"Type of day": "group"}).assign(panel="Type of day"),
        ])
        _fit_order = ["Autumn", "Spring", "Summer", "Winter", "Weekday", "Weekend", "Public holiday"]
        _fit_note = "all hours"
    _fit["group"] = _fit["group"].astype(str)
    _fit["gap"] = (_fit["expected"] / _fit["actual"] - 1) * 100

    _fit_base = alt.Chart().encode(y=alt.Y("group:N", sort=_fit_order, title=None))
    _fit_tooltip = [
        alt.Tooltip("group:N", title="Hours"),
        alt.Tooltip("actual:Q", title="Real", format=",.0f"),
        alt.Tooltip("expected:Q", title="Predicted", format=",.0f"),
        alt.Tooltip("gap:Q", title="Predicted vs real in %", format="+.0f"),
        alt.Tooltip("hours:Q", title="Number of hours"),
    ]
    _gap = _fit_base.mark_rule(color="lightgray", strokeWidth=3).encode(
        x=alt.X("actual:Q", title="Average rentals per hour"), x2="expected:Q"
    )
    _real = _fit_base.mark_circle(size=60, opacity=1, color="gray").encode(x="actual:Q", tooltip=_fit_tooltip)
    _predicted = _fit_base.mark_circle(size=60, opacity=1, color="#5e3c99").encode(x="expected:Q", tooltip=_fit_tooltip)
    _panels = _fit["panel"].nunique()
    _fit_chart = (
        alt.layer(_gap, _real, _predicted, data=_fit)
        .properties(width=260 // _panels, height=max(150, 18 * _fit.groupby("panel").size().max()))
        .facet(column=alt.Column("panel:N", title=None, sort=list(dict.fromkeys(_fit["panel"]))))
        .resolve_scale(y="independent")
        .properties(
            title=alt.Title(
                "Real vs predicted rentals",
                subtitle=f"Average per hour · gray: real · purple: predicted · {_fit_note}",
            )
        )
    )

    # weekday and weekend mornings, hot hours and drizzle for the text
    _morning = misses[misses["Hour of day"] == 8].groupby("Type of day")[["actual", "expected"]].mean()
    _hot = misses[df_clean["Temperature(°C)"] > 30][["actual", "expected"]].mean()
    _drizzle = misses[df_clean["Rainfall(mm)"].between(0.01, 0.5)][["actual", "expected"]].mean()

    # peaks for the text
    _hours = nb_percent.filter(like="Hour_")
    _peak, _low = _hours.idxmax(), _hours.idxmin()

    drivers_view = mo.vstack([
        mo.md(
            f"""
            Change in rentals for an hour that is otherwise the same (negative binomial model).

            - **Time of day** matters most: at **{_peak.removeprefix("Hour_")}:00** about **{_hours[_peak]:+.0f}%** rentals compared with midnight, at **{_low.removeprefix("Hour_")}:00** **{_hours[_low]:+.0f}%**.
            - **Weather:** **{nb_percent["Temperature(°C)"]:+.1f}%** per extra °C, **{nb_percent["Rainfall(mm)"]:+.0f}%** per mm of rain, **{nb_percent["Humidity(%)"]:+.0f}%** per 10 points more humidity.
            - **Season and day:** winter **{nb_percent["Seasons_Winter"]:+.0f}%** compared with autumn, weekend **{nb_percent["Weekend"]:+.0f}%** compared with weekdays, public holidays **{nb_percent["Holiday_No Holiday"]:+.0f}%** compared with normal days.

            **Right:** real and predicted average rentals for the same hours. The farther apart the dots, the worse the model hits. Hour, season and type of day are in the model, so taken alone their averages match almost by design. Split by weekday and weekend, the misses show: at 8:00 on weekends the model predicts **{_morning.loc["Weekend", "expected"]:,.0f}** rentals, there are **{_morning.loc["Weekend", "actual"]:,.0f}**; on weekdays **{_morning.loc["Weekday", "expected"]:,.0f}** vs **{_morning.loc["Weekday", "actual"]:,.0f}**. With the weather it overshoots at the edges: above 30 °C it predicts **{_hot["expected"]:,.0f}** rentals, there are **{_hot["actual"]:,.0f}**; with up to 0.5 mm of rain **{_drizzle["expected"]:,.0f}** vs **{_drizzle["actual"]:,.0f}**.
            """
        ),
        mo.hstack([effect_group, weather_variable], justify="start", gap=2) if effect_group.value == "Weather" else effect_group,
        mo.hstack([_chart, _fit_chart], justify="start", gap=2, align="start"),
    ])
    return (drivers_view,)


@app.cell
def _(
    alt,
    light_rain_actual,
    light_rain_expected,
    miss_by,
    misses,
    mo,
    nb_alpha,
    np,
    pd,
    residual_group,
    weekend_morning_over,
):
    ## partially written with AI
    _group = residual_group.value
    _stats = (
        misses.groupby(_group)
        .agg(
            miss=("residual", lambda residual: residual.abs().mean()),
            actual=("actual", "sum"),
            expected=("expected", "sum"),
            hours=("residual", "size"),
        )
        .reset_index()
        .rename(columns={_group: "group"})
    )
    _stats["vs_forecast"] = (_stats["actual"] / _stats["expected"] - 1) * 100
    if _group == "Hour of day":
        _stats["group"] = _stats["group"].astype(str) + ":00"
        _order = _stats["group"].tolist()
    else:
        _order = _stats.sort_values("miss", ascending=False)["group"].tolist()

    _bars = (
        alt.Chart(_stats)
        .mark_bar(color="#5e3c99")
        .encode(
            y=alt.Y("group:N", sort=_order, title=None),
            x=alt.X("miss:Q", title="Typical miss (mean absolute Pearson residual)"),
            tooltip=[
                alt.Tooltip("group:N", title=_group),
                alt.Tooltip("miss:Q", title="Typical miss", format=".2f"),
                alt.Tooltip("vs_forecast:Q", title="Real vs expected rentals in %", format="+.0f"),
                alt.Tooltip("hours:Q", title="Hours"),
            ],
        )
    )

    # average of all hours
    _average = alt.Chart(pd.DataFrame({"average": [misses["residual"].abs().mean()]})).mark_rule(
        color="#e66101", strokeDash=[4, 4]
    ).encode(x="average:Q")

    _chart = (_bars + _average).properties(
        title=alt.Title(f"Where the model misses most · {_group}", subtitle="Orange line: average of all hours"),
        width=460,
        height=max(120, 18 * len(_stats)),
    )

    # numbers for the text
    _weather = miss_by["Weather"]
    _day = miss_by["Type of day"]
    _worst_hours = sorted(miss_by["Hour of day"].nlargest(2).index)
    _sd_1000 = np.sqrt(1000 + nb_alpha * 1000**2)
    _sd_100 = np.sqrt(100 + nb_alpha * 100**2)

    misses_view = mo.vstack([
        mo.md(
            f"""
            **Typical miss:** how far the real count lies from the forecast, measured in the spread the model itself expects (mean absolute Pearson residual of the negative binomial). The longer the bar, the harder the hours are to predict.

            - **Rain** is the worst: typical miss **{_weather["Rain over 1 mm"]:.1f}** with more than 1 mm, **{_weather["Rain up to 1 mm"]:.1f}** with light rain, **{_weather["Dry"]:.1f}** in dry hours. In light rain the model expects **{light_rain_expected:,.0f}** rentals on average, there are **{light_rain_actual:,.0f}**.
            - **Morning rush:** {_worst_hours[0]}:00 and {_worst_hours[1]}:00 are the hours the model explains worst.
            - **Weekends and public holidays:** typical miss **{_day["Weekend"]:.1f}** and **{_day["Public holiday"]:.1f}**, **{_day["Weekday"]:.1f}** on weekdays. On weekend mornings (6–9) the model expects **{weekend_morning_over:.0f}%** more rentals than there are, because it uses the same daily pattern for every day.
            - **In bikes**, busy hours are always the most uncertain: the spread grows with the expected count (one standard deviation is about ±{_sd_1000:,.0f} bikes for an hour with 1,000 expected rentals, ±{_sd_100:,.0f} for 100).
            """
        ),
        residual_group,
        _chart,
    ])
    return (misses_view,)


@app.cell
def _(
    alt,
    compare_group,
    effect_sizes,
    mo,
    nb_percent,
    np,
    pd,
    poisson_percent,
):
    ## partially written with AI
    _effects = effect_sizes[effect_sizes["group"] == compare_group.value]
    if compare_group.value == "Time of day":
        _order = _effects["label"].unique().tolist()
    else:
        _order = _effects[_effects["model"] == "Negative binomial"].sort_values("percent", ascending=False)["label"].tolist()
    _models = ["Negative binomial", "Poisson"]
    _colors = alt.Scale(domain=_models, range=["#5e3c99", "#e66101"])

    _base = alt.Chart(_effects).encode(
        y=alt.Y("label:N", sort=_order, title=None, axis=alt.Axis(labelLimit=200)),
        yOffset=alt.YOffset("model:N", sort=_models),
        color=alt.Color("model:N", scale=_colors, title=None, legend=alt.Legend(orient="top")),
    )
    _intervals = _base.mark_rule(strokeWidth=2).encode(x=alt.X("lower:Q", title="Change in rentals in %"), x2="upper:Q")
    _points = _base.mark_circle(size=55, opacity=1).encode(
        x="percent:Q",
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("label:N", title="Condition"),
            alt.Tooltip("percent:Q", title="Change in %", format="+.1f"),
            alt.Tooltip("lower:Q", title="95% interval from", format="+.1f"),
            alt.Tooltip("upper:Q", title="to", format="+.1f"),
        ],
    )

    # zero line
    _zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="gray").encode(x="zero:Q")

    _chart = (_zero + _intervals + _points).properties(
        title=alt.Title(f"Same predictors, two models · {compare_group.value}", subtitle="Dot: estimate · line: 95% interval"),
        width=460,
        height=max(150, 26 * _effects["label"].nunique()),
    )

    # where the models differ most (weather, season & day)
    _other = effect_sizes[effect_sizes["group"] != "Time of day"]["term"].unique()
    _difference = (poisson_percent[_other] - nb_percent[_other]).abs().nlargest(2).index
    _labels = effect_sizes.drop_duplicates("term").set_index("term")["label"]
    _same_direction = (np.sign(nb_percent) == np.sign(poisson_percent)).all()

    compare_effects_view = mo.vstack([
        mo.md(
            f"""
            **Do the multipliers change?** {"All effects point in the same direction in both models" if _same_direction else "Some effects change direction"}, but some sizes differ:
            **{_labels[_difference[0]]}** {poisson_percent[_difference[0]]:+.0f}% (Poisson) vs {nb_percent[_difference[0]]:+.0f}% (negative binomial),
            **{_labels[_difference[1]]}** {poisson_percent[_difference[1]]:+.0f}% vs {nb_percent[_difference[1]]:+.0f}%.
            The Poisson intervals are so narrow that they hide behind the dots: the model is far more certain than the data allow.
            """
        ),
        compare_group,
        _chart,
    ])
    return (compare_effects_view,)


@app.cell
def _(
    alt,
    misses,
    mo,
    plan_day,
    plan_hour,
    plan_season,
    plausible_range,
    range_check,
    y,
):
    ## partially written with AI
    _ranges, _weather = plausible_range(plan_hour.value, plan_season.value, plan_day.value)
    _ranges = _ranges.reset_index()
    _real = misses[
        (misses["Hour of day"] == plan_hour.value)
        & (misses["Season"] == plan_season.value)
        & (misses["Type of day"] == plan_day.value)
    ].assign(model="Real hours")

    _rows = ["Negative binomial", "Poisson", "Real hours"]
    _colors = alt.Scale(domain=_rows[:2], range=["#5e3c99", "#e66101"])
    _y = alt.Y("model:N", sort=_rows, scale=alt.Scale(domain=_rows), title=None)
    _x = alt.X("low:Q", title="Rentals in the hour")

    _spans = alt.Chart(_ranges).mark_rule(strokeWidth=12, opacity=0.45).encode(
        y=_y, x=_x, x2="high:Q", color=alt.Color("model:N", scale=_colors, legend=None)
    )
    _points = alt.Chart(_ranges).mark_circle(size=90, opacity=1).encode(
        y=_y,
        x="expected:Q",
        color=alt.Color("model:N", scale=_colors, legend=None),
        tooltip=[
            alt.Tooltip("model:N", title="Model"),
            alt.Tooltip("expected:Q", title="Expected", format=",.0f"),
            alt.Tooltip("low:Q", title="5th percentile", format=",.0f"),
            alt.Tooltip("high:Q", title="95th percentile", format=",.0f"),
        ],
    )
    _ticks = alt.Chart(_real).mark_tick(color="gray", thickness=1.5, size=20).encode(
        y=_y, x="actual:Q", tooltip=[alt.Tooltip("actual:Q", title="Real rentals")]
    )

    _hour = f"{plan_day.value.lower()} at {plan_hour.value}:00 in {plan_season.value.lower()}"
    _chart = (_spans + _points + _ticks).properties(
        title=alt.Title(f"Plausible rentals · {_hour}", subtitle="Bar: middle 90 % of 10,000 simulated hours · dot: expected · gray: real hours"),
        width=460,
        height=150,
    )

    _nb, _poisson = _ranges.set_index("model").loc["Negative binomial"], _ranges.set_index("model").loc["Poisson"]

    range_view = mo.vstack([
        mo.md(
            f"""
            **How wide is the range of plausible counts?** Choose a kind of hour. The weather is typical for it ({round(_weather["Temperature(°C)"])} °C, {_weather["Rainfall(mm)"]:g} mm rain).
            In 9 of 10 such hours the **negative binomial** expects **{_nb["low"]:,.0f}–{_nb["high"]:,.0f}** rentals, the **Poisson** **{_poisson["low"]:,.0f}–{_poisson["high"]:,.0f}**.
            Gray: the {len(_real)} real hours of this kind (any weather).
            """
        ),
        mo.hstack([plan_hour, plan_season, plan_day], justify="start", gap=2),
        _chart,
        mo.md(
            f"""
            **Check against all {len(y):,} hours**, each with its own weather: only **{range_check["Poisson"]["inside"]:.0f}%** of the real counts lie inside the Poisson range, **{range_check["Negative binomial"]["inside"]:.0f}%** inside the negative binomial range (it should be 90 %).
            In **{range_check["Poisson"]["above"]:.0f}%** of hours there were more rentals than the upper end of the Poisson range, for the negative binomial in **{range_check["Negative binomial"]["above"]:.0f}%**.

            **For spare bikes, use the negative binomial** and plan for the upper end of its range: the Poisson range is too narrow and would leave too few bikes in many hours.
            """
        ),
    ])
    return (range_view,)


@app.cell
def _(mo, nb_percent, range_check, typical_range, y):
    ## partially written with AI
    _hours = nb_percent.filter(like="Hour_")
    _peak = _hours.idxmax()
    _nb, _poisson = typical_range.loc["Negative binomial"], typical_range.loc["Poisson"]

    intro_view = mo.md(
        f"""
        Hourly rentals of Seoul's public bikes, December 2017 to November 2018: **{len(y):,} hours** with the system running.
        Two count models with the same predictors: **Poisson** and **negative binomial**.
        """
    )

    verdict_view = mo.md(
        f"""
        ## Verdict

        * **Demand drivers:** the time of day matters most (**{_hours[_peak]:+.0f}%** at {_peak.removeprefix("Hour_")}:00 compared with midnight). Each extra °C adds **{nb_percent["Temperature(°C)"]:.1f}%**, each mm of rain removes **{-nb_percent["Rainfall(mm)"]:.0f}%**. Winter has **{-nb_percent["Seasons_Winter"]:.0f}%** fewer rentals than autumn, weekends **{-nb_percent["Weekend"]:.0f}%** fewer than weekdays, public holidays **{-nb_percent["Holiday_No Holiday"]:.0f}%** fewer than normal days.
        * **Hardest to predict:** rainy hours, the morning rush (7–8), weekends and public holidays. In numbers of bikes, busy hours are always the most uncertain.
        * **Model for planning:** the **negative binomial**. Both models agree on the direction of the effects, but the Poisson model is far too sure. For a weekday at 8:00 in spring it expects **{_poisson["low"]:,.0f}–{_poisson["high"]:,.0f}** rentals, the negative binomial **{_nb["low"]:,.0f}–{_nb["high"]:,.0f}** (middle 90 %). Only **{range_check["Poisson"]["inside"]:.0f}%** of the real hours fall inside the Poisson range, **{range_check["Negative binomial"]["inside"]:.0f}%** inside the negative binomial range. Plan spare bikes for the upper end of the negative binomial range.
        * **Cannot tell:** the data counts **rentals, not demand**. When a station is empty, nobody can rent a bike there, so in busy hours the real demand is probably **higher** than these numbers. One year, one city and only the city total per hour: the data cannot say which stations need more bikes, or whether the patterns repeat in other years.
        """
    )
    return intro_view, verdict_view


@app.cell
def _(df, mo, nb_alpha, negative_binomial_model, poisson_model, y):
    ## partially written with AI
    _dropped = (df["Functioning Day"] == "No").sum()
    _dew = df["Temperature(°C)"].corr(df["Dew point temperature(°C)"])

    # Poisson spread without the five hours it misses most
    _squared = poisson_model.resid_pearson**2
    _without_top = _squared.drop(_squared.nlargest(5).index).sum() / poisson_model.df_resid

    method_view = mo.md(
        f"""
        - **Data:** [UCI Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand), rentals per hour for the whole city. **{_dropped}** hours with the system switched off (*Functioning Day* = No) are dropped, **{len(y):,}** remain.
        - **Predictors**, the same in both models: hour (compared with 0:00), season (compared with autumn), weekend, public holiday, temperature, humidity, wind, visibility, solar radiation, rain and snow. Dew point is left out: it carries almost the same information as temperature (r = {_dew:.2f}).
        - **Models:** Poisson GLM and negative binomial GLM with variance λ + α·λ². **α = {nb_alpha:.2f}**, estimated by maximum likelihood. Spread compared with what each model expects (Pearson χ² / df, 1 = as expected): Poisson **{poisson_model.pearson_chi2 / poisson_model.df_resid:,.0f}** (almost all from five heavy-rain hours where it expects almost no rentals; without them **{_without_top:.0f}**), negative binomial **{negative_binomial_model.pearson_chi2 / negative_binomial_model.df_resid:.2f}**.
        - **Effects** are multipliers on the log scale, shown as change in percent: (exp(coef) − 1) · 100. With over 8,000 hours nearly every effect is significant, so the dashboard shows sizes with 95 % intervals instead of p-values.
        - **Plausible counts:** 10,000 simulated hours per model with the expected count λ (and α), 5th and 95th percentile.
        """
    )
    return (method_view,)


@app.cell
def _(
    compare_effects_view,
    drivers_view,
    intro_view,
    method_view,
    misses_view,
    mo,
    range_view,
    verdict_view,
):
    ## partially written with AI
    # the outputs of the cells above are commented out, so only the dashboard is shown
    mo.vstack([
        intro_view,
        mo.ui.tabs({
            "What drives demand": drivers_view,
            "Hardest to predict": misses_view,
            "Poisson vs negative binomial": mo.ui.tabs({
                "Plausible counts": range_view,
                "Effects": compare_effects_view,
            }),
            "Method & data": method_view,
        }),
        verdict_view,
    ])


if __name__ == "__main__":
    app.run()
